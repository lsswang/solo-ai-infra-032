"""两种工作分配及其信息交换量计量。

A. 集中处理（centralized）：单工位持有全部参照，Torch 一次性统计；
B. 双工位合批（dual_station）：两个 CPU 工位各持有一半参照，独立计算
   部分矩，经一次消息交换合并矩，再在合并口径上完成 Torch 评级。

工位间交换只传统计量（计数/一阶矩/二阶矩），不交换原始照片。
``MessageMeter`` 记录每条消息的字节数（float64/int64 按数组 nbytes 计），
最终同时给出两种分配的交换量，供任务要求“记录两种工作分配的信息交换量”。
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field

import numpy as np
import torch

from .grading import ItemGrade, grade_batch
from .stats import (
    CalibrationStats,
    PartialMoments,
    merge_moments,
    oracle_channel_stats,
    stats_from_moments,
    torch_channel_stats,
)


@dataclass
class MessageMeter:
    """记录跨工位消息（名称、载荷形状、字节数）。"""

    messages: list[dict] = field(default_factory=list)

    def record(self, name: str, payload: np.ndarray | PartialMoments) -> int:
        if isinstance(payload, PartialMoments):
            nbytes = payload.counts.nbytes + payload.sum1.nbytes + payload.sum2.nbytes
            shape = f"moments(C={payload.counts.shape[0]})"
        else:
            arr = np.ascontiguousarray(payload)
            nbytes = arr.nbytes
            shape = str(arr.shape)
        self.messages.append({"name": name, "shape": shape, "bytes": int(nbytes)})
        return int(nbytes)

    @property
    def total_bytes(self) -> int:
        return sum(m["bytes"] for m in self.messages)

    def summary(self) -> dict:
        return {"message_count": len(self.messages), "total_bytes": self.total_bytes,
                "messages": list(self.messages)}


# ---------------------------------------------------------------------------
# 分配 A：集中处理（无跨工位交换；与独立 oracle 对照）
# ---------------------------------------------------------------------------

def centralized_calibration(ref_matrix: np.ndarray, meter: MessageMeter) -> tuple[CalibrationStats, CalibrationStats]:
    """返回 (Torch 口径, 独立 NumPy 双精度基准口径)。"""
    torch_stats = torch_channel_stats(ref_matrix)
    oracle_stats = oracle_channel_stats(ref_matrix)
    # 集中模式下数据不离开本工位，交换量为 0，仍显式登记一条说明
    meter.record("centralized:no_cross_station_transfer", np.empty((0,), dtype=np.float64))
    return torch_stats, oracle_stats


# ---------------------------------------------------------------------------
# 分配 B：两个 CPU 工位 + 队列消息传递
# ---------------------------------------------------------------------------

class _Station(threading.Thread):
    def __init__(self, name: str, part: np.ndarray, outbox: "queue.Queue[PartialMoments]"):
        super().__init__(name=name, daemon=True)
        self._part = part
        self._outbox = outbox

    def run(self) -> None:
        # 每个工位只看自己的参照照片，独立产出部分矩
        self._outbox.put(PartialMoments.from_matrix(self._part))


def dual_station_calibration(parts: list[np.ndarray], meter: MessageMeter) -> tuple[CalibrationStats, CalibrationStats]:
    """两个工位各算部分矩 -> 消息交换 -> 合并矩 -> 统计口径；并与 oracle 对照。"""
    assert len(parts) == 2, "双工位合批需要两个部分"
    outbox: "queue.Queue[PartialMoments]" = queue.Queue()
    stations = [_Station(f"station-{i}", part, outbox) for i, part in enumerate(parts)]
    for s in stations:
        s.start()
    partials: list[PartialMoments] = []
    for _ in stations:
        mom = outbox.get()
        meter.record(f"{threading.current_thread().name}:partial_moments", mom)
        partials.append(mom)
    for s in stations:
        s.join()

    merged = merge_moments(partials[0], partials[1])
    meter.record("merge:combined_moments", merged)
    merged_stats = stats_from_moments(merged)

    full = np.concatenate(parts, axis=0)
    oracle_stats = oracle_channel_stats(full)
    return merged_stats, oracle_stats


def torch_grade(item_ids: list[str], review_matrix: np.ndarray,
                calib: CalibrationStats, meter: MessageMeter, *, label: str) -> list[ItemGrade]:
    """评级在合并/集中后的口径上执行；登记待检张量进入评级工位的交换量。"""
    meter.record(f"{label}:review_tensor", np.asarray(review_matrix, dtype=np.float64))
    return grade_batch(item_ids, review_matrix, calib)


def torch_thread_info() -> dict:
    return {"num_threads": torch.get_num_threads(), "device": "cpu", "dtype": "float64"}
