"""逐通道统计口径：位置（均值）与波动（标准差），三套独立实现互相核对。

- ``oracle_channel_stats``：纯 NumPy 独立集中处理，作为双精度对照基准；
- ``torch_channel_stats``：基于 Torch 的实现，供评级流水线使用；
- 部分工位矩（partial moments）合并：两个 CPU 工位各看一部分参照，
  通过一阶/二阶矩合并得到与集中处理一致的结果（合批场景）。

无参考值通道（整列 NaN）明确输出 ``uncalibrated=True``；
光照恒定通道波动严格为 0.0（有限数），评级端据此走零波动分支。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch

REL_TOL = 1e-8       # 相对误差上限：一亿分之一
ABS_TOL = 1e-10      # 绝对误差限


@dataclass(frozen=True)
class ChannelStat:
    channel: int
    n: int
    mean: float
    std: float
    uncalibrated: bool

    def to_jsonable(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationStats:
    """一份口径的完整统计结果，按通道给出位置与波动。"""

    channels: tuple[ChannelStat, ...]

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def channel(self, c: int) -> ChannelStat:
        return self.channels[c]

    def means(self) -> np.ndarray:
        return np.array([ch.mean for ch in self.channels], dtype=np.float64)

    def stds(self) -> np.ndarray:
        return np.array([ch.std for ch in self.channels], dtype=np.float64)

    def uncalibrated_mask(self) -> np.ndarray:
        return np.array([ch.uncalibrated for ch in self.channels], dtype=bool)

    def to_jsonable(self) -> list[dict]:
        return [ch.to_jsonable() for ch in self.channels]


# ---------------------------------------------------------------------------
# 独立集中处理的双精度基准（NumPy；逐通道，NaN 表示该通道无参考值）
# ---------------------------------------------------------------------------

def oracle_channel_stats(ref_matrix: np.ndarray) -> CalibrationStats:
    mat = np.asarray(ref_matrix, dtype=np.float64)
    out: list[ChannelStat] = []
    for c in range(mat.shape[1]):
        col = mat[:, c]
        finite_vals = col[np.isfinite(col)]
        if finite_vals.size == 0:
            # 没有参考值的通道：明确未定标，数值字段仍保持有限数
            out.append(ChannelStat(c, 0, 0.0, 0.0, True))
            continue
        mean = float(np.mean(finite_vals, dtype=np.float64))
        # 总体标准差；单样本时波动为 0
        std = float(np.std(finite_vals, ddof=0, dtype=np.float64)) if finite_vals.size > 1 else 0.0
        out.append(ChannelStat(c, int(finite_vals.size), mean, std, False))
    return CalibrationStats(tuple(out))


# ---------------------------------------------------------------------------
# 基于 Torch 的实现（float64，nan-aware）
# ---------------------------------------------------------------------------

def torch_channel_stats(ref_matrix: np.ndarray) -> CalibrationStats:
    t = torch.from_numpy(np.ascontiguousarray(ref_matrix, dtype=np.float64))
    finite = torch.isfinite(t)
    counts = finite.sum(dim=0).to(torch.float64)
    safe = torch.where(finite, t, torch.zeros_like(t))
    sums = safe.sum(dim=0)
    sq_sums = (safe * safe).sum(dim=0)

    out: list[ChannelStat] = []
    for c in range(t.shape[1]):
        n = int(counts[c].item())
        if n == 0:
            out.append(ChannelStat(c, 0, 0.0, 0.0, True))
            continue
        mean = float((sums[c] / n).item())
        # 只用该通道的有限样本二阶矩计算方差，避免 NaN 掩码污染
        var = float((sq_sums[c] / n - mean * mean).item())
        # 浮点抵消可能产生极小的负方差，截断到 0；恒定通道严格为 0
        std = math.sqrt(max(var, 0.0))
        out.append(ChannelStat(c, n, mean, std, False))
    return CalibrationStats(tuple(out))


# ---------------------------------------------------------------------------
# 部分工位矩 + 合批
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PartialMoments:
    """一个 CPU 工位对自己那部分参照照片算出的逐通道矩。"""

    counts: np.ndarray       # (C,) int64，每通道有限样本数
    sum1: np.ndarray         # (C,) float64
    sum2: np.ndarray         # (C,) float64

    @classmethod
    def from_matrix(cls, ref_matrix: np.ndarray) -> "PartialMoments":
        mat = np.asarray(ref_matrix, dtype=np.float64)
        finite = np.isfinite(mat)
        counts = finite.sum(axis=0).astype(np.int64)
        safe = np.where(finite, mat, 0.0)
        return cls(counts, safe.sum(axis=0), (safe * safe).sum(axis=0))


def merge_moments(a: PartialMoments, b: PartialMoments) -> PartialMoments:
    """两个工位的矩直接相加即可合并（同口径的线性矩）。"""
    if a.counts.shape != b.counts.shape:
        raise ValueError("两个部分工位的通道数不一致，拒绝合批")
    return PartialMoments(a.counts + b.counts, a.sum1 + b.sum1, a.sum2 + b.sum2)


def stats_from_moments(mom: PartialMoments) -> CalibrationStats:
    out: list[ChannelStat] = []
    for c in range(mom.counts.shape[0]):
        n = int(mom.counts[c])
        if n == 0:
            out.append(ChannelStat(c, 0, 0.0, 0.0, True))
            continue
        mean = float(mom.sum1[c] / n)
        var = float(mom.sum2[c] / n - mean * mean)
        std = math.sqrt(max(var, 0.0))
        out.append(ChannelStat(c, n, mean, std, False))
    return CalibrationStats(tuple(out))


def split_reference_matrix(ref_matrix: np.ndarray, n_stations: int = 2) -> list[np.ndarray]:
    """把参照照片按行尽量均分给两个 CPU 工位（参照级独立，不共享照片）。"""
    mat = np.asarray(ref_matrix, dtype=np.float64)
    return [part for part in np.array_split(mat, n_stations, axis=0) if part.shape[0] > 0]


# ---------------------------------------------------------------------------
# 容差核对
# ---------------------------------------------------------------------------

def assert_stats_match(a: CalibrationStats, b: CalibrationStats,
                       rel_tol: float = REL_TOL, abs_tol: float = ABS_TOL) -> None:
    """逐通道按 (1e-8 相对, 1e-10 绝对) 双口径核对；未定标状态也必须一致。"""
    assert a.n_channels == b.n_channels, "通道数不一致"
    for ca, cb in zip(a.channels, b.channels):
        assert ca.channel == cb.channel
        assert ca.n == cb.n, f"通道 {ca.channel} 样本数 {ca.n} != {cb.n}"
        assert ca.uncalibrated == cb.uncalibrated, f"通道 {ca.channel} 定标状态不一致"
        if ca.uncalibrated:
            continue
        for name, va, vb in (("mean", ca.mean, cb.mean), ("std", ca.std, cb.std)):
            assert math.isfinite(va) and math.isfinite(vb), f"通道 {ca.channel} {name} 非有限"
            diff = abs(va - vb)
            tol = max(abs_tol, rel_tol * max(abs(va), abs(vb)))
            assert diff <= tol, (
                f"通道 {ca.channel} {name} 超出容差: |{va}-{vb}|={diff} > {tol}"
            )
