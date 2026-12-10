"""基于 Torch 的独立逐件异常分级。

规则（每个通道独立评分，再在已定标通道内取最大偏差作为整件分数）：
- 未定标通道：标记 ``uncalibrated``，不参与分数；
- 光照恒定通道（参考波动为 0）：直接使用绝对偏差，严禁除零，输出必须有限；
- 普通通道：标准化偏差 |x - mean| / std（z 分数）。

风险档：
- 0 低风险（LOW）      ：score < 2.0
- 1 中风险（MEDIUM）   ：2.0 <= score < 4.0
- 2 高风险（HIGH）     ：score >= 4.0

所有输出数值均经过有限性检查；待检结果中不允许出现 NaN/Inf。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .stats import CalibrationStats

LOW, MEDIUM, HIGH = 0, 1, 2
GRADE_NAME = {LOW: "LOW", MEDIUM: "MEDIUM", HIGH: "HIGH"}
MEDIUM_THRESHOLD = 2.0
HIGH_THRESHOLD = 4.0


@dataclass(frozen=True)
class ChannelResult:
    channel: int
    uncalibrated: bool
    constant: bool
    deviation: float          # 恒定通道=绝对偏差；普通通道=|z|；未定标=0.0
    finite: bool

    def to_jsonable(self) -> dict:
        return {
            "channel": self.channel,
            "uncalibrated": self.uncalibrated,
            "constant": self.constant,
            "deviation": self.deviation,
            "finite": self.finite,
        }


@dataclass(frozen=True)
class ItemGrade:
    item_id: str
    grade: int
    grade_name: str
    score: float
    channel_results: tuple[ChannelResult, ...]
    n_calibrated_channels: int

    def to_jsonable(self) -> dict:
        return {
            "item_id": self.item_id,
            "grade": self.grade,
            "grade_name": self.grade_name,
            "score": self.score,
            "n_calibrated_channels": self.n_calibrated_channels,
            "channel_results": [c.to_jsonable() for c in self.channel_results],
        }


def _grade_from_score(score: float) -> int:
    if score >= HIGH_THRESHOLD:
        return HIGH
    if score >= MEDIUM_THRESHOLD:
        return MEDIUM
    return LOW


def grade_batch(item_ids: list[str], review_matrix: np.ndarray,
                calib: CalibrationStats) -> list[ItemGrade]:
    """对一批待检照片按同一口径做独立逐件分级（Torch，float64）。"""
    x = torch.from_numpy(np.ascontiguousarray(review_matrix, dtype=np.float64))
    means = torch.from_numpy(calib.means())
    stds = torch.from_numpy(calib.stds())
    uncal = torch.from_numpy(calib.uncalibrated_mask())
    constant = torch.from_numpy(np.isclose(calib.stds(), 0.0) & ~calib.uncalibrated_mask())

    # 输入中的 NaN 只允许出现在……实际上待检数据全部有读数；仍做防御性检查
    if not bool(torch.isfinite(x).all()):
        raise ValueError("待检照片包含非有限读数，拒绝分级")

    diff = (x - means).abs()
    safe_std = torch.where(constant, torch.ones_like(stds), stds)
    z = diff / safe_std
    # 恒定通道直接使用绝对偏差；未定标通道置 0 并在后续掩码中排除
    dev = torch.where(constant, diff, z)
    dev = torch.where(uncal, torch.zeros_like(dev), dev)

    cal_mask = (~uncal).to(torch.float64)
    masked = dev * cal_mask
    scores = masked.max(dim=1).values
    n_calibrated = int((~uncal).sum().item())

    results: list[ItemGrade] = []
    for i, item_id in enumerate(item_ids):
        score = float(scores[i].item())
        if not np.isfinite(score):
            raise FloatingPointError(f"{item_id} 评级分数非有限")
        ch_results: list[ChannelResult] = []
        for c in range(x.shape[1]):
            d = float(dev[i, c].item())
            if not np.isfinite(d):
                raise FloatingPointError(f"{item_id} 通道 {c} 偏差非有限")
            ch_results.append(ChannelResult(
                channel=c,
                uncalibrated=bool(uncal[c].item()),
                constant=bool(constant[c].item()),
                deviation=d,
                finite=True,
            ))
        grade = _grade_from_score(score)
        results.append(ItemGrade(
            item_id=item_id,
            grade=grade,
            grade_name=GRADE_NAME[grade],
            score=score,
            channel_results=tuple(ch_results),
            n_calibrated_channels=n_calibrated,
        ))
    return results


def grade_one(item_id: str, features: np.ndarray, calib: CalibrationStats) -> ItemGrade:
    """单件独立分级入口（请求明确指定口径时使用）。"""
    mat = np.asarray(features, dtype=np.float64).reshape(1, -1)
    return grade_batch([item_id], mat, calib)[0]
