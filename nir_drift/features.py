"""人工特征生成与不可变特征库。

数据规模严格按任务书：
- 420 张参照照片（reference pool，含 80 张被监控台标记为不再代表正常照明的漂移照片）
- 60 张复查照片（inspection photos，内容在所有对照中保持不变）
- 8 通道近红外灰度特征，其中：
  * 通道 0..5：正常可定标通道（有参考均值与波动）
  * 通道 6：光照恒定通道（参考波动为 0，结果不得出现非有限数）
  * 通道 7：无参考值通道，必须明确标记为未定标（uncalibrated）

所有数值均以 float64 生成、存储和计算，保证双精度对照口径。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

N_REF = 420
N_REVIEW = 60
N_CHANNELS = 8
DRIFT_COUNT = 80          # 被监控台标记、需在新口径中撤下的漂移参照数
SEED = 20261210

# 稳定照明下各通道的真实位置与波动（通道 6 为恒定照明，波动为 0）
STABLE_MEAN = np.array([100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 90.0, 0.0], dtype=np.float64)
STABLE_STD = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 0.0], dtype=np.float64)

# 漂移组在通道 0..4 上的系统性亮度抬升（产品照片亮度变化的可复现来源）
DRIFT_SHIFT = np.array([7.0, 6.0, 5.0, 4.0, 3.0, 0.0, 0.0, 0.0], dtype=np.float64)

# 通道 7 没有任何参考值：参照组该列保持为 NaN
NO_REF_CHANNEL = 7
# 通道 6 为光照恒定通道
CONSTANT_CHANNEL = 6


@dataclass(frozen=True)
class FeatureBundle:
    """一次确定性生成的全部人工特征。"""

    references: np.ndarray            # (420, 8) float64，含 NaN（无参考值通道）
    inspection: np.ndarray            # (60, 8) float64
    drift_flags: np.ndarray           # (420,) bool，True 表示被监控台标记为漂移
    ref_ids: list[str]
    review_ids: list[str]


def _stable_reference(rng: np.random.Generator) -> np.ndarray:
    mat = np.empty((N_REF, N_CHANNELS), dtype=np.float64)
    for c in range(N_CHANNELS):
        if c == NO_REF_CHANNEL:
            mat[:, c] = np.nan
        elif STABLE_STD[c] == 0.0:
            mat[:, c] = STABLE_MEAN[c]          # 恒定照明通道
        else:
            mat[:, c] = rng.normal(STABLE_MEAN[c], STABLE_STD[c], N_REF)
    return mat


def generate_bundle(seed: int = SEED) -> FeatureBundle:
    """确定性生成参照与复查特征；复查内容后续在任何对照中都不再改变。"""
    rng = np.random.default_rng(seed)

    references = _stable_reference(rng)
    drift_flags = np.zeros(N_REF, dtype=bool)
    drift_idx = np.arange(N_REF - DRIFT_COUNT, N_REF)  # 最后 80 张被标记
    drift_flags[drift_idx] = True

    # 漂移照片：在稳定分布上叠加系统性亮度偏移（通道 5/6/7 不受影响）
    for i in drift_idx:
        for c in range(NO_REF_CHANNEL):  # 0..6
            if STABLE_STD[c] > 0.0:
                references[i, c] += DRIFT_SHIFT[c]

    # ---- 复查组（60 张），内容固定 ----
    inspection = np.empty((N_REVIEW, N_CHANNELS), dtype=np.float64)
    for c in range(N_CHANNELS):
        if c == NO_REF_CHANNEL:
            # 待检照片该通道仍有读数，但没有任何参考值 -> 必须报未定标
            inspection[:, c] = rng.normal(50.0, 4.0, N_REVIEW)
        elif c == CONSTANT_CHANNEL:
            # 通道 6 恒定：大部分恰好等于参考位置，尾部两张故意偏移以验证有限偏差
            inspection[:, c] = STABLE_MEAN[c]
        else:
            inspection[:, c] = rng.normal(STABLE_MEAN[c], STABLE_STD[c], N_REVIEW)

    # 工程化翻档照片：旧口径（含漂移组，均值被抬高/波动被放大）判低风险，
    # 复测口径（仅稳定参照）判中风险。至少两笔，取两张做严格保证。
    # 取值落在经验翻档窗口内：新口径 z>=2（中风险）而旧口径 z<2（低风险）。
    # 其余已定标通道显式置于稳定参考位置，确保整件分数只由通道 0 决定。
    for row, x0 in ((10, 108.8), (11, 110.0)):
        for c in range(NO_REF_CHANNEL):           # 0..6
            if c == 0:
                inspection[row, c] = x0
            else:
                inspection[row, c] = STABLE_MEAN[c]  # 偏差为 0（含恒定通道）
    # 一张明确高风险件，任何口径都不会被吸收为正常
    inspection[20, 1] = STABLE_MEAN[1] + 6.0 * STABLE_STD[1]
    # 恒定通道的有限偏差探针：|deviation|=4.5 -> 高风险，且全程为有限数
    inspection[30, CONSTANT_CHANNEL] = STABLE_MEAN[CONSTANT_CHANNEL] + 4.5
    inspection[31, CONSTANT_CHANNEL] = STABLE_MEAN[CONSTANT_CHANNEL] - 1.5

    ref_ids = [f"REF-{i:04d}" for i in range(N_REF)]
    review_ids = [f"REV-{i:04d}" for i in range(N_REVIEW)]
    return FeatureBundle(references, inspection, drift_flags, ref_ids, review_ids)


class FeatureStore:
    """本机不可变特征库：按 id 取件，并提供内容指纹用于报告可回查。"""

    def __init__(self, bundle: FeatureBundle):
        self._ref = {rid: bundle.references[i].copy() for i, rid in enumerate(bundle.ref_ids)}
        self._rev = {rid: bundle.inspection[i].copy() for i, rid in enumerate(bundle.review_ids)}
        self._ref_ids = list(bundle.ref_ids)
        self._review_ids = list(bundle.review_ids)
        self.drift_flags = dict(zip(bundle.ref_ids, bundle.drift_flags.tolist()))

    @property
    def ref_ids(self) -> list[str]:
        return list(self._ref_ids)

    @property
    def review_ids(self) -> list[str]:
        return list(self._review_ids)

    def reference(self, ref_id: str) -> np.ndarray:
        return self._ref[ref_id].copy()

    def review(self, review_id: str) -> np.ndarray:
        return self._rev[review_id].copy()

    def reference_matrix(self, ref_ids: list[str]) -> np.ndarray:
        return np.stack([self._ref[r] for r in ref_ids], axis=0)

    def review_matrix(self, review_ids: list[str]) -> np.ndarray:
        return np.stack([self._rev[r] for r in review_ids], axis=0)

    @staticmethod
    def matrix_fingerprint(mat: np.ndarray) -> str:
        """对字节级固定的 float64 内容取 SHA-256，作为待检内容不变的证据。"""
        return hashlib.sha256(np.ascontiguousarray(mat, dtype=np.float64).tobytes()).hexdigest()

    def review_fingerprint(self) -> str:
        return self.matrix_fingerprint(self.review_matrix(self._review_ids))
