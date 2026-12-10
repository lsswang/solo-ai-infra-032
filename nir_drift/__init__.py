"""nir_drift：近红外灰度特征批次校准、异常分级与可复现漂移口径回查。"""

from .app import InspectionApp, PublishResult
from .features import FeatureBundle, FeatureStore, generate_bundle
from .grading import GRADE_NAME, HIGH, LOW, MEDIUM, ItemGrade, grade_batch, grade_one
from .persistence import CaliberRecord, ReportRecord, Repository
from .stats import (
    ABS_TOL,
    REL_TOL,
    CalibrationStats,
    PartialMoments,
    assert_stats_match,
    merge_moments,
    oracle_channel_stats,
    stats_from_moments,
    torch_channel_stats,
)

__all__ = [
    "InspectionApp", "PublishResult",
    "FeatureBundle", "FeatureStore", "generate_bundle",
    "GRADE_NAME", "LOW", "MEDIUM", "HIGH", "ItemGrade", "grade_batch", "grade_one",
    "CaliberRecord", "ReportRecord", "Repository",
    "ABS_TOL", "REL_TOL", "CalibrationStats", "PartialMoments",
    "assert_stats_match", "merge_moments", "oracle_channel_stats",
    "stats_from_moments", "torch_channel_stats",
]
