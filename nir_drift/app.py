"""本机应用门面：口径管理、按口径回查的复查、报告冻结与查回。

关键不变量：
- 每份待检照片必须显式指定一个已批准（已发布）口径，否则拒绝；
- 口径只使用其参考清单内的照片，按通道输出位置与波动；
- 允许增减参考照片生成新口径，待检内容在所有对照中字节不变；
- 报告冻结口径快照、实际参考照片清单与待检内容指纹，旧报告可独立查回；
- 对旧口径的请求是合法的“延迟答复”：旧口径冻结保留，照常出报告。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .features import FeatureStore
from .grading import ItemGrade
from .persistence import CaliberRecord, ReportRecord, Repository
from .stats import (
    CalibrationStats,
    ChannelStat,
    assert_stats_match,
    oracle_channel_stats,
    split_reference_matrix,
    torch_channel_stats,
)
from .stations import MessageMeter, centralized_calibration, dual_station_calibration, torch_grade


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_caliber_id(title: str, source: str, ref_ids: tuple[str, ...]) -> str:
    """口径身份由标题、来源与参考集合共同决定（同标题不同来源不会撞 id）。"""
    h = hashlib.sha256()
    h.update(title.encode("utf-8"))
    h.update(b"|")
    h.update(source.encode("utf-8"))
    h.update(b"|")
    h.update("\n".join(ref_ids).encode("utf-8"))
    return f"CAL-{h.hexdigest()[:16]}"


def make_report_id(caliber_id: str, item_ids: tuple[str, ...], fingerprint: str) -> str:
    h = hashlib.sha256()
    h.update(caliber_id.encode())
    h.update(b"|")
    h.update("\n".join(item_ids).encode())
    h.update(b"|")
    h.update(fingerprint.encode())
    return f"RPT-{h.hexdigest()[:16]}"


@dataclass
class PublishResult:
    caliber_id: str
    stats: CalibrationStats
    meter_summary: dict
    mode: str


class InspectionApp:
    def __init__(self, store: FeatureStore, db_path: str | Path):
        self.store = store
        self.repo = Repository(db_path)

    def close(self) -> None:
        self.repo.close()

    # ------------------------------------------------------------------
    # 口径发布：mode='centralized' 或 'dual_station'（两个 CPU 工位合批）
    # ------------------------------------------------------------------
    def publish_caliber(self, title: str, source: str, ref_ids: list[str], *,
                        mode: str = "centralized", note: str = "",
                        crash: bool = False) -> PublishResult:
        ref_ids = tuple(ref_ids)
        caliber_id = make_caliber_id(title, source, ref_ids)
        meter = MessageMeter()
        ref_matrix = self.store.reference_matrix(list(ref_ids))

        if mode == "centralized":
            stats, oracle = centralized_calibration(ref_matrix, meter)
        elif mode == "dual_station":
            stats, oracle = dual_station_calibration(split_reference_matrix(ref_matrix, 2), meter)
        else:
            raise ValueError(f"未知工作分配 {mode}")

        # 双精度独立对照：Torch/合批结果必须与独立集中处理基准吻合
        assert_stats_match(stats, oracle)
        # 再与纯 Torch 集中实现交叉核对一次
        assert_stats_match(torch_channel_stats(ref_matrix), oracle)

        rec = CaliberRecord(
            caliber_id=caliber_id, title=title, source=source,
            ref_ids=ref_ids, stats_snapshot=stats.to_jsonable(),
            created_at=_utc_now(), note=note,
        )
        self.repo.publish_caliber(rec, crash=crash)
        return PublishResult(caliber_id, stats, meter.summary(), mode)

    def _load_stats(self, caliber_id: str) -> tuple[CalibrationStats, CaliberRecord]:
        rec = self.repo.get_caliber(caliber_id)  # 未发布口径直接 KeyError -> 拒绝
        channels = tuple(
            ChannelStat(
                channel=ch["channel"], n=ch["n"], mean=ch["mean"], std=ch["std"],
                uncalibrated=ch["uncalibrated"],
            ) for ch in rec.stats_snapshot
        )
        return CalibrationStats(channels), rec

    # ------------------------------------------------------------------
    # 按口径回查的复查：逐件独立分级，报告冻结
    # ------------------------------------------------------------------
    def run_review(self, caliber_id: str, item_ids: list[str] | None = None, *,
                   mode: str = "centralized") -> ReportRecord:
        calib, rec = self._load_stats(caliber_id)
        item_ids = list(item_ids) if item_ids is not None else self.store.review_ids
        review_matrix = self.store.review_matrix(item_ids)
        fingerprint = FeatureStore.matrix_fingerprint(review_matrix)

        meter = MessageMeter()
        grades: list[ItemGrade] = torch_grade(item_ids, review_matrix, calib, meter, label=mode)
        # 用同口径下的独立集中统计再核一遍评级输入口径
        oracle = oracle_channel_stats(self.store.reference_matrix(list(rec.ref_ids)))
        assert_stats_match(calib, oracle)

        report = ReportRecord(
            report_id=make_report_id(caliber_id, tuple(item_ids), fingerprint),
            caliber_id=caliber_id, title=rec.title, source=rec.source,
            item_ids=tuple(item_ids), review_fingerprint=fingerprint,
            results=[g.to_jsonable() for g in grades], created_at=_utc_now(),
        )
        self.repo.save_report(report)
        return report

    def get_report(self, report_id: str) -> ReportRecord:
        return self.repo.get_report(report_id)

    def get_caliber(self, caliber_id: str) -> CaliberRecord:
        return self.repo.get_caliber(caliber_id)

    def grade_lookup(self, caliber_id: str, item_id: str) -> dict:
        """单件延迟答复入口：显式借用指定的已批准口径。"""
        calib, _ = self._load_stats(caliber_id)
        from .grading import grade_one
        g = grade_one(item_id, self.store.review(item_id), calib)
        return g.to_jsonable()
