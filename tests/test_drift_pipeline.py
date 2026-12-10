"""功能与口径测试：覆盖任务书的每一条可复现口径要求。"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from nir_drift import (
    ABS_TOL,
    REL_TOL,
    FeatureStore,
    InspectionApp,
    grade_batch,
    grade_one,
    generate_bundle,
)
from nir_drift.features import CONSTANT_CHANNEL, NO_REF_CHANNEL
from nir_drift.grading import HIGH, LOW, MEDIUM
from nir_drift.stats import (
    PartialMoments,
    assert_stats_match,
    merge_moments,
    oracle_channel_stats,
    split_reference_matrix,
    stats_from_moments,
    torch_channel_stats,
)
from nir_drift.stations import MessageMeter, centralized_calibration, dual_station_calibration

TITLE = "NIR漂移口径"


@pytest.fixture(scope="module")
def bundle():
    return generate_bundle()


@pytest.fixture(scope="module")
def store(bundle):
    return FeatureStore(bundle)


@pytest.fixture()
def app(store, tmp_path):
    a = InspectionApp(store, str(tmp_path / "t.sqlite"))
    yield a
    a.close()


def _refs(store):
    all_refs = store.ref_ids
    flagged = [r for r in all_refs if store.drift_flags[r]]
    stable = [r for r in all_refs if not store.drift_flags[r]]
    return all_refs, flagged, stable


def test_shapes_and_dtypes(bundle):
    assert bundle.references.shape == (420, 8)
    assert bundle.inspection.shape == (60, 8)
    assert bundle.references.dtype == np.float64
    assert bundle.inspection.dtype == np.float64
    assert bundle.drift_flags.sum() == 80
    # 确定性：同种子逐字节复现
    again = generate_bundle()
    np.testing.assert_array_equal(again.references, bundle.references)
    np.testing.assert_array_equal(again.inspection, bundle.inspection)


def test_uncalibrated_and_constant_channels(store):
    all_refs, _, stable = _refs(store)
    stats = torch_channel_stats(store.reference_matrix(stable))
    ch7 = stats.channel(NO_REF_CHANNEL)
    assert ch7.uncalibrated is True and ch7.n == 0
    ch6 = stats.channel(CONSTANT_CHANNEL)
    assert ch6.uncalibrated is False and ch6.std == 0.0 and math.isfinite(ch6.mean)
    for c in range(6):
        assert stats.channel(c).uncalibrated is False
        assert stats.channel(c).std > 0.0


def test_three_stat_implementations_match_within_tolerance(store):
    _, _, stable = _refs(store)
    mat = store.reference_matrix(stable)
    oracle = oracle_channel_stats(mat)
    via_torch = torch_channel_stats(mat)
    parts = split_reference_matrix(mat, 2)
    merged = merge_moments(PartialMoments.from_matrix(parts[0]),
                           PartialMoments.from_matrix(parts[1]))
    via_merge = stats_from_moments(merged)
    assert_stats_match(via_torch, oracle)
    assert_stats_match(via_merge, oracle)
    # 容差常量本身符合任务书
    assert REL_TOL == 1e-8 and ABS_TOL == 1e-10


def test_station_modes_match_oracle(store):
    _, _, stable = _refs(store)
    mat = store.reference_matrix(stable)
    m1 = MessageMeter()
    c_stats, oracle1 = centralized_calibration(mat, m1)
    m2 = MessageMeter()
    d_stats, oracle2 = dual_station_calibration(split_reference_matrix(mat, 2), m2)
    assert_stats_match(c_stats, oracle1)
    assert_stats_match(d_stats, oracle2)
    assert_stats_match(c_stats, d_stats)
    # 双工位存在真实跨工位交换；集中模式没有
    assert m2.total_bytes > 0
    assert all(m["bytes"] == 0 for m in m1.messages)


def test_constant_channel_never_non_finite(store):
    _, _, stable = _refs(store)
    calib = oracle_channel_stats(store.reference_matrix(stable))
    grades = grade_batch(store.review_ids, store.review_matrix(store.review_ids), calib)
    for g in grades:
        assert math.isfinite(g.score)
        ch6 = next(c for c in g.channel_results if c.channel == CONSTANT_CHANNEL)
        ch7 = next(c for c in g.channel_results if c.channel == NO_REF_CHANNEL)
        assert ch6.finite and math.isfinite(ch6.deviation)
        assert ch7.uncalibrated and ch7.deviation == 0.0
    # 人工探针：恒定通道偏差 2.5 -> 高风险且有限
    probe = next(g for g in grades if g.item_id == "REV-0030")
    assert probe.grade == HIGH


def test_per_item_independent_grading(store):
    _, _, stable = _refs(store)
    calib = oracle_channel_stats(store.reference_matrix(stable))
    batch = grade_batch(store.review_ids, store.review_matrix(store.review_ids), calib)
    for g in batch:
        single = grade_one(g.item_id, store.review(g.item_id), calib)
        assert single.grade == g.grade
        assert single.score == pytest.approx(g.score, rel=REL_TOL, abs=ABS_TOL)


def test_publish_and_review_end_to_end(app, store):
    all_refs, flagged, stable = _refs(store)
    old = app.publish_caliber(TITLE, "src-old", all_refs)
    new = app.publish_caliber(TITLE, "src-new", stable, mode="dual_station")
    assert old.caliber_id != new.caliber_id
    old_rpt = app.run_review(old.caliber_id)
    new_rpt = app.run_review(new.caliber_id)
    # 待检内容指纹完全一致
    assert old_rpt.review_fingerprint == new_rpt.review_fingerprint == store.review_fingerprint()
    # 旧报告能查回实际使用的全部 420 张参考照片
    old_cal = app.get_caliber(old.caliber_id)
    assert len(old_cal.ref_ids) == 420 and list(old_cal.ref_ids) == all_refs
    assert len(app.get_caliber(new.caliber_id).ref_ids) == 340


def test_at_least_two_flips(app, store):
    all_refs, _, stable = _refs(store)
    old = app.publish_caliber(TITLE, "src-old", all_refs)
    new = app.publish_caliber(TITLE, "src-new", stable, mode="dual_station")
    old_grades = {r["item_id"]: r for r in app.run_review(old.caliber_id).results}
    new_grades = {r["item_id"]: r for r in app.run_review(new.caliber_id).results}
    flips = [i for i in old_grades if old_grades[i]["grade"] != new_grades[i]["grade"]]
    assert len(flips) >= 2
    # 工程化的两笔：旧低风险 -> 新中风险
    for i in ("REV-0010", "REV-0011"):
        assert old_grades[i]["grade_name"] == "LOW"
        assert new_grades[i]["grade_name"] == "MEDIUM"


def test_unknown_caliber_rejected_and_delayed_reply_valid(app, store):
    all_refs, _, stable = _refs(store)
    old = app.publish_caliber(TITLE, "src-old", all_refs)
    app.publish_caliber(TITLE, "src-new", stable)
    with pytest.raises(KeyError):
        app.run_review("CAL-does-not-exist")
    # 新口径发布后，对旧口径的延迟答复依然合法
    delayed = app.grade_lookup(old.caliber_id, "REV-0010")
    assert delayed["item_id"] == "REV-0010" and math.isfinite(delayed["score"])
    again = app.run_review(old.caliber_id)
    assert again.report_id == app.run_review(old.caliber_id).report_id  # 冻结幂等


def test_same_title_different_source_distinct(app, store):
    all_refs, _, stable = _refs(store)
    p1 = app.publish_caliber(TITLE, "source-A", all_refs)
    p2 = app.publish_caliber(TITLE, "source-B", stable)
    assert p1.caliber_id != p2.caliber_id
    r1, r2 = app.run_review(p1.caliber_id), app.run_review(p2.caliber_id)
    assert r1.title == r2.title == TITLE and r1.source != r2.source


def test_drop_single_and_partial_stations_independent(app, store):
    all_refs, _, stable = _refs(store)
    drop = app.publish_caliber(TITLE, "minus-1", stable[:-1])
    pa = app.publish_caliber(TITLE, "station-A", all_refs[:210])
    pb = app.publish_caliber(TITLE, "station-B", all_refs[210:])
    add_back = app.publish_caliber(TITLE, "plus-1", stable + [_refs(store)[1][0]],
                                   mode="dual_station")
    ids = {drop.caliber_id, pa.caliber_id, pb.caliber_id, add_back.caliber_id}
    assert len(ids) == 4
    assert len(app.get_caliber(drop.caliber_id).ref_ids) == 339
    assert len(app.get_caliber(pa.caliber_id).ref_ids) == 210
    assert len(app.get_caliber(pb.caliber_id).ref_ids) == 210
    assert len(app.get_caliber(add_back.caliber_id).ref_ids) == 341
    # 每个独立对照都能出可核报告
    for p in (drop, pa, pb, add_back):
        rpt = app.run_review(p.caliber_id)
        assert rpt.review_fingerprint == store.review_fingerprint()


def test_publish_interrupt_leaves_no_caliber(app, store):
    _, _, stable = _refs(store)
    before = {c.caliber_id for c in app.repo.list_calibers()}
    with pytest.raises(RuntimeError):
        app.publish_caliber(TITLE, "interrupted", stable, crash=True)
    after = {c.caliber_id for c in app.repo.list_calibers()}
    assert before == after  # 中断事务整体回滚，无半截口径、无残留事件
    # 回滚后同一口径可以正常重新发布（恢复）
    pub = app.publish_caliber(TITLE, "interrupted", stable)
    assert pub.caliber_id in {c.caliber_id for c in app.repo.list_calibers()}


def test_information_exchange_recorded(app, store):
    all_refs, _, stable = _refs(store)
    p_central = app.publish_caliber(TITLE, "central", all_refs, mode="centralized")
    p_dual = app.publish_caliber(TITLE, "dual", stable, mode="dual_station")
    assert p_central.meter_summary["total_bytes"] == 0
    # 双工位：两条部分矩消息 + 一条合并矩消息（评级交换在 run_review 计量）
    assert p_dual.meter_summary["message_count"] == 3
    assert p_dual.meter_summary["total_bytes"] > 0
    rpt = app.run_review(p_dual.caliber_id)
    assert len(rpt.results) == 60


def test_torch_float64_and_no_nan_in_persistence(app, store):
    all_refs, _, stable = _refs(store)
    p = app.publish_caliber(TITLE, "src", stable, mode="dual_station")
    rpt = app.run_review(p.caliber_id)
    # 落盘 JSON 禁止 NaN（allow_nan=False 已在持久层强制，这里再核内容）
    import json
    blob = json.dumps(rpt.results, allow_nan=False)
    assert "NaN" not in blob and "Infinity" not in blob
    assert torch.tensor(rpt.results[0]["score"], dtype=torch.float64).dtype == torch.float64
