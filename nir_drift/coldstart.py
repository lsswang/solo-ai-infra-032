"""冷启动 / 发布中断 / 恢复 / 稳态计时的子进程入口。

由 run_performance.py 以独立进程依次拉起，模拟真实冷启动：
- warm    ：准备库并发布旧/新口径（不计入 4 秒预算）；
- cold    ：新进程冷启动，历经 6 次复查 + 一次发布中断后退出；
- recover ：新进程重开，确认中断未留下半截口径，发布恢复口径并产出首笔可核报告；
- steady  ：除训练以外的发布、出报告与查回计时（9 秒预算）。

每个进程把自身峰值 RSS（ru_maxrss，Linux 单位 KB）与耗时写入 JSON。
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from .app import InspectionApp
from .features import FeatureStore, generate_bundle

TITLE = "NIR漂移口径"


def _peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _open_app(db_path: str) -> tuple[InspectionApp, FeatureStore]:
    store = FeatureStore(generate_bundle())
    return InspectionApp(store, db_path), store


def mode_warm(db_path: str) -> dict:
    t0 = time.perf_counter()
    app, store = _open_app(db_path)
    all_refs = store.ref_ids
    stable = [r for r in all_refs if not store.drift_flags[r]]
    old = app.publish_caliber(TITLE, "dual-cpu-before:full-420-centralized", all_refs)
    new = app.publish_caliber(TITLE, "dual-cpu-after:stable-340-merged-stations",
                              stable, mode="dual_station")
    app.close()
    return {"mode": "warm", "elapsed_seconds": time.perf_counter() - t0,
            "peak_rss_bytes": _peak_rss_bytes(),
            "calibers": [old.caliber_id, new.caliber_id]}


def mode_cold(db_path: str, rounds: int) -> dict:
    t0 = time.perf_counter()
    app, store = _open_app(db_path)
    new_caliber = app.repo.list_calibers()[-1].caliber_id

    review_ids = store.review_ids
    report_ids = []
    for _ in range(rounds):  # 6 次复查，同一待检数据反复可核
        report = app.run_review(new_caliber, review_ids)
        report_ids.append(report.report_id)

    # 一次发布中断：事务回滚，库内不得出现该口径
    interrupted_title = "NIR漂移口径-中断恢复版"
    interrupted_source = "stable-340-interrupted"
    try:
        app.publish_caliber(interrupted_title, interrupted_source,
                            [r for r in store.ref_ids if not store.drift_flags[r]],
                            crash=True)
        raised = False
    except RuntimeError:
        raised = True
    assert raised, "发布中断必须抛出并回滚"
    surviving = {c.caliber_id for c in app.repo.list_calibers()}
    from .app import make_caliber_id
    interrupted_id = make_caliber_id(
        interrupted_title, interrupted_source,
        tuple(r for r in store.ref_ids if not store.drift_flags[r]))
    assert interrupted_id not in surviving, "中断口径不得落盘"
    app.close()
    return {"mode": "cold", "elapsed_seconds": time.perf_counter() - t0,
            "peak_rss_bytes": _peak_rss_bytes(), "review_rounds": rounds,
            "report_ids": report_ids, "interrupted_caliber_id": interrupted_id,
            "interrupt_raised": raised}


def mode_recover(db_path: str) -> dict:
    t0 = time.perf_counter()
    app, store = _open_app(db_path)
    # 恢复后第一时间核对：中断口径随事务回滚、不存在；旧口径与旧报告仍可查
    from .app import make_caliber_id
    interrupted_id = make_caliber_id(
        "NIR漂移口径-中断恢复版", "stable-340-interrupted",
        tuple(r for r in store.ref_ids if not store.drift_flags[r]))
    surviving = {c.caliber_id for c in app.repo.list_calibers()}
    assert interrupted_id not in surviving, "中断口径不得落盘"
    old_caliber = app.repo.list_calibers()[0]
    old_reports = app.repo.reports_for_caliber(old_caliber.caliber_id)

    pub = app.publish_caliber(
        "NIR漂移口径-恢复版", "stable-340-recovered",
        [r for r in store.ref_ids if not store.drift_flags[r]],
        mode="dual_station", note="发布中断后的恢复口径")
    first_report = app.run_review(pub.caliber_id, store.review_ids)
    fetched = app.get_report(first_report.report_id)  # 首笔可核报告查回
    assert fetched.review_fingerprint == store.review_fingerprint()
    app.close()
    return {"mode": "recover", "elapsed_seconds": time.perf_counter() - t0,
            "peak_rss_bytes": _peak_rss_bytes(),
            "first_verifiable_report": fetched.report_id,
            "old_caliber_intact": old_caliber.caliber_id,
            "old_reports_available": len(old_reports)}


def mode_steady(db_path: str) -> dict:
    """除训练外：发布、出报告、查回的完整稳态计时。"""
    t0 = time.perf_counter()
    app, store = _open_app(db_path)
    refs = store.ref_ids
    stable = [r for r in refs if not store.drift_flags[r]]

    p1 = app.publish_caliber(TITLE, "steady:centralized-420", refs, mode="centralized")
    p2 = app.publish_caliber(TITLE, "steady:dual-340", stable, mode="dual_station")
    r1 = app.run_review(p1.caliber_id)
    r2 = app.run_review(p2.caliber_id)
    # 查回：报告、口径实际参考清单、单件延迟答复
    got_r1 = app.get_report(r1.report_id)
    got_cal = app.get_caliber(p2.caliber_id)
    lookup = app.grade_lookup(p1.caliber_id, "REV-0020")
    assert len(got_cal.ref_ids) == 340 and got_r1.report_id == r1.report_id and lookup["item_id"] == "REV-0020"
    app.close()
    return {"mode": "steady", "elapsed_seconds": time.perf_counter() - t0,
            "peak_rss_bytes": _peak_rss_bytes()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warm", "cold", "recover", "steady"])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()

    if args.mode == "warm":
        result = mode_warm(args.db)
    elif args.mode == "cold":
        result = mode_cold(args.db, args.rounds)
    elif args.mode == "recover":
        result = mode_recover(args.db)
    else:
        result = mode_steady(args.db)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
                        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
