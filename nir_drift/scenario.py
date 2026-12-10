"""端到端场景驱动：构造全部独立对照、翻档与信息交换量记录。

运行：python -m nir_drift.scenario --out out
输出：out/scenario_report.json（人读摘要同时打印到 stdout）。

覆盖的独立对照：
1. 旧口径（420 全参照，含被标记漂移照片） vs 复测口径（撤下 80 张后的 340 张）；
2. 参考组内只撤下一张（339 张）的独立口径；
3. 两个部分工位各自的独立口径（各 210 张，不合并）；
4. 允许增照片：把一张已撤下照片加回（341 张）的独立口径；
5. 显示标题一致但来源不同的复查批次；
6. 对旧口径的合法延迟答复（新口径发布后旧口径仍可出报告、可查回参考照片）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .app import InspectionApp
from .features import CONSTANT_CHANNEL, NO_REF_CHANNEL, FeatureStore, generate_bundle
from .stations import torch_thread_info

TITLE = "NIR漂移口径"


def _grade_map(report) -> dict[str, dict]:
    return {r["item_id"]: r for r in report.results}


def run(out_dir: str = "out", db_name: str = "nir.sqlite") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    bundle = generate_bundle()
    store = FeatureStore(bundle)
    fingerprint = store.review_fingerprint()

    app = InspectionApp(store, str(out / db_name))

    all_refs = store.ref_ids                                  # 420
    flagged = [rid for rid in all_refs if store.drift_flags[rid]]   # 80 张被监控台标记
    stable_refs = [rid for rid in all_refs if not store.drift_flags[rid]]  # 340 张
    drop_one_refs = stable_refs[:-1]                          # 只撤下一张 -> 339
    add_back_refs = stable_refs + [flagged[0]]                # 允许增照片 -> 341
    half = len(all_refs) // 2
    part_a_refs = all_refs[:half]                             # 工位 A 的 210 张
    part_b_refs = all_refs[half:]                             # 工位 B 的 210 张
    assert (len(all_refs), len(flagged), len(stable_refs)) == (420, 80, 340)

    exchange: dict[str, dict] = {}

    # 1) 旧口径：集中处理，吸收全部 420 张（含漂移组）
    old_pub = app.publish_caliber(
        TITLE, "dual-cpu-before:full-420-centralized", all_refs,
        mode="centralized", note="旧报告口径：含被标记为不再代表正常照明的照片",
    )
    exchange["old_centralized"] = old_pub.meter_summary

    # 2) 复测口径：两个 CPU 工位合批（撤下 80 张漂移照片）
    new_pub = app.publish_caliber(
        TITLE, "dual-cpu-after:stable-340-merged-stations", stable_refs,
        mode="dual_station", note="复测口径：撤下监控台标记的 80 张漂移照片",
    )
    exchange["new_dual_station"] = new_pub.meter_summary

    # 同标题、再换一个来源的第三批次（显示标题一致但来源不同）
    third_pub = app.publish_caliber(
        TITLE, "lab-recheck:stable-340-centralized", stable_refs,
        mode="centralized", note="同标题不同来源的复查批次",
    )

    # 3) 只撤下一张的独立对照（339 张）
    drop_pub = app.publish_caliber(
        "NIR漂移口径-单张撤下", "stable-340-minus-1", drop_one_refs,
        mode="centralized", note="参考组内只撤下一张的独立对照",
    )

    # 4) 两个部分工位的独立对照（不合并，各自出口径）
    part_a_pub = app.publish_caliber(
        "NIR漂移口径-部分工位A", "station-A-only:210", part_a_refs,
        mode="centralized", note="部分工位 A 独立对照",
    )
    part_b_pub = app.publish_caliber(
        "NIR漂移口径-部分工位B", "station-B-only:210", part_b_refs,
        mode="centralized", note="部分工位 B 独立对照",
    )

    # 5) 允许增照片：加回一张曾撤下的照片
    add_back_pub = app.publish_caliber(
        "NIR漂移口径-加回一张", "stable-340-plus-1", add_back_refs,
        mode="dual_station", note="增减参考照片中的“增”独立对照",
    )
    exchange["add_back_dual_station"] = add_back_pub.meter_summary

    # ---- 同一份待检数据（60 张，内容不变）在各口径下出报告 ----
    old_report = app.run_review(old_pub.caliber_id)
    new_report = app.run_review(new_pub.caliber_id)
    third_report = app.run_review(third_pub.caliber_id)
    drop_report = app.run_review(drop_pub.caliber_id)
    part_a_report = app.run_review(part_a_pub.caliber_id)
    part_b_report = app.run_review(part_b_pub.caliber_id)
    add_back_report = app.run_review(add_back_pub.caliber_id)

    # 6) 合法延迟答复：新口径已发布，仍对旧口径发起复查并查回旧报告
    delayed_report = app.run_review(old_pub.caliber_id)
    delayed_lookup = app.grade_lookup(old_pub.caliber_id, "REV-0010")
    old_caliber = app.get_caliber(old_pub.caliber_id)

    # ---- 翻档：同一待检照片、新旧口径下判断不同 ----
    old_grades, new_grades = _grade_map(old_report), _grade_map(new_report)
    flips = []
    for item_id in old_grades:
        if old_grades[item_id]["grade"] != new_grades[item_id]["grade"]:
            flips.append({
                "item_id": item_id,
                "old_grade": old_grades[item_id]["grade_name"],
                "old_score": old_grades[item_id]["score"],
                "new_grade": new_grades[item_id]["grade_name"],
                "new_score": new_grades[item_id]["score"],
            })

    # ---- 不变量核查 ----
    reports = [old_report, new_report, third_report, drop_report,
               part_a_report, part_b_report, add_back_report, delayed_report]
    fingerprints = {r.review_fingerprint for r in reports}
    assert fingerprints == {fingerprint}, "待检内容在对照间发生变化"
    assert delayed_report.report_id == old_report.report_id, "同口径同数据报告应幂等冻结"

    invariant_checks = {
        "all_fingerprints_identical": True,
        "uncalibrated_channel": NO_REF_CHANNEL,
        "constant_channel": CONSTANT_CHANNEL,
        "channel_7_marked_uncalibrated_everywhere": all(
            all(cr["channel"] != NO_REF_CHANNEL or cr["uncalibrated"]
                for cr in r.results[0]["channel_results"]) for r in reports
        ),
        "constant_channel_all_finite": all(
            np.isfinite(
                next(c for c in r.results[0]["channel_results"]
                     if c["channel"] == CONSTANT_CHANNEL)["deviation"]
            )
            for r in reports
        ),
        "no_non_finite_anywhere": _all_finite(reports),
        "old_caliber_ref_count": len(old_caliber.ref_ids),
        "old_report_recovers_actual_refs": list(old_caliber.ref_ids) == all_refs,
        "same_title_diff_sources": sorted({old_report.source, new_report.source, third_report.source}),
        "same_titles": sorted({old_report.title, new_report.title, third_report.title}),
        "delayed_lookup_on_old_caliber": delayed_lookup,
    }

    summary = {
        "counts": {
            "references": len(all_refs), "flagged_drift": len(flagged),
            "stable_references": len(stable_refs), "review_photos": len(store.review_ids),
            "channels": bundle.references.shape[1],
        },
        "calibers": [
            {"caliber_id": p.caliber_id, "mode": p.mode,
             "ref_count": len(app.get_caliber(p.caliber_id).ref_ids)}
            for p in (old_pub, new_pub, third_pub, drop_pub, part_a_pub, part_b_pub, add_back_pub)
        ],
        "reports": [
            {"report_id": r.report_id, "caliber_id": r.caliber_id,
             "title": r.title, "source": r.source, "items": len(r.item_ids)}
            for r in reports
        ],
        "flip_count": len(flips),
        "flips": flips,
        "invariant_checks": invariant_checks,
        "information_exchange_bytes": {k: v["total_bytes"] for k, v in exchange.items()},
        "information_exchange_detail": exchange,
        "torch": torch_thread_info(),
        "elapsed_seconds_main_scenario": round(time.perf_counter() - t0, 4),
        "review_fingerprint": fingerprint,
    }
    out_path = out / "scenario_report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    app.close()
    return summary


def _all_finite(reports) -> bool:
    import math
    for r in reports:
        for item in r.results:
            if not math.isfinite(item["score"]):
                return False
            for cr in item["channel_results"]:
                if not math.isfinite(cr["deviation"]):
                    return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    summary = run(args.out)
    print("=" * 72)
    print("近红外漂移口径场景汇总")
    print("=" * 72)
    print(f"参照 {summary['counts']['references']} 张（标记漂移 {summary['counts']['flagged_drift']}），"
          f"复查 {summary['counts']['review_photos']} 张，通道 {summary['counts']['channels']}")
    print(f"翻档笔数：{summary['flip_count']}（要求 >= 2）")
    for f in summary["flips"]:
        print(f"  {f['item_id']}: {f['old_grade']}({f['old_score']:.4f}) -> "
              f"{f['new_grade']}({f['new_score']:.4f})")
    print("信息交换量（字节）:", json.dumps(summary["information_exchange_bytes"], ensure_ascii=False))
    print("同标题不同来源:", summary["invariant_checks"]["same_title_diff_sources"])
    print("报告已写入:", str(Path(args.out) / "scenario_report.json"))


if __name__ == "__main__":
    import numpy as np  # noqa: F401  (run 中通过 _all_finite 间接使用)
    main()
