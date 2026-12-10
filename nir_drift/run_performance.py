"""性能与资源预算核查（以独立子进程测量，贴近真实冷启动）。

预算：
- 冷启动后一组新旧口径历经 6 次复查和一次发布中断，恢复至首笔可核报告 <= 4 秒
  （cold + recover 两个冷进程的墙钟之和）；
- 除训练以外，发布、出报告与查回（steady）<= 9 秒；
- 执行进程合计使用的最高内存 <= 996147200 字节（取各进程峰值 RSS 之和的保守口径）；
- 同时产出两种工作分配的信息交换量（见 scenario_report.json）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

MEMORY_LIMIT_BYTES = 996_147_200
COLD_BUDGET_SECONDS = 4.0
STEADY_BUDGET_SECONDS = 9.0


def _run(mode: str, db: Path, out_dir: Path, *, rounds: int | None = None) -> tuple[dict, float]:
    cmd = [sys.executable, "-m", "nir_drift.coldstart", "--mode", mode,
           "--db", str(db), "--out", str(out_dir / f"{mode}.json")]
    if rounds is not None:
        cmd += ["--rounds", str(rounds)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    payload = json.loads((out_dir / f"{mode}.json").read_text(encoding="utf-8"))
    payload["external_wall_seconds"] = round(wall, 4)
    return payload, wall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    perf_db = out_dir / "perf.sqlite"
    if perf_db.exists():
        perf_db.unlink()
    for suffix in ("-wal", "-shm"):
        p = Path(str(perf_db) + suffix)
        if p.exists():
            p.unlink()

    warm, warm_wall = _run("warm", perf_db, out_dir)
    cold, cold_wall = _run("cold", perf_db, out_dir, rounds=6)
    recover, recover_wall = _run("recover", perf_db, out_dir)
    steady, steady_wall = _run("steady", perf_db, out_dir)

    cold_plus_recover = cold_wall + recover_wall
    peak_rss_sum = sum(p["peak_rss_bytes"] for p in (warm, cold, recover, steady))
    result = {
        "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "cold_budget_seconds": COLD_BUDGET_SECONDS,
        "steady_budget_seconds": STEADY_BUDGET_SECONDS,
        "external_wall_seconds": {
            "warm_excluded_from_budget": round(warm_wall, 4),
            "cold": round(cold_wall, 4),
            "recover": round(recover_wall, 4),
            "cold_plus_recover": round(cold_plus_recover, 4),
            "steady": round(steady_wall, 4),
        },
        "process_peak_rss_bytes": {
            name: payload["peak_rss_bytes"]
            for name, payload in (("warm", warm), ("cold", cold),
                                  ("recover", recover), ("steady", steady))
        },
        "sum_of_process_peak_rss_bytes": peak_rss_sum,
        "cold_review_rounds": cold["review_rounds"],
        "interrupt_raised_and_rolled_back": cold["interrupt_raised"],
        "first_verifiable_report_after_recovery": recover["first_verifiable_report"],
        "budget_pass": {
            "cold_plus_recover_le_4s": cold_plus_recover <= COLD_BUDGET_SECONDS,
            "steady_le_9s": steady_wall <= STEADY_BUDGET_SECONDS,
            "memory_le_limit": peak_rss_sum <= MEMORY_LIMIT_BYTES,
        },
    }
    (out_dir / "performance_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))

    assert result["budget_pass"]["cold_plus_recover_le_4s"], "冷启动+恢复超 4 秒预算"
    assert result["budget_pass"]["steady_le_9s"], "稳态发布/报告/查回超 9 秒预算"
    assert result["budget_pass"]["memory_le_limit"], "内存超限"


if __name__ == "__main__":
    main()
