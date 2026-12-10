"""本机持久层（SQLite）：口径注册表与不可变复查报告。

口径一旦发布即冻结：
- 参考照片集合、标题、来源、统计快照全部随口径行落盘；
- 旧口径不会被新口径覆盖，旧报告永远能查回它实际使用的参考照片；
- 发布采用单事务提交，可模拟“发布中断”——中断时不留下半截口径。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class CaliberRecord:
    caliber_id: str
    title: str
    source: str
    ref_ids: tuple[str, ...]
    stats_snapshot: list[dict]
    created_at: str
    note: str


@dataclass(frozen=True)
class ReportRecord:
    report_id: str
    caliber_id: str
    title: str
    source: str
    item_ids: tuple[str, ...]
    review_fingerprint: str
    results: list[dict]
    created_at: str


SCHEMA = """
CREATE TABLE IF NOT EXISTS calibers (
    caliber_id      TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    source          TEXT NOT NULL,
    ref_ids         TEXT NOT NULL,
    stats_snapshot TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    note            TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    report_id           TEXT PRIMARY KEY,
    caliber_id          TEXT NOT NULL,
    title               TEXT NOT NULL,
    source              TEXT NOT NULL,
    item_ids            TEXT NOT NULL,
    review_fingerprint TEXT NOT NULL,
    results             TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    FOREIGN KEY (caliber_id) REFERENCES calibers(caliber_id)
);
CREATE TABLE IF NOT EXISTS events (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class Repository:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ----- 事件日志（含发布中断证据） -----
    def log_event(self, kind: str, payload: dict) -> None:
        self._conn.execute(
            "INSERT INTO events(kind, payload, created_at) VALUES (?,?,?)",
            (kind, json.dumps(payload, ensure_ascii=False, sort_keys=True), _utc_now()),
        )
        self._conn.commit()

    def events(self) -> list[dict]:
        rows = self._conn.execute("SELECT kind, payload, created_at FROM events ORDER BY seq").fetchall()
        return [{"kind": r["kind"], "payload": json.loads(r["payload"]), "created_at": r["created_at"]}
                for r in rows]

    # ----- 口径发布（单事务；crash=True 模拟发布中断，回滚且不写入） -----
    def publish_caliber(self, rec: CaliberRecord, *, crash: bool = False) -> Optional[str]:
        cur = self._conn.execute(
            "SELECT caliber_id FROM calibers WHERE caliber_id=?", (rec.caliber_id,)
        )
        if cur.fetchone() is not None:
            return rec.caliber_id  # 幂等：冻结口径重复发布直接返回
        try:
            self._conn.execute(
                "INSERT INTO calibers(caliber_id, title, source, ref_ids, stats_snapshot,"
                " created_at, note) VALUES (?,?,?,?,?,?,?)",
                (
                    rec.caliber_id, rec.title, rec.source,
                    json.dumps(list(rec.ref_ids), ensure_ascii=False),
                    json.dumps(rec.stats_snapshot, ensure_ascii=False, sort_keys=True),
                    rec.created_at, rec.note,
                ),
            )
            self._conn.execute(
                "INSERT INTO events(kind, payload, created_at) VALUES (?,?,?)",
                ("publish_start",
                 json.dumps({"caliber_id": rec.caliber_id, "title": rec.title},
                            ensure_ascii=False, sort_keys=True),
                 _utc_now()),
            )
            if crash:
                # 模拟发布中断：整笔事务（口径行+事件）回滚，不留半截口径
                self._conn.rollback()
                raise RuntimeError(f"模拟发布中断：{rec.caliber_id} 已回滚，无半截口径")
            self._conn.execute(
                "INSERT INTO events(kind, payload, created_at) VALUES (?,?,?)",
                ("publish_committed",
                 json.dumps({"caliber_id": rec.caliber_id}, ensure_ascii=False, sort_keys=True),
                 _utc_now()),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return rec.caliber_id

    def get_caliber(self, caliber_id: str) -> CaliberRecord:
        row = self._conn.execute("SELECT * FROM calibers WHERE caliber_id=?", (caliber_id,)).fetchone()
        if row is None:
            raise KeyError(f"未知口径 {caliber_id}（合法延迟答复只接受已发布口径）")
        return CaliberRecord(
            caliber_id=row["caliber_id"], title=row["title"], source=row["source"],
            ref_ids=tuple(json.loads(row["ref_ids"])),
            stats_snapshot=json.loads(row["stats_snapshot"]),
            created_at=row["created_at"], note=row["note"],
        )

    def list_calibers(self) -> list[CaliberRecord]:
        rows = self._conn.execute("SELECT * FROM calibers ORDER BY created_at, caliber_id").fetchall()
        return [self.get_caliber(r["caliber_id"]) for r in rows]

    # ----- 报告（不可变，落盘评级快照与实际参考清单） -----
    def save_report(self, rec: ReportRecord) -> str:
        # 报告按 (口径, 待检集合, 内容指纹) 冻结；重复复查幂等返回既有报告
        existing = self._conn.execute(
            "SELECT report_id FROM reports WHERE report_id=?", (rec.report_id,)
        ).fetchone()
        if existing is not None:
            return rec.report_id
        self._conn.execute(
            "INSERT INTO reports(report_id, caliber_id, title, source, item_ids,"
            " review_fingerprint, results, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                rec.report_id, rec.caliber_id, rec.title, rec.source,
                json.dumps(list(rec.item_ids), ensure_ascii=False),
                rec.review_fingerprint,
                json.dumps(rec.results, ensure_ascii=False, sort_keys=True, allow_nan=False),
                rec.created_at,
            ),
        )
        self._conn.commit()
        self.log_event("report_saved", {"report_id": rec.report_id, "caliber_id": rec.caliber_id})
        return rec.report_id

    def get_report(self, report_id: str) -> ReportRecord:
        row = self._conn.execute("SELECT * FROM reports WHERE report_id=?", (report_id,)).fetchone()
        if row is None:
            raise KeyError(f"未知报告 {report_id}")
        return ReportRecord(
            report_id=row["report_id"], caliber_id=row["caliber_id"],
            title=row["title"], source=row["source"],
            item_ids=tuple(json.loads(row["item_ids"])),
            review_fingerprint=row["review_fingerprint"],
            results=json.loads(row["results"]), created_at=row["created_at"],
        )

    def reports_for_caliber(self, caliber_id: str) -> list[ReportRecord]:
        rows = self._conn.execute(
            "SELECT report_id FROM reports WHERE caliber_id=? ORDER BY created_at", (caliber_id,)
        ).fetchall()
        return [self.get_report(r["report_id"]) for r in rows]
