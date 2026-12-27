# lockstep/server/db.py
"""
Tiny SQLite store for the Fleet Dashboard prototype.

This is the FYP-I stand-in for the SRS cloud database (PostgreSQL in FYP-II).
It stores:
  * alerts   - the AlertEvent JSON of SRS Listing 1, keyed by alert_id (dedupe)
  * vehicles - latest known state per vehicle_id (SRS FR-33)

No ORM, no async: keeps the dependency list small so it runs anywhere.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "lockstep.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id   TEXT PRIMARY KEY,          -- dedupe: repeated messages are ignored (FR-31)
    vehicle_id TEXT,
    alert_type TEXT,
    alert_level TEXT,
    started_at TEXT,
    ts         REAL,                      -- unix seconds, for ordering
    payload    TEXT NOT NULL              -- full AlertEvent JSON
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts DESC);

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id     TEXT PRIMARY KEY,
    plate_no       TEXT,
    operating_mode TEXT,
    latest_alert   TEXT,
    alert_level    TEXT,
    last_update    REAL,
    dot_battery    INTEGER,
    sim_bars       INTEGER,
    lat            REAL,
    lng            REAL,
    speed_kmh      REAL,
    ear            REAL,
    mar            REAL,
    steer_quiet_s  REAL
);
"""


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)


def insert_alert(payload: Dict[str, Any]) -> bool:
    """Insert an alert. Returns False if alert_id already exists (dedupe, FR-31)."""
    aid = payload.get("alert_id")
    if not aid:
        return False
    with _conn() as c:
        cur = c.execute(
            "INSERT OR IGNORE INTO alerts (alert_id, vehicle_id, alert_type, alert_level,"
            " started_at, ts, payload) VALUES (?,?,?,?,?,?,?)",
            (aid, payload.get("vehicle_id"), payload.get("alert_type"),
             payload.get("alert_level"), payload.get("started_at"),
             float(payload.get("ts") or time.time()), json.dumps(payload)),
        )
        return cur.rowcount > 0


def list_alerts(limit: int = 50) -> List[Dict[str, Any]]:
    with _conn() as c:
        rows = c.execute("SELECT payload FROM alerts ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    return [json.loads(r["payload"]) for r in rows]


def upsert_vehicle(vehicle_id: str, **fields) -> None:
    fields.setdefault("last_update", time.time())
    cols = ["vehicle_id"] + list(fields.keys())
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{k}=excluded.{k}" for k in fields)
    with _conn() as c:
        c.execute(
            f"INSERT INTO vehicles ({','.join(cols)}) VALUES ({placeholders})"
            f" ON CONFLICT(vehicle_id) DO UPDATE SET {updates}",
            [vehicle_id] + list(fields.values()),
        )


def list_vehicles() -> List[Dict[str, Any]]:
    with _conn() as c:
        rows = c.execute("SELECT * FROM vehicles").fetchall()
    return [dict(r) for r in rows]


def get_vehicle(vehicle_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as c:
        row = c.execute("SELECT * FROM vehicles WHERE vehicle_id=?", (vehicle_id,)).fetchone()
    return dict(row) if row else None
