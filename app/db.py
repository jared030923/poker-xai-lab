from __future__ import annotations

import json
import os
from typing import Any

try:
    import psycopg
except ImportError:
    psycopg = None

DATABASE_URL = os.getenv("DATABASE_URL", "")


def init_db() -> None:
    if not DATABASE_URL or psycopg is None:
        return
    try:
        with psycopg.connect(DATABASE_URL, autocommit=True, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS experiment_logs (
                        id BIGSERIAL PRIMARY KEY,
                        session_id VARCHAR(64) NOT NULL,
                        event_type VARCHAR(32) NOT NULL,
                        hand_no INT,
                        street VARCHAR(16),
                        payload JSONB NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    CREATE INDEX IF NOT EXISTS idx_logs_session ON experiment_logs(session_id);
                    CREATE INDEX IF NOT EXISTS idx_logs_type ON experiment_logs(event_type);
                """)
    except Exception as e:
        print(f"[DB init warning] {e}")


def save_event(rec: dict[str, Any]) -> None:
    if not DATABASE_URL or psycopg is None:
        return
    try:
        session_id = str(rec.get("session") or rec.get("id") or "unknown")
        event_type = str(rec.get("type") or "unknown")
        hand_no = rec.get("hand_no")
        street = rec.get("street")
        raw_json = json.dumps(rec, ensure_ascii=False, default=str)

        with psycopg.connect(DATABASE_URL, autocommit=True, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO experiment_logs (session_id, event_type, hand_no, street, payload)
                    VALUES (%s, %s, %s, %s, %s::jsonb)
                    """,
                    (session_id, event_type, hand_no, street, raw_json),
                )
    except Exception as e:
        print(f"[DB write warning] {e}")
