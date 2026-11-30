import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable

from . import config


@contextmanager
def connection():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database() -> None:
    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS medicines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicine_name TEXT NOT NULL,
                batch_number TEXT NOT NULL,
                manufacturing_date TEXT NOT NULL,
                expiry_date TEXT NOT NULL,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(medicine_name, batch_number)
            );

            CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY,
                original_name TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                image_path TEXT NOT NULL,
                predicted_defect TEXT NOT NULL,
                confidence REAL NOT NULL,
                medicine_name TEXT,
                batch_number TEXT,
                manufacturing_date TEXT,
                expiry_date TEXT,
                physical_status TEXT NOT NULL,
                label_status TEXT NOT NULL,
                final_result TEXT NOT NULL,
                result_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_inspections_created_at
                ON inspections(created_at DESC);
            """
        )


def list_medicines() -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute("SELECT * FROM medicines ORDER BY medicine_name, batch_number").fetchall()
        return [dict(row) for row in rows]


def get_medicine(medicine_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM medicines WHERE id = ?", (medicine_id,)).fetchone()
        return dict(row) if row else None


def create_medicine(data: dict[str, Any]) -> int:
    fields = ("medicine_name", "batch_number", "manufacturing_date", "expiry_date")
    values = [str(data.get(field, "")).strip() for field in fields]
    if not all(values):
        raise ValueError("Medicine name, batch number, manufacturing date, and expiry date are required.")
    with connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO medicines
                (medicine_name, batch_number, manufacturing_date, expiry_date, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (*values, str(data.get("notes", "")).strip()),
        )
        return int(cursor.lastrowid)


def update_medicine(medicine_id: int, data: dict[str, Any]) -> bool:
    existing = get_medicine(medicine_id)
    if not existing:
        return False
    fields = ("medicine_name", "batch_number", "manufacturing_date", "expiry_date")
    values = [str(data.get(field, existing[field])).strip() for field in fields]
    if not all(values):
        raise ValueError("All required medicine fields must be non-empty.")
    with connection() as conn:
        conn.execute(
            """
            UPDATE medicines
            SET medicine_name = ?, batch_number = ?, manufacturing_date = ?,
                expiry_date = ?, notes = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (*values, str(data.get("notes", existing["notes"])).strip(), medicine_id),
        )
    return True


def delete_medicine(medicine_id: int) -> bool:
    with connection() as conn:
        cursor = conn.execute("DELETE FROM medicines WHERE id = ?", (medicine_id,))
        return cursor.rowcount > 0


def save_upload(upload_id: str, original_name: str, stored_path: str) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO uploads (id, original_name, stored_path) VALUES (?, ?, ?)",
            (upload_id, original_name, stored_path),
        )


def get_upload(upload_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE id = ?", (upload_id,)).fetchone()
        return dict(row) if row else None


def record_inspection(result: dict[str, Any]) -> int:
    ocr = result.get("ocr", {})
    fields = ocr.get("fields", {})
    with connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO inspections (
                image_path, predicted_defect, confidence, medicine_name, batch_number,
                manufacturing_date, expiry_date, physical_status, label_status,
                final_result, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["image_path"],
                result["prediction"]["predicted_class"],
                float(result["prediction"]["confidence"]),
                fields.get("medicine_name"),
                fields.get("batch_number"),
                fields.get("manufacturing_date"),
                fields.get("expiry_date"),
                result["physical_status"],
                result["label_verification"]["status"],
                result["final_result"],
                json.dumps({key: value for key, value in result.items() if key != "image_url"}, ensure_ascii=False),
            ),
        )
        return int(cursor.lastrowid)


def list_inspections(limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, image_path, predicted_defect, confidence,
                   medicine_name, batch_number, expiry_date, physical_status,
                   label_status, final_result
            FROM inspections
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]


def get_inspection(inspection_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["details"] = json.loads(result.pop("result_json"))
        return result


def inspection_report() -> dict[str, Any]:
    with connection() as conn:
        totals = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   AVG(confidence) AS average_confidence,
                   SUM(CASE WHEN final_result = 'GOOD PACKAGE' THEN 1 ELSE 0 END) AS good,
                   SUM(CASE WHEN final_result = 'PHYSICAL DEFECT' THEN 1 ELSE 0 END) AS physical,
                   SUM(CASE WHEN final_result = 'LABEL MISMATCH' THEN 1 ELSE 0 END) AS label,
                   SUM(CASE WHEN final_result = 'MULTIPLE DEFECTS' THEN 1 ELSE 0 END) AS multiple,
                   SUM(CASE WHEN final_result = 'RECHECK REQUIRED' THEN 1 ELSE 0 END) AS recheck
            FROM inspections
            """
        ).fetchone()
        recent = conn.execute(
            "SELECT * FROM inspections ORDER BY id DESC LIMIT 10"
        ).fetchall()
    summary = dict(totals)
    summary["average_confidence"] = round(summary["average_confidence"] or 0.0, 4)
    return {
        "summary": summary,
        "recent": [dict(row) for row in recent],
        "generated_at": conn_timestamp(),
    }


def conn_timestamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def get_setting(key: str, default: str | None = None) -> str | None:
    with connection() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP
            """,
            (key, value),
        )
