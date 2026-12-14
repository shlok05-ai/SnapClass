"""Local SQLite fallback mimicking the Supabase query builder used by the app."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DB_PATH = Path(__file__).resolve().parents[2] / "local_attendance.db"

_JSON_FIELDS = {"face_embedding", "voice_embedding"}
_BOOL_FIELDS = {"is_present"}


@dataclass
class LocalResponse:
    """Minimal Supabase-compatible execution result."""

    data: list[dict[str, Any]]


def _init_db(db_path: Path = DB_PATH) -> None:
    """Create the local SQLite tables if they do not exist."""
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS teachers (
                teacher_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS students (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                face_embedding TEXT,
                voice_embedding TEXT
            );
            CREATE TABLE IF NOT EXISTS subjects (
                subject_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_code TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                section TEXT NOT NULL,
                teacher_id INTEGER NOT NULL,
                FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id)
            );
            CREATE TABLE IF NOT EXISTS subject_students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                UNIQUE(student_id, subject_id),
                FOREIGN KEY (student_id) REFERENCES students(student_id),
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id)
            );
            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                is_present INTEGER NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(student_id),
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id)
            );
            """
        )


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    """Convert SQLite row values to match Supabase JSON/boolean types."""
    item = dict(row)
    for field in _JSON_FIELDS:
        if field in item and isinstance(item[field], str):
            item[field] = json.loads(item[field])
    for field in _BOOL_FIELDS:
        if field in item and item[field] is not None:
            item[field] = bool(item[field])
    return item


def _serialize_value(key: str, value: Any) -> Any:
    if key in _JSON_FIELDS and value is not None and not isinstance(value, str):
        return json.dumps(value)
    if key in _BOOL_FIELDS and value is not None:
        return int(bool(value))
    return value


class _LocalTableQuery:
    """Chainable query builder supporting the app's Supabase table calls."""

    def __init__(self, db_path: Path, table_name: str) -> None:
        self._db_path = db_path
        self._table = table_name
        self._op = "select"
        self._select_expr = "*"
        self._filters: list[tuple[str, Any]] = []
        self._payload: list[dict[str, Any]] = []

    def select(self, columns: str = "*") -> _LocalTableQuery:
        self._op = "select"
        self._select_expr = columns
        return self

    def insert(self, data: dict[str, Any] | list[dict[str, Any]]) -> _LocalTableQuery:
        self._op = "insert"
        self._payload = data if isinstance(data, list) else [data]
        return self

    def delete(self) -> _LocalTableQuery:
        self._op = "delete"
        return self

    def eq(self, column: str, value: Any) -> _LocalTableQuery:
        self._filters.append((column, value))
        return self

    def execute(self) -> LocalResponse:
        _init_db(self._db_path)
        with closing(sqlite3.connect(self._db_path)) as conn, conn:
            conn.row_factory = sqlite3.Row
            if self._op == "insert":
                return self._exec_insert(conn)
            if self._op == "delete":
                return self._exec_delete(conn)
            return self._exec_select(conn)

    def _exec_insert(self, conn: sqlite3.Connection) -> LocalResponse:
        inserted: list[dict[str, Any]] = []
        pk_map = {
            "teachers": "teacher_id",
            "students": "student_id",
            "subjects": "subject_id",
            "subject_students": "id",
            "attendance_logs": "id",
        }
        pk = pk_map.get(self._table, "rowid")
        for row in self._payload:
            cols = list(row.keys())
            vals = [_serialize_value(k, row[k]) for k in cols]
            placeholders = ", ".join("?" for _ in cols)
            sql = f"INSERT INTO {self._table} ({', '.join(cols)}) VALUES ({placeholders})"
            cur = conn.execute(sql, vals)
            fetched = conn.execute(
                f"SELECT * FROM {self._table} WHERE {pk} = ?",
                (cur.lastrowid,),
            ).fetchone()
            if fetched is not None:
                inserted.append(_deserialize_row(fetched))
        conn.commit()
        return LocalResponse(data=inserted)

    def _exec_delete(self, conn: sqlite3.Connection) -> LocalResponse:
        where_clauses = [f"{col} = ?" for col, _ in self._filters]
        params = [val for _, val in self._filters]
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        rows = [
            _deserialize_row(r)
            for r in conn.execute(f"SELECT * FROM {self._table}{where_sql}", params).fetchall()
        ]
        conn.execute(f"DELETE FROM {self._table}{where_sql}", params)
        conn.commit()
        return LocalResponse(data=rows)

    def _exec_select(self, conn: sqlite3.Connection) -> LocalResponse:
        base_filters = [(c, v) for c, v in self._filters if "." not in c]
        rel_filters = [(c, v) for c, v in self._filters if "." in c]

        where_clauses = [f"{col} = ?" for col, _ in base_filters]
        params = [val for _, val in base_filters]
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        raw_rows = conn.execute(f"SELECT * FROM {self._table}{where_sql}", params).fetchall()
        rows = [_deserialize_row(r) for r in raw_rows]

        expr = self._select_expr.replace(" ", "")
        rows = self._attach_relations(conn, rows, expr)

        for rel_col, rel_val in rel_filters:
            rel_table, field = rel_col.split(".", 1)
            rows = [
                r for r in rows
                if isinstance(r.get(rel_table), dict) and r[rel_table].get(field) == rel_val
            ]

        rows = self._project_columns(rows, expr)
        return LocalResponse(data=rows)

    def _attach_relations(
        self, conn: sqlite3.Connection, rows: list[dict[str, Any]], expr: str
    ) -> list[dict[str, Any]]:
        if self._table == "subjects" and ("subject_students(" in expr or "attendance_logs(" in expr):
            for row in rows:
                sid = row["subject_id"]
                if "subject_students(count)" in expr:
                    cnt = conn.execute(
                        "SELECT COUNT(*) AS c FROM subject_students WHERE subject_id = ?",
                        (sid,),
                    ).fetchone()["c"]
                    row["subject_students"] = [{"count": cnt}]
                if "attendance_logs(timestamp)" in expr:
                    logs = conn.execute(
                        "SELECT timestamp FROM attendance_logs WHERE subject_id = ?",
                        (sid,),
                    ).fetchall()
                    row["attendance_logs"] = [{"timestamp": l["timestamp"]} for l in logs]

        if "subjects(*)" in expr or "subjects!inner(*)" in expr:
            filtered: list[dict[str, Any]] = []
            for row in rows:
                sub = conn.execute(
                    "SELECT * FROM subjects WHERE subject_id = ?",
                    (row["subject_id"],),
                ).fetchone()
                if sub is not None:
                    row["subjects"] = _deserialize_row(sub)
                    filtered.append(row)
                elif "subjects!inner(*)" not in expr:
                    row["subjects"] = None
                    filtered.append(row)
            rows = filtered

        if "students(*)" in expr:
            for row in rows:
                stu = conn.execute(
                    "SELECT * FROM students WHERE student_id = ?",
                    (row["student_id"],),
                ).fetchone()
                row["students"] = _deserialize_row(stu) if stu is not None else None

        return rows

    def _project_columns(self, rows: list[dict[str, Any]], expr: str) -> list[dict[str, Any]]:
        if "*" in expr.split(","):
            return rows
        plain_cols = [part for part in expr.split(",") if "(" not in part and part]
        if not plain_cols:
            return rows
        return [{col: row.get(col) for col in plain_cols} for row in rows]


class LocalSupabaseClient:
    """Drop-in local SQLite client compatible with the app's Supabase calls."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._db_path = db_path
        _init_db(self._db_path)

    def table(self, name: str) -> _LocalTableQuery:
        return _LocalTableQuery(self._db_path, name)
