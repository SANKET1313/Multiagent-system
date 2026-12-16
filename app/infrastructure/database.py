"""SQLAlchemy database engine and session management."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.models.database_models import Base


class DatabaseManager:
    """Manages SQLAlchemy engine and session lifecycle.

    TODO: Replace SQLite with PostgreSQL + connection pooling and Alembic
    schema migrations before scaling across multiple API replicas.
    """

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        connect_args: dict[str, object] = {}
        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
            self._ensure_sqlite_parent_dir(database_url)

        self.engine: Engine = create_engine(
            database_url,
            connect_args=connect_args,
            future=True,
            pool_pre_ping=True,
        )

        if database_url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, connection_record) -> None:  # type: ignore[no-untyped-def]
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.close()

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )

    @staticmethod
    def _ensure_sqlite_parent_dir(database_url: str) -> None:
        if database_url == "sqlite:///:memory:":
            return
        prefix = "sqlite:///"
        if database_url.startswith(prefix):
            raw_path = database_url[len(prefix):]
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)

    def create_tables(self) -> None:
        Base.metadata.create_all(bind=self.engine)
        if self.database_url.startswith("sqlite"):
            self._ensure_sqlite_columns()

    def _ensure_sqlite_columns(self) -> None:
        """Apply additive column migrations for pre-existing local SQLite databases."""
        expected_columns = {
            "completed_at": "DATETIME",
            "cost_calculation_method": "VARCHAR(64) DEFAULT 'actual_provider_usage'",
            "pricing_status": "VARCHAR(32) DEFAULT 'known'",
            "prompt_length": "INTEGER DEFAULT 0",
            "tier": "VARCHAR(32)",
            "complexity_score": "FLOAT",
            "confidence": "FLOAT",
            "routed_model": "VARCHAR(128)",
            "routing_mode": "VARCHAR(32) DEFAULT 'classifier'",
            "classifier_escalated": "BOOLEAN DEFAULT 0",
            "fallback_used": "BOOLEAN DEFAULT 0",
            "prompt_tokens": "INTEGER DEFAULT 0",
            "completion_tokens": "INTEGER DEFAULT 0",
            "cost_usd": "FLOAT DEFAULT 0.0",
            "baseline_cost_usd": "FLOAT DEFAULT 0.0",
            "latency_ms": "FLOAT DEFAULT 0.0",
        }
        with self.engine.begin() as conn:
            rows = conn.execute(text("PRAGMA table_info(requests)")).fetchall()
            existing = {row[1] for row in rows}
            for col_name, col_type in expected_columns.items():
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE requests ADD COLUMN {col_name} {col_type}"))

            pel_expected = {
                "user_id": "VARCHAR(128)",
                "conversation_id": "VARCHAR(128)",
                "prompt": "TEXT",
                "prompt_hash": "VARCHAR(128)",
                "prompt_length": "INTEGER DEFAULT 0",
                "complexity_level": "VARCHAR(32)",
                "classification_confidence": "FLOAT DEFAULT 0.0",
                "selected_model": "VARCHAR(128)",
                "provider": "VARCHAR(64)",
                "input_tokens": "INTEGER DEFAULT 0",
                "output_tokens": "INTEGER DEFAULT 0",
                "estimated_cost": "FLOAT DEFAULT 0.0",
                "actual_cost": "FLOAT DEFAULT 0.0",
                "execution_time": "FLOAT DEFAULT 0.0",
                "routing_reason": "TEXT DEFAULT ''",
                "fallback_used": "BOOLEAN DEFAULT 0",
                "fallback_reason": "TEXT",
                "execution_status": "VARCHAR(32) DEFAULT 'completed'",
                "classification_failed": "BOOLEAN DEFAULT 0",
                "routing_failed": "BOOLEAN DEFAULT 0",
                "classification_factors": "JSON",
                "error_message": "TEXT",
                "created_at": "DATETIME",
            }
            pel_rows = conn.execute(text("PRAGMA table_info(prompt_execution_logs)")).fetchall()
            if pel_rows:
                pel_existing = {row[1] for row in pel_rows}
                for col_name, col_type in pel_expected.items():
                    if col_name not in pel_existing:
                        conn.execute(text(f"ALTER TABLE prompt_execution_logs ADD COLUMN {col_name} {col_type}"))

    def get_session(self) -> Session:
        return self.SessionLocal()

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def check_connection(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
