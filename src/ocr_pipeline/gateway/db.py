"""PostgreSQL job storage and dedup."""
import hashlib
import logging
from typing import Optional
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


def document_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class JobDB:
    def __init__(self, db_url: str):
        self._db_url = db_url
        self._conn = None

    def _get_conn(self):
        if self._conn is None or self._conn.closed:
            try:
                import psycopg2
                self._conn = psycopg2.connect(self._db_url)
                self._conn.autocommit = True
                self._ensure_table()
            except ImportError:
                logger.warning("psycopg2 not installed — using in-memory fallback")
                self._conn = None
        return self._conn

    def _ensure_table(self):
        conn = self._conn
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    document_hash TEXT NOT NULL,
                    s3_key TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing',
                    doc_type TEXT,
                    result_s3_key TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    completed_at TIMESTAMPTZ
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_document_hash ON jobs(document_hash);
            """)

    def check_dedup(self, doc_hash: str) -> Optional[dict]:
        """Check if document already processed. Returns {job_id, result_s3_key} or None."""
        conn = self._get_conn()
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, result_s3_key FROM jobs WHERE document_hash = %s AND status = 'completed' LIMIT 1",
                (doc_hash,)
            )
            row = cur.fetchone()
            if row:
                return {"job_id": row[0], "result_s3_key": row[1]}
            return None

    def create_job(self, job_id: str, doc_hash: str, s3_key: str) -> None:
        conn = self._get_conn()
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO jobs (job_id, document_hash, s3_key, status, created_at) VALUES (%s, %s, %s, 'processing', %s)",
                (job_id, doc_hash, s3_key, datetime.now(timezone.utc))
            )

    def update_job(self, job_id: str, status: str, result_s3_key: Optional[str] = None) -> None:
        conn = self._get_conn()
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE jobs SET status = %s, result_s3_key = %s, completed_at = %s WHERE job_id = %s",
                (status, result_s3_key, datetime.now(timezone.utc), job_id)
            )

    def get_job(self, job_id: str) -> Optional[dict]:
        conn = self._get_conn()
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute("SELECT job_id, status, doc_type, result_s3_key, created_at, completed_at FROM jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            if not row:
                return None
            return {
                "job_id": row[0], "status": row[1], "doc_type": row[2],
                "result_s3_key": row[3], "created_at": str(row[4]), "completed_at": str(row[5]) if row[5] else None,
            }
