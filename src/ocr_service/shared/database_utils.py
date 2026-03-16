"""
Shared Database Utilities for Healthcare OCR System
====================================================

Common database operations and connection management.
Consolidates duplicate database code from across the codebase.

Functions:
- get_connection(): Standard database connection
- initialize_table(): Table creation with error handling
- execute_safe(): Safe query execution
- close_connection(): Proper connection cleanup

Usage:
    from ocr_service.shared.database_utils import get_connection, initialize_table

    conn = get_connection("my_database.db")
    initialize_table(conn, "my_table", schema_sql)
"""

import sqlite3
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Any, Dict
from contextlib import contextmanager
import threading

logger = logging.getLogger(__name__)


class DatabaseError(Exception):
    """Exception raised for database operation errors"""
    pass


def get_connection(
    db_path: str | Path,
    check_same_thread: bool = False,
    timeout: float = 30.0,
    isolation_level: Optional[str] = None
) -> sqlite3.Connection:
    """
    Get a standard SQLite database connection with common settings.

    Replaces duplicate connection logic in:
    - module/adaptive_learning_system.py
    - module/confusion_pair_corrector.py
    - module/medical_spell_corrector.py
    - module/metrics_dashboard.py

    Args:
        db_path: Path to SQLite database file
        check_same_thread: Allow multi-threaded access (default: False)
        timeout: Connection timeout in seconds (default: 30)
        isolation_level: Transaction isolation level (default: None for autocommit)

    Returns:
        sqlite3.Connection object

    Raises:
        DatabaseError: If connection fails

    Examples:
        >>> conn = get_connection("data/mydb.db")
        >>> cursor = conn.cursor()
    """
    try:
        db_path = Path(db_path)

        # Ensure parent directory exists
        db_path.parent.mkdir(parents=True, exist_ok=True)

        # Create connection with standard settings
        conn = sqlite3.connect(
            str(db_path),
            check_same_thread=check_same_thread,
            timeout=timeout,
            isolation_level=isolation_level
        )

        # Enable foreign keys
        conn.execute("PRAGMA foreign_keys = ON")

        # Set row factory for dict-like access
        conn.row_factory = sqlite3.Row

        logger.debug(f"Database connection established: {db_path}")
        return conn

    except Exception as e:
        raise DatabaseError(f"Failed to connect to database {db_path}: {str(e)}") from e


def initialize_table(
    conn: sqlite3.Connection,
    table_name: str,
    schema_sql: str,
    if_not_exists: bool = True
) -> None:
    """
    Initialize a database table with error handling.

    Args:
        conn: Database connection
        table_name: Name of table to create
        schema_sql: SQL CREATE TABLE statement
        if_not_exists: Add IF NOT EXISTS clause (default: True)

    Raises:
        DatabaseError: If table creation fails

    Examples:
        >>> schema = '''CREATE TABLE users (
        ...     id INTEGER PRIMARY KEY,
        ...     name TEXT NOT NULL
        ... )'''
        >>> initialize_table(conn, "users", schema)
    """
    try:
        # Add IF NOT EXISTS if requested and not already present
        if if_not_exists and "IF NOT EXISTS" not in schema_sql.upper():
            schema_sql = schema_sql.replace(
                "CREATE TABLE",
                "CREATE TABLE IF NOT EXISTS",
                1
            )

        cursor = conn.cursor()
        cursor.execute(schema_sql)
        conn.commit()

        logger.debug(f"Table initialized: {table_name}")

    except Exception as e:
        conn.rollback()
        raise DatabaseError(f"Failed to initialize table {table_name}: {str(e)}") from e


def execute_safe(
    conn: sqlite3.Connection,
    sql: str,
    params: Optional[Tuple | Dict] = None,
    commit: bool = True
) -> sqlite3.Cursor:
    """
    Execute SQL with error handling and optional commit.

    Args:
        conn: Database connection
        sql: SQL statement to execute
        params: Query parameters (tuple or dict)
        commit: Commit after execution (default: True)

    Returns:
        Cursor object with results

    Raises:
        DatabaseError: If execution fails

    Examples:
        >>> # Insert with parameters
        >>> execute_safe(conn, "INSERT INTO users VALUES (?, ?)", (1, "Alice"))

        >>> # Select with named parameters
        >>> cursor = execute_safe(
        ...     conn,
        ...     "SELECT * FROM users WHERE name = :name",
        ...     {"name": "Alice"},
        ...     commit=False
        ... )
    """
    try:
        cursor = conn.cursor()

        if params:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)

        if commit:
            conn.commit()

        return cursor

    except Exception as e:
        if commit:
            conn.rollback()
        raise DatabaseError(f"Query execution failed: {str(e)}") from e


def execute_many_safe(
    conn: sqlite3.Connection,
    sql: str,
    params_list: List[Tuple | Dict],
    commit: bool = True
) -> int:
    """
    Execute SQL with multiple parameter sets (bulk insert/update).

    Args:
        conn: Database connection
        sql: SQL statement to execute
        params_list: List of parameter tuples/dicts
        commit: Commit after execution (default: True)

    Returns:
        Number of rows affected

    Raises:
        DatabaseError: If execution fails

    Examples:
        >>> # Bulk insert
        >>> users = [(1, "Alice"), (2, "Bob"), (3, "Charlie")]
        >>> rows = execute_many_safe(
        ...     conn,
        ...     "INSERT INTO users VALUES (?, ?)",
        ...     users
        ... )
    """
    try:
        cursor = conn.cursor()
        cursor.executemany(sql, params_list)

        if commit:
            conn.commit()

        return cursor.rowcount

    except Exception as e:
        if commit:
            conn.rollback()
        raise DatabaseError(f"Bulk execution failed: {str(e)}") from e


@contextmanager
def transaction(conn: sqlite3.Connection):
    """
    Context manager for database transactions with automatic rollback on error.

    Args:
        conn: Database connection

    Yields:
        Cursor object

    Examples:
        >>> with transaction(conn) as cursor:
        ...     cursor.execute("INSERT INTO users VALUES (?, ?)", (1, "Alice"))
        ...     cursor.execute("UPDATE users SET name = ? WHERE id = ?", ("Bob", 1))
        ...     # Automatically commits on success, rolls back on error
    """
    cursor = conn.cursor()
    try:
        yield cursor
        conn.commit()
        logger.debug("Transaction committed successfully")
    except Exception as e:
        conn.rollback()
        logger.error(f"Transaction rolled back due to error: {e}")
        raise DatabaseError(f"Transaction failed: {str(e)}") from e


@contextmanager
def managed_connection(
    db_path: str | Path,
    **connection_kwargs
):
    """
    Context manager for database connection with automatic cleanup.

    Args:
        db_path: Path to database file
        **connection_kwargs: Additional arguments for get_connection()

    Yields:
        sqlite3.Connection object

    Examples:
        >>> with managed_connection("data/mydb.db") as conn:
        ...     cursor = conn.cursor()
        ...     cursor.execute("SELECT * FROM users")
        ...     # Connection automatically closed when done
    """
    conn = None
    try:
        conn = get_connection(db_path, **connection_kwargs)
        yield conn
    finally:
        if conn:
            conn.close()
            logger.debug(f"Database connection closed: {db_path}")


class ThreadSafeConnection:
    """
    Thread-safe database connection wrapper.

    Useful for modules that need database access from multiple threads.
    Consolidates threading patterns from adaptive_learning_system.py and others.

    Examples:
        >>> db = ThreadSafeConnection("data/mydb.db")
        >>> db.execute("INSERT INTO users VALUES (?, ?)", (1, "Alice"))
        >>> db.close()
    """

    def __init__(self, db_path: str | Path):
        """
        Initialize thread-safe connection.

        Args:
            db_path: Path to database file
        """
        self.db_path = db_path
        self._lock = threading.Lock()
        self._connection: Optional[sqlite3.Connection] = None

    @property
    def connection(self) -> sqlite3.Connection:
        """Get or create connection (thread-safe)"""
        if self._connection is None:
            with self._lock:
                if self._connection is None:
                    self._connection = get_connection(self.db_path, check_same_thread=False)
        return self._connection

    def execute(self, sql: str, params: Optional[Tuple | Dict] = None) -> sqlite3.Cursor:
        """Execute SQL in thread-safe manner"""
        with self._lock:
            return execute_safe(self.connection, sql, params)

    def execute_many(self, sql: str, params_list: List[Tuple | Dict]) -> int:
        """Execute SQL with multiple parameter sets"""
        with self._lock:
            return execute_many_safe(self.connection, sql, params_list)

    def close(self):
        """Close connection"""
        if self._connection:
            with self._lock:
                self._connection.close()
                self._connection = None
                logger.debug(f"Thread-safe connection closed: {self.db_path}")


# Export public API
__all__ = [
    'get_connection',
    'initialize_table',
    'execute_safe',
    'execute_many_safe',
    'transaction',
    'managed_connection',
    'ThreadSafeConnection',
    'DatabaseError',
]
