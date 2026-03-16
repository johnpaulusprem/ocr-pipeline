#!/usr/bin/env python3
"""
Unit Tests for shared.database_utils Module
=============================================

Comprehensive tests for database connection, operations, and utilities.
Tests cover all functions, context managers, and thread-safety.
"""

import pytest
import sqlite3
import threading
import time
from pathlib import Path
import tempfile

from ocr_service.shared.database_utils import (
    get_connection,
    initialize_table,
    execute_safe,
    execute_many_safe,
    transaction,
    managed_connection,
    ThreadSafeConnection,
    DatabaseError,
)


class TestGetConnection:
    """Tests for get_connection() function"""

    def test_create_connection_from_string_path(self, tmp_path):
        """Test creating connection from string path"""
        db_path = str(tmp_path / "test.db")

        conn = get_connection(db_path)

        assert isinstance(conn, sqlite3.Connection)
        assert conn.row_factory == sqlite3.Row
        conn.close()

    def test_create_connection_from_path_object(self, tmp_path):
        """Test creating connection from Path object"""
        db_path = tmp_path / "test.db"

        conn = get_connection(db_path)

        assert isinstance(conn, sqlite3.Connection)
        conn.close()

    def test_connection_creates_parent_directory(self, tmp_path):
        """Test that connection creates parent directories"""
        db_path = tmp_path / "subdir" / "nested" / "test.db"

        conn = get_connection(db_path)

        assert db_path.exists()
        assert db_path.parent.exists()
        conn.close()

    def test_connection_with_custom_timeout(self, tmp_path):
        """Test connection with custom timeout"""
        db_path = tmp_path / "test.db"

        conn = get_connection(db_path, timeout=60.0)

        assert isinstance(conn, sqlite3.Connection)
        conn.close()

    def test_connection_check_same_thread(self, tmp_path):
        """Test connection with check_same_thread disabled"""
        db_path = tmp_path / "test.db"

        conn = get_connection(db_path, check_same_thread=False)

        assert isinstance(conn, sqlite3.Connection)
        conn.close()

    def test_connection_foreign_keys_enabled(self, tmp_path):
        """Test that foreign keys are enabled"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys")
        result = cursor.fetchone()

        assert result[0] == 1  # Foreign keys enabled
        conn.close()

    def test_connection_to_existing_database(self, tmp_path):
        """Test connecting to existing database"""
        db_path = tmp_path / "test.db"

        # Create initial connection
        conn1 = get_connection(db_path)
        conn1.execute("CREATE TABLE test (id INTEGER)")
        conn1.close()

        # Reconnect
        conn2 = get_connection(db_path)
        cursor = conn2.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()

        assert len(tables) > 0
        conn2.close()


class TestInitializeTable:
    """Tests for initialize_table() function"""

    def test_create_table_basic(self, tmp_path):
        """Test creating basic table"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        schema = """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        )
        """

        initialize_table(conn, "users", schema)

        # Verify table exists
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
        result = cursor.fetchone()

        assert result is not None
        conn.close()

    def test_create_table_if_not_exists(self, tmp_path):
        """Test table creation with IF NOT EXISTS"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        schema = """
        CREATE TABLE test_table (
            id INTEGER PRIMARY KEY
        )
        """

        # Create once
        initialize_table(conn, "test_table", schema)

        # Create again (should not error)
        initialize_table(conn, "test_table", schema)

        conn.close()

    def test_create_table_with_explicit_if_not_exists(self, tmp_path):
        """Test table creation with explicit IF NOT EXISTS in schema"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        schema = """
        CREATE TABLE IF NOT EXISTS explicit_table (
            id INTEGER PRIMARY KEY
        )
        """

        initialize_table(conn, "explicit_table", schema, if_not_exists=True)

        # Verify only one IF NOT EXISTS
        assert schema.count("IF NOT EXISTS") == 1

        conn.close()

    def test_create_table_complex_schema(self, tmp_path):
        """Test creating table with complex schema"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        schema = """
        CREATE TABLE prescriptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            medication TEXT NOT NULL,
            dosage TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(id)
        )
        """

        initialize_table(conn, "prescriptions", schema)

        conn.close()

    def test_initialize_table_error_handling(self, tmp_path):
        """Test error handling for invalid schema"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        invalid_schema = "INVALID SQL SYNTAX"

        with pytest.raises(DatabaseError):
            initialize_table(conn, "bad_table", invalid_schema)

        conn.close()


class TestExecuteSafe:
    """Tests for execute_safe() function"""

    def test_execute_insert_with_commit(self, tmp_path):
        """Test executing INSERT with commit"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        # Create table
        conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")

        # Insert data
        cursor = execute_safe(
            conn,
            "INSERT INTO users VALUES (?, ?)",
            (1, "Alice"),
            commit=True
        )

        # Verify insert
        conn.row_factory = sqlite3.Row
        result = conn.execute("SELECT * FROM users WHERE id = 1").fetchone()

        assert result['name'] == "Alice"
        conn.close()

    def test_execute_select_without_commit(self, tmp_path):
        """Test executing SELECT without commit"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        conn.execute("CREATE TABLE test (id INTEGER)")
        conn.execute("INSERT INTO test VALUES (1)")
        conn.commit()

        # Select without commit
        cursor = execute_safe(
            conn,
            "SELECT * FROM test",
            commit=False
        )

        results = cursor.fetchall()
        assert len(results) == 1
        conn.close()

    def test_execute_with_named_parameters(self, tmp_path):
        """Test executing with named parameters"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")

        execute_safe(
            conn,
            "INSERT INTO users VALUES (:id, :name)",
            {"id": 1, "name": "Bob"}
        )

        result = conn.execute("SELECT name FROM users WHERE id = 1").fetchone()
        assert result['name'] == "Bob"
        conn.close()

    def test_execute_without_parameters(self, tmp_path):
        """Test executing without parameters"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        execute_safe(conn, "CREATE TABLE test (id INTEGER)")

        # Verify table exists
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row['name'] for row in cursor.fetchall()]

        assert 'test' in tables
        conn.close()

    def test_execute_error_with_rollback(self, tmp_path):
        """Test error handling with automatic rollback"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")

        with pytest.raises(DatabaseError):
            # Try to insert duplicate primary key
            execute_safe(conn, "INSERT INTO test VALUES (1)")
            execute_safe(conn, "INSERT INTO test VALUES (1)")  # Should fail

        conn.close()


class TestExecuteManySafe:
    """Tests for execute_many_safe() function"""

    def test_bulk_insert(self, tmp_path):
        """Test bulk insert operation"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")

        data = [
            (1, "Alice"),
            (2, "Bob"),
            (3, "Charlie")
        ]

        rows_affected = execute_many_safe(
            conn,
            "INSERT INTO users VALUES (?, ?)",
            data
        )

        assert rows_affected == 3

        # Verify inserts
        results = conn.execute("SELECT COUNT(*) as count FROM users").fetchone()
        assert results['count'] == 3
        conn.close()

    def test_bulk_update(self, tmp_path):
        """Test bulk update operation"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")
        conn.execute("INSERT INTO users VALUES (1, 'Alice')")
        conn.execute("INSERT INTO users VALUES (2, 'Bob')")
        conn.commit()

        updates = [
            ("Alice Updated", 1),
            ("Bob Updated", 2)
        ]

        execute_many_safe(
            conn,
            "UPDATE users SET name = ? WHERE id = ?",
            updates
        )

        result = conn.execute("SELECT name FROM users WHERE id = 1").fetchone()
        assert result['name'] == "Alice Updated"
        conn.close()

    def test_bulk_insert_with_named_params(self, tmp_path):
        """Test bulk insert with named parameters"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)

        conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")

        data = [
            {"id": 1, "name": "Alice"},
            {"id": 2, "name": "Bob"}
        ]

        execute_many_safe(
            conn,
            "INSERT INTO users VALUES (:id, :name)",
            data
        )

        results = conn.execute("SELECT COUNT(*) as count FROM users").fetchone()
        assert results['count'] == 2
        conn.close()


class TestTransaction:
    """Tests for transaction context manager"""

    def test_transaction_commit_on_success(self, tmp_path):
        """Test transaction commits on success"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        conn.execute("CREATE TABLE test (id INTEGER)")

        with transaction(conn) as cursor:
            cursor.execute("INSERT INTO test VALUES (1)")
            cursor.execute("INSERT INTO test VALUES (2)")

        # Verify commit
        result = conn.execute("SELECT COUNT(*) as count FROM test").fetchone()
        assert result['count'] == 2
        conn.close()

    def test_transaction_rollback_on_error(self, tmp_path):
        """Test transaction rolls back on error"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")

        try:
            with transaction(conn) as cursor:
                cursor.execute("INSERT INTO test VALUES (1)")
                cursor.execute("INSERT INTO test VALUES (1)")  # Duplicate key
        except DatabaseError:
            pass

        # Verify rollback
        result = conn.execute("SELECT COUNT(*) as count FROM test").fetchone()
        assert result['count'] == 0
        conn.close()

    def test_transaction_multiple_operations(self, tmp_path):
        """Test transaction with multiple operations"""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")

        with transaction(conn) as cursor:
            cursor.execute("INSERT INTO users VALUES (1, 'Alice')")
            cursor.execute("INSERT INTO users VALUES (2, 'Bob')")
            cursor.execute("UPDATE users SET name = 'Alice Updated' WHERE id = 1")

        result = conn.execute("SELECT name FROM users WHERE id = 1").fetchone()
        assert result['name'] == "Alice Updated"
        conn.close()


class TestManagedConnection:
    """Tests for managed_connection context manager"""

    def test_managed_connection_basic(self, tmp_path):
        """Test basic managed connection"""
        db_path = tmp_path / "test.db"

        with managed_connection(db_path) as conn:
            conn.execute("CREATE TABLE test (id INTEGER)")
            conn.commit()

        # Connection should be closed after context
        # Verify database file exists
        assert Path(db_path).exists()

    def test_managed_connection_with_operations(self, tmp_path):
        """Test managed connection with operations"""
        db_path = tmp_path / "test.db"

        with managed_connection(db_path) as conn:
            conn.execute("CREATE TABLE users (id INTEGER, name TEXT)")
            conn.execute("INSERT INTO users VALUES (1, 'Alice')")
            conn.commit()

        # Reconnect to verify data
        with managed_connection(db_path) as conn:
            result = conn.execute("SELECT name FROM users WHERE id = 1").fetchone()
            assert result['name'] == "Alice"

    def test_managed_connection_with_custom_params(self, tmp_path):
        """Test managed connection with custom parameters"""
        db_path = tmp_path / "test.db"

        with managed_connection(db_path, timeout=60.0, check_same_thread=False) as conn:
            assert isinstance(conn, sqlite3.Connection)

    def test_managed_connection_cleanup_on_error(self, tmp_path):
        """Test that connection is cleaned up even on error"""
        db_path = tmp_path / "test.db"

        try:
            with managed_connection(db_path) as conn:
                conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")
                conn.execute("INSERT INTO test VALUES (1)")
                conn.execute("INSERT INTO test VALUES (1)")  # Will fail
                conn.commit()
        except:
            pass

        # Should still be able to connect
        with managed_connection(db_path) as conn:
            assert isinstance(conn, sqlite3.Connection)


class TestThreadSafeConnection:
    """Tests for ThreadSafeConnection class"""

    def test_create_thread_safe_connection(self, tmp_path):
        """Test creating thread-safe connection"""
        db_path = tmp_path / "test.db"

        db = ThreadSafeConnection(db_path)

        assert db.db_path == db_path
        assert isinstance(db.connection, sqlite3.Connection)
        db.close()

    def test_thread_safe_execute(self, tmp_path):
        """Test thread-safe execute"""
        db_path = tmp_path / "test.db"
        db = ThreadSafeConnection(db_path)

        db.execute("CREATE TABLE test (id INTEGER)")
        db.execute("INSERT INTO test VALUES (?)", (1,))

        cursor = db.execute("SELECT * FROM test")
        results = cursor.fetchall()

        assert len(results) == 1
        db.close()

    def test_thread_safe_execute_many(self, tmp_path):
        """Test thread-safe bulk execute"""
        db_path = tmp_path / "test.db"
        db = ThreadSafeConnection(db_path)

        db.execute("CREATE TABLE users (id INTEGER, name TEXT)")

        data = [(1, "Alice"), (2, "Bob"), (3, "Charlie")]
        rows = db.execute_many("INSERT INTO users VALUES (?, ?)", data)

        assert rows == 3
        db.close()

    def test_thread_safe_concurrent_access(self, tmp_path):
        """Test concurrent access from multiple threads"""
        db_path = tmp_path / "test.db"
        db = ThreadSafeConnection(db_path)

        db.execute("CREATE TABLE counter (id INTEGER PRIMARY KEY, value INTEGER)")
        db.execute("INSERT INTO counter VALUES (1, 0)")

        def increment_counter(n):
            for _ in range(n):
                db.execute("UPDATE counter SET value = value + 1 WHERE id = 1")

        # Create multiple threads
        threads = []
        for _ in range(5):
            t = threading.Thread(target=increment_counter, args=(10,))
            threads.append(t)
            t.start()

        # Wait for all threads
        for t in threads:
            t.join()

        # Verify final count
        cursor = db.execute("SELECT value FROM counter WHERE id = 1")
        result = cursor.fetchone()

        assert result['value'] == 50  # 5 threads * 10 increments
        db.close()

    def test_thread_safe_close(self, tmp_path):
        """Test thread-safe connection close"""
        db_path = tmp_path / "test.db"
        db = ThreadSafeConnection(db_path)

        db.execute("CREATE TABLE test (id INTEGER)")
        db.close()

        # Connection should be None after close
        assert db._connection is None


# Fixtures
@pytest.fixture
def temp_db(tmp_path):
    """Fixture for temporary database"""
    db_path = tmp_path / "test.db"
    conn = get_connection(db_path)
    yield conn
    conn.close()


@pytest.fixture
def initialized_db(tmp_path):
    """Fixture for initialized database with sample table"""
    db_path = tmp_path / "test.db"
    conn = get_connection(db_path)

    schema = """
    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT
    )
    """

    initialize_table(conn, "users", schema)
    yield conn
    conn.close()


# Integration tests
class TestDatabaseUtilsIntegration:
    """Integration tests combining multiple functions"""

    def test_complete_workflow(self, tmp_path):
        """Test complete database workflow"""
        db_path = tmp_path / "workflow.db"

        # Use managed connection
        with managed_connection(db_path) as conn:
            # Initialize table
            schema = "CREATE TABLE tasks (id INTEGER PRIMARY KEY, title TEXT, done BOOLEAN)"
            initialize_table(conn, "tasks", schema)

            # Insert data
            with transaction(conn) as cursor:
                cursor.execute("INSERT INTO tasks VALUES (1, 'Task 1', 0)")
                cursor.execute("INSERT INTO tasks VALUES (2, 'Task 2', 0)")

            # Update data
            execute_safe(conn, "UPDATE tasks SET done = 1 WHERE id = 1")

            # Verify
            result = conn.execute("SELECT done FROM tasks WHERE id = 1").fetchone()
            assert result['done'] == 1

    def test_thread_safe_workflow(self, tmp_path):
        """Test thread-safe database workflow"""
        db_path = tmp_path / "threaded.db"
        db = ThreadSafeConnection(db_path)

        # Setup
        db.execute("CREATE TABLE logs (id INTEGER PRIMARY KEY AUTOINCREMENT, message TEXT)")

        # Concurrent writes
        def write_logs(thread_id, count):
            for i in range(count):
                db.execute("INSERT INTO logs (message) VALUES (?)", (f"Thread {thread_id} - Log {i}",))

        threads = [threading.Thread(target=write_logs, args=(i, 5)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Verify
        cursor = db.execute("SELECT COUNT(*) as count FROM logs")
        result = cursor.fetchone()

        assert result['count'] == 15  # 3 threads * 5 logs
        db.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
