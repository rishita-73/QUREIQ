

import sqlite3
from pathlib import Path


MAX_ROWS = 100


def validate_database(db_path):
    """Check whether the uploaded file is a valid SQLite database."""

    path = Path(db_path).resolve()

    if not path.is_file():
        raise FileNotFoundError("Database file does not exist.")

    if path.suffix.lower() != ".db":
        raise ValueError("Only SQLite .db files are supported.")

    conn = None

    try:
        uri = path.as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)

        result = conn.execute("PRAGMA quick_check").fetchone()

        if not result or result[0] != "ok":
            raise ValueError("Database integrity check failed.")

        return True

    except sqlite3.Error as e:
        raise ValueError(f"Invalid SQLite database: {e}")

    finally:
        if conn:
            conn.close()


def connect(db_path):
    """Create a read-only connection to the selected database."""

    path = Path(db_path).resolve()

    if not path.is_file():
        raise FileNotFoundError("Database file not found.")

    conn = sqlite3.connect(
        path.as_uri() + "?mode=ro",
        uri=True,
        timeout=10
    )

    # Restrict SQL operations to read-only actions.
    def authorizer(action, arg1, arg2, db, trigger):

        allowed_actions = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE
        }

        if action in allowed_actions:
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)

    return conn


def get_schema(db_path):
    """Retrieve the database table structure."""

    conn = connect(db_path)

    try:
        cursor = conn.execute("""
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
        """)

        rows = cursor.fetchall()

        if not rows:
            return "No user tables found in this database."

        schema = []

        for table_name, create_statement in rows:

            schema.append(
                f"Table: {table_name}\n"
                f"Structure: {create_statement}"
            )

        return "\n\n".join(schema)

    finally:
        conn.close()


def run_query(query, db_path):
    """
    Execute a read-only SQL query.

    Returns structured data containing:
    - columns
    - rows
    - row_count
    - truncated
    """

    if not isinstance(query, str) or not query.strip():

        return {
            "error": "Empty SQL query."
        }

    cleaned_query = query.strip().lower()

    if not cleaned_query.startswith(("select", "with")):

        return {
            "error": "Only SELECT queries are allowed."
        }

    conn = connect(db_path)

    try:

        cursor = conn.execute(query)

        if cursor.description is None:

            return {
                "error": "Query did not return a result set."
            }

        columns = [
            column[0]
            for column in cursor.description
        ]

        # Handle duplicate column names.
        unique_columns = []
        column_counts = {}

        for column in columns:

            column_counts[column] = (
                column_counts.get(column, 0) + 1
            )

            if column_counts[column] > 1:

                unique_columns.append(
                    f"{column}_{column_counts[column]}"
                )

            else:

                unique_columns.append(column)

        # Fetch one extra row to detect truncation.
        fetched_rows = cursor.fetchmany(MAX_ROWS + 1)

        truncated = len(fetched_rows) > MAX_ROWS

        fetched_rows = fetched_rows[:MAX_ROWS]

        rows = []

        for row in fetched_rows:

            row_dict = {}

            for column, value in zip(unique_columns, row):

                # Convert binary values to readable text
                # so results remain JSON-compatible.
                if isinstance(value, bytes):

                    value = value.hex()

                row_dict[column] = value

            rows.append(row_dict)

        return {
            "columns": unique_columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated
        }

    except sqlite3.Error as e:

        return {
            "error": f"SQL Error: {e}"
        }

    finally:
        conn.close()
