"""Read-only SQL over the clean reviews table."""
import json
import os
import threading

import duckdb

TABLE = "reviews"
MAX_ROWS = 100
TIMEOUT_S = 10.0
MAX_CELL_CHARS = 2_000
MAX_RESULT_CHARS = 50_000
MEMORY_LIMIT = "512MB"


class SQLRejected(ValueError):
    """The statement is not allowed, failed, or ran too long."""


def _cap(value):
    """Cut an over-long cell; lists and structs become text only when too long."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    return value if len(text) <= MAX_CELL_CHARS else text[:MAX_CELL_CHARS] + "..."


class SQLTool:
    """An in-memory DuckDB copy of the parquet file, locked away from the file system."""

    def __init__(self, parquet: str | None = None, max_rows: int = MAX_ROWS,
                 timeout_s: float = TIMEOUT_S):
        """Load the table once, then disable file and network access."""
        path = parquet or os.getenv("REVIEWS_PARQUET") or "data/clean/reviews.parquet"
        self.max_rows, self.timeout_s = max_rows, timeout_s
        self._lock = threading.Lock()
        self._con = duckdb.connect()
        self._con.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM read_parquet(?)", [str(path)])
        for setting in ("enable_external_access=false", f"memory_limit='{MEMORY_LIMIT}'",
                        "lock_configuration=true"):
            self._con.execute(f"SET {setting}")

    def schema(self) -> str:
        """Column names and types, for prompts."""
        with self._lock:
            rows = self._con.execute(f"DESCRIBE {TABLE}").fetchall()
        return f"{TABLE}(" + ", ".join(f"{r[0]} {r[1]}" for r in rows) + ")"

    def reads_table(self, sql: str) -> bool:
        """Whether the query's result side selects from the reviews table.

        Unused CTEs do not count, and neither does a CTE that borrows the table's name.
        This does not prove that every returned value comes from the table.
        """
        with self._lock:
            tree = json.loads(self._con.execute("SELECT json_serialize_sql(?::VARCHAR)", [sql]).fetchone()[0])
        ctes: dict = {}

        def collect(node):
            if isinstance(node, dict):
                for entry in (node.get("cte_map") or {}).get("map", []):
                    ctes[entry["key"].lower()] = entry["value"]
            for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else []:
                collect(child)

        def walk(node, seen):
            if isinstance(node, list):
                return any(walk(child, seen) for child in node)
            if not isinstance(node, dict):
                return False
            if node.get("type") == "BASE_TABLE":
                name = node.get("table_name", "").lower()
                if name in ctes:
                    return name not in seen and walk(ctes[name], seen | {name})
                return name == TABLE
            return any(walk(v, seen) for k, v in node.items() if k != "cte_map")

        collect(tree)
        return walk(tree.get("statements", []), frozenset())

    def run(self, sql: str) -> dict:
        """Run one SELECT in a read-only transaction that is always rolled back.

        Returns columns, rows and a truncated flag (rows left out). Rows are capped at
        max_rows and MAX_RESULT_CHARS; long cells are cut to MAX_CELL_CHARS.
        """
        try:
            statements = self._con.extract_statements(sql)
        except duckdb.Error as error:
            raise SQLRejected(f"invalid SQL: {error}") from None
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise SQLRejected("only a single SELECT statement is allowed")
        with self._lock:
            # DuckDB types "WITH x AS (UPDATE ...) SELECT" as SELECT, so block writes here too.
            self._con.execute("BEGIN TRANSACTION READ ONLY")
            timer = threading.Timer(self.timeout_s, self._con.interrupt)
            timer.start()
            try:
                cursor = self._con.execute(statements[0])
                columns = [d[0] for d in cursor.description]
                rows = cursor.fetchmany(self.max_rows + 1)
            except duckdb.InterruptException:
                raise SQLRejected(f"query exceeded {self.timeout_s}s") from None
            except duckdb.Error as error:
                raise SQLRejected(str(error)) from None
            finally:
                timer.cancel()
                self._con.execute("ROLLBACK")
        kept, size = [], 0
        for row in rows[: self.max_rows]:
            cells = [_cap(v) for v in row]
            size += sum(len(str(v)) for v in cells)
            if size > MAX_RESULT_CHARS:
                break
            kept.append(cells)
        return {"columns": columns, "rows": kept, "truncated": len(kept) < len(rows)}
