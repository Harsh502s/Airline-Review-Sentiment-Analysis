import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).parent))

from rag_fixtures import fake_llm, make_store, reviews

from airline_reviews.agents.graph import REFUSAL, SQL_FAILED, build_agent
from airline_reviews.agents.mcp_server import build_server
from airline_reviews.agents.sql import MAX_CELL_CHARS, MAX_RESULT_CHARS, SQLRejected, SQLTool
from airline_reviews.agents.tools import Tools
from airline_reviews.rag.answer import NO_DATA


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "reviews.parquet"
    reviews().to_parquet(path)
    return path


@pytest.fixture(scope="module")
def tools(parquet):
    return Tools(store=make_store(), sql=SQLTool(parquet, max_rows=2, timeout_s=1))


@pytest.mark.parametrize("sql", [
    "DROP TABLE reviews", "DELETE FROM reviews", "UPDATE reviews SET label=1",
    "INSERT INTO reviews SELECT * FROM reviews", "SELECT 1; DROP TABLE reviews",
    "WITH x AS (SELECT 1) DELETE FROM reviews", "COPY reviews TO 'out.csv'",
    "ATTACH 'x.db'", "SET enable_external_access=true", "PRAGMA database_list",
    "SELECT * FROM read_text('pyproject.toml')", "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM glob('*')", "not sql", "",
])
def test_destructive_and_escaping_sql_is_rejected(tools, sql):
    with pytest.raises(SQLRejected):
        tools.sql.run(sql)
    assert tools.sql.run("SELECT count(*) FROM reviews")["rows"] == [[4]]


def test_row_limit_and_timeout(tools):
    result = tools.sql.run("SELECT * FROM reviews")
    assert len(result["rows"]) == 2 and result["truncated"]
    with pytest.raises(SQLRejected, match="exceeded"):
        tools.sql.run("SELECT sum(a.range * b.range) FROM range(10000000) a, range(10000000) b")


def run(tmp_path, tools, *replies):
    llm, _ = fake_llm(tmp_path, *replies)
    return build_agent(llm, tools).invoke({"question": "q"})


def test_routes(tmp_path, tools):
    for i, reply in enumerate([{"route": "refuse"}, {"route": "drop"}, "junk"]):
        assert run(tmp_path / str(i), tools, reply)["answer"] == REFUSAL
    out = run(tmp_path / "s", tools, {"route": "search"}, {"query": "baggage"},
              {"sentences": [{"text": "Bags lost.", "citations": ["a-2"]}]})
    assert out["citations"] == ["a-2"]
    out = run(tmp_path / "q", tools, {"route": "sql"}, {"sql": "SELECT count(*) AS n FROM reviews"})
    assert out["answer"].splitlines() == ["n", "---", "4", "", "SQL: SELECT count(*) AS n FROM reviews"]


def test_sql_repair_failure_and_empty(tmp_path, tools):
    bad = {"sql": "DROP TABLE reviews"}
    assert run(tmp_path / "a", tools, {"route": "sql"}, bad, bad)["answer"] == SQL_FAILED
    empty = {"sql": "SELECT avg(label) FROM reviews WHERE airline = 'none'"}
    assert run(tmp_path / "b", tools, {"route": "sql"}, bad, empty)["answer"].startswith(NO_DATA + "\n\nSQL: ")


def test_mcp_tools(tools):
    server = build_server(tools)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"search_reviews", "query_reviews_sql"}
    out = asyncio.run(server.call_tool("search_reviews", {"query": "baggage", "airline": "Testair"}))
    assert "a-2" in out.content[0].text and "b-3" not in out.content[0].text
    out = asyncio.run(server.call_tool(
        "query_reviews_sql", {"sql": "SELECT max(review_date) AS d FROM reviews"}))
    assert json.loads(out.content[0].text)["rows"][0][0].startswith("2025-06-20")
    with pytest.raises(ToolError, match="SELECT"):
        asyncio.run(server.call_tool("query_reviews_sql", {"sql": "DROP TABLE reviews"}))


@pytest.mark.parametrize("sql", [
    "WITH x AS (UPDATE reviews SET label=1 RETURNING 1) SELECT * FROM x",
    "WITH x AS (DELETE FROM reviews RETURNING 1) SELECT * FROM x",
    "WITH x AS (INSERT INTO reviews SELECT * FROM reviews RETURNING 1) SELECT * FROM x",
])
def test_data_modifying_cte_cannot_write(tools, sql):
    check = "SELECT count(*), sum(label), count(label) FROM reviews"
    before = tools.sql.run(check)["rows"]
    with pytest.raises(SQLRejected):
        tools.sql.run(sql)
    assert tools.sql.run(check)["rows"] == before


def test_cell_and_result_size_are_capped(parquet):
    sql = SQLTool(parquet)
    cell = sql.run("SELECT repeat('x', 100000) AS a, list(repeat('y', 100000)) AS b FROM reviews")
    assert all(len(v) == MAX_CELL_CHARS + 3 for v in cell["rows"][0])
    big = sql.run("SELECT repeat('x', 100000) FROM range(100)")
    assert big["truncated"] and sum(len(r[0]) for r in big["rows"]) <= MAX_RESULT_CHARS
    limit = sql.run("SELECT current_setting('memory_limit')")["rows"][0][0]
    assert limit.endswith("MiB") and float(limit.split()[0]) < 512


@pytest.mark.parametrize("query, reads", [
    ("SELECT count(*) FROM reviews", True),
    ("WITH x AS (SELECT * FROM Reviews) SELECT avg(label) FROM x", True),
    ("SELECT (SELECT count(*) FROM main.reviews) AS n", True),
    ("SELECT 4.2 AS avg_rating", False),
    ("SELECT 'reviews' FROM range(3)", False),
    ("WITH x AS (SELECT * FROM reviews) SELECT 42", False),
    ("WITH reviews AS (SELECT 42 AS n) SELECT * FROM reviews", False),
])
def test_reads_table(tools, query, reads):
    assert tools.sql.reads_table(query) is reads


def test_sql_answer_must_read_reviews(tmp_path, tools):
    made_up = {"sql": "SELECT 97 AS n"}
    assert run(tmp_path, tools, {"route": "sql"}, made_up, made_up)["answer"] == SQL_FAILED
