"""Unit tests for the query_companies_sql read-only guard.

Guard-only tests run without a real warehouse; DB-touching tests use a
throwaway temp DuckDB via monkeypatched DB_PATH.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import duckdb
import pytest

_spec = importlib.util.spec_from_file_location(
    "mcp_server", Path(__file__).parents[1] / "src/mcp_server/mcp_server.py"
)
mcp_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp_server)


# ---------- pure guard paths (no DB touched) ----------

@pytest.mark.parametrize("sql", [
    "DROP TABLE companies_house_entities",
    "DELETE FROM companies_house_entities",
    "UPDATE companies_house_entities SET companyname='x'",
    "INSERT INTO companies_house_entities VALUES ('x')",
    "ATTACH DATABASE '/tmp/evil.duckdb' AS evil",
    "PRAGMA whatever",  # non-SELECT/WITH start is rejected outright
])
def test_write_and_ddl_rejected(sql):
    out = mcp_server.query_companies_sql(sql)
    assert out.startswith("ERROR:")


def test_select_with_embedded_write_keyword_rejected():
    out = mcp_server.query_companies_sql(
        "SELECT * FROM companies_house_entities WHERE x = (SELECT 'a' WHERE COPY t TO 'f')"
    )
    assert out.startswith("ERROR:")


def test_file_functions_blocked_by_external_access(tmp_path, monkeypatch):
    # enable_external_access=false is the engine-level guard — a query that
    # survives the blacklist still can't touch the filesystem.
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE t AS SELECT 1 AS a")
    monkeypatch.setattr(mcp_server, "DB_PATH", db)

    out = mcp_server.query_companies_sql("SELECT * FROM read_csv('/etc/passwd')")
    assert "Permission Error" in out or "disabled" in out or "ERROR" in out.upper()


# ---------- allowed paths (temp DB) ----------

def test_plain_select_runs(tmp_path, monkeypatch):
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE companies_house_entities AS SELECT 'ACME' AS companyname")
    monkeypatch.setattr(mcp_server, "DB_PATH", db)

    out = mcp_server.query_companies_sql("SELECT companyname FROM companies_house_entities")
    assert "ACME" in out


def test_limit_appended_when_missing(tmp_path, monkeypatch):
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE companies_house_entities AS SELECT range AS a FROM range(100)")
    monkeypatch.setattr(mcp_server, "DB_PATH", db)

    out = mcp_server.query_companies_sql("SELECT a FROM companies_house_entities")
    # 100 rows exist, output capped at 50 — markdown table shows ~50 data rows
    assert out.count("|---") == 1 and len(out.splitlines()) <= 54
