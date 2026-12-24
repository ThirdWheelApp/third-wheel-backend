"""Background work waits for the database schema, and the import warm-up covers every lazy import."""

import ast
import asyncio
import logging
import pathlib
import sys
import time

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture()
def recorded(monkeypatch):
    """Replace the sweeper and the warm-up with recorders; restore the schema status afterwards."""
    events = []
    monkeypatch.setitem(main.schema_startup_status, "status", "not_started")
    monkeypatch.setattr(main.settings, "SESSION_SWEEPER_ENABLED", True)
    monkeypatch.setattr(main, "warm_up_imports", lambda: events.append("warm_up"))

    async def fake_sweeper():
        events.append(("sweeper", main.schema_startup_status["status"]))

    monkeypatch.setattr("app.therapy.lifecycle.run_sweeper", fake_sweeper)
    return events


def test_sweeper_starts_only_after_a_slow_schema_creation(monkeypatch, recorded):
    def slow_schema():
        main.schema_startup_status["status"] = "running"
        time.sleep(0.5)
        main.schema_startup_status["status"] = "ready"

    monkeypatch.setattr(main, "initialize_database_schema", slow_schema)
    monkeypatch.setattr(main.settings, "STARTUP_DB_INIT_WAIT_SECONDS", 0)
    with TestClient(main.app):
        deadline = time.monotonic() + 10
        while len(recorded) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
    assert recorded == ["warm_up", ("sweeper", "ready")]


def test_nothing_starts_when_schema_creation_fails(recorded):
    async def run():
        async def failed():
            main.schema_startup_status["status"] = "failed"

        await main.run_after_schema_ready(asyncio.create_task(failed()))

    asyncio.run(run())
    assert recorded == []


def test_shutdown_while_waiting_leaves_schema_creation_running(recorded):
    async def run():
        async def schema():
            await asyncio.sleep(0.2)
            main.schema_startup_status["status"] = "ready"

        schema_task = asyncio.create_task(schema())
        background = asyncio.create_task(main.run_after_schema_ready(schema_task))
        await asyncio.sleep(0.01)
        background.cancel()
        with pytest.raises(asyncio.CancelledError):
            await background
        await schema_task  # still runs to the end
        return schema_task.cancelled()

    assert asyncio.run(run()) is False
    assert recorded == []


def _imports_inside_functions():
    """Every app module imported inside a function body anywhere in the app package."""
    app_dir = pathlib.Path(main.__file__).resolve().parent
    root = app_dir.parent

    def is_module(name):
        path = root.joinpath(*name.split("."))
        return path.with_suffix(".py").exists() or (path / "__init__.py").exists()

    found = set()
    for path in app_dir.rglob("*.py"):
        if path.name.startswith("._") or "migrations" in path.parts:
            continue
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if isinstance(node, ast.Import):
                    found.update(a.name for a in node.names if a.name.split(".")[0] == "app")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "app":
                    for alias in node.names:
                        sub = f"{node.module}.{alias.name}"
                        found.add(sub if is_module(sub) else node.module)
    return found


def test_warm_up_list_covers_every_import_inside_a_function():
    lazy = _imports_inside_functions()
    assert "app.context_graph.service" in lazy  # the scan itself works
    missing = sorted(lazy - set(main.WARM_UP_MODULES))
    assert not missing, f"add these to WARM_UP_MODULES in app/main.py: {missing}"


def test_warm_up_imports_every_module_without_warnings(caplog):
    with caplog.at_level(logging.WARNING):
        main.warm_up_imports()
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert [name for name in main.WARM_UP_MODULES if name not in sys.modules] == []
