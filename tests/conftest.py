"""Fixtures and builders shared by the regression files."""
from __future__ import annotations

import json

import pytest

from citefall.cli import main
from citefall.db import Store


@pytest.fixture
def db(tmp_path):
    return tmp_path / "t.db"


@pytest.fixture
def store(db):
    with Store(db) as s:
        yield s


@pytest.fixture
def cli(db, capsys):
    """Runs an agent command; returns (exit code, data or error)."""
    def run(*argv):
        capsys.readouterr()
        code = main(["--db", str(db), *map(str, argv)])
        out = json.loads(capsys.readouterr().out)
        return code, out["data"] if out["ok"] else out["error"]
    return run
