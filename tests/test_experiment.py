"""Tests for experiment tracking: run folders, config snapshots, stats files and the run log."""
import csv
import hashlib
import json

import pandas as pd
import pytest

import experiment as E


@pytest.fixture
def table():
    return pd.DataFrame(
        {
            "CAGR": [0.20123, 0.149],
            "Vol": [0.1971, 0.169],
            "Sharpe": [1.0349, 0.91],
            "MaxDD": [-0.3021, -0.337],
            "Turnover/yr": [6.83, float("nan")],
        },
        index=["Momentum (with costs)", "Buy & hold SPY"],
    )


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point experiment tracking at a temporary folder (outside any git repo)."""
    monkeypatch.setattr(E.C, "ROOT", tmp_path)
    monkeypatch.setattr(E.C, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(E, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(E, "RUNS_LOG", tmp_path / "results" / "runs.csv")
    return tmp_path


def test_stats_csv_matches_the_saved_experiments(table):
    saved = pd.read_csv(E.C.ROOT / "results" / "exp_002_equal_weight_benchmark" / "stats.csv")
    formatted = E._format_stats_csv(table)
    assert list(formatted.columns) == list(saved.columns)
    first = formatted.iloc[0]
    assert (first["cagr"], first["vol"], first["sharpe"], first["max_drawdown"], first["turnover_per_year"]) == (
        "0.201", "0.197", "1.03", "-0.302", "6.8")
    assert formatted.iloc[1]["turnover_per_year"] == ""


def test_next_id_follows_existing_runs(sandbox):
    (sandbox / "results" / "exp_007_old").mkdir(parents=True)
    (sandbox / "results" / "notes").mkdir()
    assert E._next_id() == 8


def test_save_run_writes_snapshot_stats_and_log(sandbox, table, capsys):
    data_dir = sandbox / "data"
    data_dir.mkdir()
    (data_dir / "prices.csv").write_text("date,A\n2024-01-02,100\n", encoding="utf-8")
    expected_fp = hashlib.sha256((data_dir / "prices.csv").read_bytes()).hexdigest()[:12]

    first = E.save_run("Equal Weight!", table, console_text="report", note="added EW")
    second = E.save_run("trend filter", table)

    assert first.name == "exp_001_equal_weight"
    assert second.name == "exp_002_trend_filter"

    snapshot = json.loads((first / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["experiment"] == "exp_001_equal_weight"
    assert snapshot["git_commit"] == "uncommitted"  # the sandbox is not a git repo
    assert snapshot["variants"] == list(table.index)
    assert snapshot["change_vs_previous"] == "added EW"
    assert snapshot["universe_size"] == len(E.C.UNIVERSE)
    assert (first / "output.txt").read_text(encoding="utf-8") == "report"
    assert (first / "stats.csv").exists()
    assert not (second / "output.txt").exists()

    with open(sandbox / "results" / "runs.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["id", "date", "name", "git_commit", "dirty", "data_fingerprint", "note"]
    assert [r[0] for r in rows[1:]] == ["1", "2"]
    assert rows[1][5] == expected_fp
    assert "uncommitted changes" in capsys.readouterr().out
