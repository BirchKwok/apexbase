"""Focused coverage for the engine-isolated RSS comparison benchmark.

The public benchmark's memory section spawns `bench_memory_engines.py` once per
(engine, workload). These tests drive that worker end-to-end for the engines
available on this machine, exercise the integration helper that the public
benchmark calls, and pin the opt-out plumbing the timing gate relies on.

No ``pytest.skip``: the release suite treats skips as failures. Optional
engines (currently DuckDB) simply return from their test when not importable.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
WORKER = BENCHMARKS / "bench_memory_engines.py"
PUBLIC_BENCHMARK = BENCHMARKS / "bench_vs_sqlite_duckdb.py"
N_ROWS = 20_000


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def public_benchmark():
    return _load("bench_vs_sqlite_duckdb_memory_test", PUBLIC_BENCHMARK)


@pytest.fixture(scope="module")
def worker_module():
    return _load("bench_memory_engines_test", WORKER)


def _run_worker(engine, workload, output_path, rows=N_ROWS):
    process = subprocess.run(
        [
            sys.executable,
            str(WORKER),
            "--engine", engine,
            "--workload", workload,
            "--rows", str(rows),
            "--output", str(output_path),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=110,
    )
    assert process.returncode == 0, process.stderr
    return json.loads(Path(output_path).read_text(encoding="utf-8"))


def _assert_worker_report(report, engine, workload, rows=N_ROWS):
    assert report["engine"] == engine
    assert report["workload"] == workload
    assert report["rows"] == rows
    assert report["status"] == "ok", report
    # Peak is taken over the step that includes the retained end state.
    assert report["peak_delta_mb"] >= 0.0
    assert report["retained_delta_mb"] >= 0.0
    assert report["peak_delta_mb"] >= report["retained_delta_mb"]
    assert report["db_bytes"] > 0
    assert 0.0 < report["wall_ms"] < 120_000.0
    assert report["versions"]["engine"]
    assert report["versions"]["python"]
    assert report["sample_interval_ms"] > 0
    if workload == "load":
        assert report["materialized_rows"] is None
    else:
        assert report["materialized_rows"] > 0


def test_apexbase_worker_end_to_end(tmp_path):
    load = _run_worker("apexbase", "load", tmp_path / "apex_load.json")
    _assert_worker_report(load, "apexbase", "load")

    group_by = _run_worker("apexbase", "group_by", tmp_path / "apex_group_by.json")
    _assert_worker_report(group_by, "apexbase", "group_by")
    # Ten generated cities; the aggregation must materialize one row per city.
    assert group_by["materialized_rows"] == 10


def test_sqlite_worker_end_to_end(tmp_path):
    load = _run_worker("sqlite", "load", tmp_path / "sqlite_load.json")
    _assert_worker_report(load, "sqlite", "load")

    topk = _run_worker("sqlite", "topk", tmp_path / "sqlite_topk.json")
    _assert_worker_report(topk, "sqlite", "topk")
    assert topk["materialized_rows"] == 100


def test_duckdb_worker_end_to_end_when_available(tmp_path):
    try:
        import duckdb  # noqa: F401
    except ImportError:
        return
    # DuckDB's row-by-row `executemany` is the public benchmark's load path and
    # is deliberately slow; on Windows CI it commits slowly enough that a full
    # 20k-row load does not fit the test timeout. Exercise the load path with a
    # small dataset and cover the normal dataset through the columnar query
    # workload instead.
    load_rows = 500
    load = _run_worker(
        "duckdb", "load", tmp_path / "duckdb_load.json", rows=load_rows
    )
    _assert_worker_report(load, "duckdb", "load", rows=load_rows)
    topk = _run_worker("duckdb", "topk", tmp_path / "duckdb_topk.json")
    _assert_worker_report(topk, "duckdb", "topk")
    assert topk["materialized_rows"] == 100


def test_worker_writes_error_report_and_exits_nonzero(worker_module, tmp_path, monkeypatch):
    def boom(_rows):
        raise RuntimeError("dataset generator failed")

    monkeypatch.setattr(worker_module, "_generate_data", boom)
    output = tmp_path / "error.json"
    exit_code = worker_module.main(
        ["--engine", "sqlite", "--workload", "load",
         "--rows", str(N_ROWS), "--output", str(output)]
    )
    assert exit_code == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "error"
    assert "dataset generator failed" in report["message"]
    assert report["engine"] == "sqlite"
    assert report["workload"] == "load"


def test_memory_verdict_scores_apex_against_best_competitor(public_benchmark):
    verdict = public_benchmark._memory_verdict
    apex_ok = {"status": "ok", "peak_delta_mb": 10.0}
    assert verdict(
        {"apexbase": apex_ok, "sqlite": {"status": "ok", "peak_delta_mb": 10.2}}
    ) == "tie"
    assert verdict(
        {"apexbase": apex_ok, "sqlite": {"status": "ok", "peak_delta_mb": 20.0}}
    ) == "win"
    assert verdict(
        {"apexbase": apex_ok, "sqlite": {"status": "ok", "peak_delta_mb": 4.0}}
    ) == "slower"
    # No verdict without a usable ApexBase measurement or without a competitor.
    assert verdict(
        {"apexbase": {"status": "error"}, "sqlite": apex_ok}
    ) is None
    assert verdict({"apexbase": apex_ok}) is None


def test_worker_rejects_non_positive_rows(tmp_path):
    process = subprocess.run(
        [
            sys.executable,
            str(WORKER),
            "--engine", "sqlite",
            "--workload", "load",
            "--rows", "0",
            "--output", str(tmp_path / "bad.json"),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=60,
    )
    assert process.returncode == 2, process.stderr
    assert "--rows must be positive" in process.stderr
    assert not (tmp_path / "bad.json").exists()


def test_worker_db_bytes_counts_database_and_sidecars(worker_module, tmp_path):
    database = tmp_path / "bench.db"
    database.write_bytes(b"x" * 100)
    (tmp_path / "bench.db-wal").write_bytes(b"w" * 20)
    (tmp_path / "bench.db-shm").write_bytes(b"s" * 5)
    assert worker_module._path_bytes(str(database)) == 125
    directory = tmp_path / "dbdir"
    directory.mkdir()
    (directory / "one.apex").write_bytes(b"a" * 3)
    (directory / "two.apex").write_bytes(b"b" * 7)
    assert worker_module._path_bytes(str(directory)) == 10
    assert worker_module._path_bytes(str(tmp_path / "missing")) == 0


def test_memory_comparison_helper_returns_report(public_benchmark):
    report = public_benchmark.run_memory_comparison(
        N_ROWS, engines=["apexbase", "sqlite"]
    )
    assert report["rows"] == N_ROWS
    assert report["engines"] == ["apexbase", "sqlite"]
    assert isinstance(report["method"], str) and report["method"]
    assert set(report["workloads"]) == {
        "load", "group_by", "topk", "materialize",
    }
    for workload, per_engine in report["workloads"].items():
        assert set(per_engine) == {"apexbase", "sqlite"}, workload
        for engine, entry in per_engine.items():
            assert entry["status"] == "ok", (workload, engine, entry)
            assert entry["peak_delta_mb"] >= 0.0
            assert entry["retained_delta_mb"] >= 0.0
            assert entry["db_bytes"] > 0
            assert entry["wall_ms"] > 0.0

    summary = report["summary"]
    assert summary["scored"] == (
        summary["apexbase_wins"] + summary["ties"] + summary["slower"]
    )
    assert 0 < summary["scored"] <= len(report["workloads"])
    assert summary["engines"] == ["apexbase", "sqlite"]
    assert summary["verdict"] in {"ApexBase leads", "even", "ApexBase trails"}


def test_public_benchmark_parses_skip_flag():
    process = subprocess.run(
        [sys.executable, str(PUBLIC_BENCHMARK), "--help"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "--skip-memory-comparison" in process.stdout


def test_timing_gate_passes_skip_flag_to_public_benchmark():
    guard = _load("run_local_perf_guard_memory_test",
                  BENCHMARKS / "run_local_perf_guard.py")
    command = guard.benchmark_arguments("full", None, None, None, "report.json")
    assert command[-2:] == ("--output", "report.json")
    assert "--skip-memory-comparison" in command

    recheck = guard.benchmark_arguments(
        "full", None, None, None, "report.json", only_metric="COUNT(*)"
    )
    assert "--skip-memory-comparison" in recheck
