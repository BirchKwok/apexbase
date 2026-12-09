"""Measure the resident-set (RSS) cost of one engine and one workload.

This is the worker behind the public benchmark's engine-isolated memory
comparison. Each invocation runs exactly one (engine, workload) pair in a
fresh interpreter, so the reported peak is not polluted by another engine's
allocator or caches. The dataset is the public benchmark's deterministic
generator, so the numbers line up with the timing tables.

Usage:
    python benchmarks/bench_memory_engines.py \\
        --engine apexbase --workload load --rows 1000000 --output /tmp/mem.json

Reported fields:
    peak_delta_mb      peak RSS during the measured step minus baseline
    retained_delta_mb  RSS after the measured step minus baseline
    wall_ms            wall time of the measured step
    db_bytes           on-disk database size after the engine was closed
    baseline/peak/after RSS in MB, materialized row count, versions

The baseline is taken after the data was generated and after all setup
(table creation, row-tuple preparation, prebuild for query workloads).
"""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import threading
import time

import psutil

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

WORKLOADS = ("load", "group_by", "topk", "materialize")
ENGINES = ("apexbase", "sqlite", "duckdb")

# Table name per engine. SQLite/DuckDB use the public benchmark's "bench";
# ApexBase follows its documented create_table("default")/use_table("default")
# API for the current table.
TABLE_NAME = {"apexbase": "default", "sqlite": "bench", "duckdb": "bench"}

DDL = (
    "CREATE TABLE {table} ("
    "name TEXT, age INTEGER, score DOUBLE, city TEXT, category TEXT)"
)
INSERT = (
    "INSERT INTO {table} (name, age, score, city, category) VALUES (?,?,?,?,?)"
)
# DuckDB's row-by-row ``executemany`` is the public benchmark's bulk-insert
# path (and deliberately kept for the load workload), but rebuilding a table
# for a query workload only needs the same rows, so it uses one columnar
# insert instead of paying that per-row cost again.
DUCKDB_BULK_INSERT = (
    "INSERT INTO {table} (name, age, score, city, category) "
    "SELECT * FROM (SELECT unnest(?::VARCHAR[]) AS name, "
    "unnest(?::BIGINT[]) AS age, unnest(?::DOUBLE[]) AS score, "
    "unnest(?::VARCHAR[]) AS city, unnest(?::VARCHAR[]) AS category)"
)
QUERY = {
    "group_by": "SELECT city, COUNT(*) AS n, AVG(score) AS avg FROM {table} GROUP BY city",
    "topk": "SELECT * FROM {table} ORDER BY score DESC LIMIT 100",
    "materialize": "SELECT * FROM {table}",
}
RSS_SAMPLE_INTERVAL_S = 0.025


class RssSampler:
    """Background thread recording peak process RSS at a fixed interval."""

    def __init__(self, interval_s=RSS_SAMPLE_INTERVAL_S):
        self._interval_s = interval_s
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = None
        self._peak_bytes = self._process.memory_info().rss

    def start(self):
        self._thread = threading.Thread(
            target=self._sample_loop, name="rss-sampler", daemon=True
        )
        self._thread.start()

    def _sample_loop(self):
        while not self._stop.wait(self._interval_s):
            try:
                rss = self._process.memory_info().rss
            except psutil.Error:
                return
            if rss > self._peak_bytes:
                self._peak_bytes = rss

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def peak(self, final_rss_bytes):
        return max(self._peak_bytes, final_rss_bytes)


def _rss_bytes():
    return psutil.Process().memory_info().rss


def _rss_mb(value):
    return round(value / (1024.0 * 1024.0), 3)


def _path_bytes(path):
    """Total bytes of a database file (plus journal) or directory tree."""
    if os.path.isfile(path):
        total = os.path.getsize(path)
    elif os.path.isdir(path):
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    else:
        total = 0
    for suffix in ("-wal", "-shm", "-journal"):
        companion = path + suffix
        if os.path.isfile(companion):
            total += os.path.getsize(companion)
    return total


def _row_tuples(data):
    return list(
        zip(
            data["name"],
            data["age"],
            data["score"],
            data["city"],
            data["category"],
        )
    )


def _measure(step):
    """Run one measured step and return its wall time and RSS deltas in bytes."""
    baseline = _rss_bytes()
    sampler = RssSampler()
    sampler.start()
    started = time.perf_counter()
    try:
        step()
    finally:
        wall_ms = (time.perf_counter() - started) * 1000.0
        sampler.stop()
        after = _rss_bytes()
    peak = sampler.peak(after)
    return {
        "baseline_bytes": baseline,
        "peak_bytes": peak,
        "after_bytes": after,
        "wall_ms": round(wall_ms, 3),
    }


def _metrics(measured, db_bytes, materialized_rows):
    baseline = measured["baseline_bytes"]
    return {
        "peak_delta_mb": _rss_mb(max(0, measured["peak_bytes"] - baseline)),
        "retained_delta_mb": _rss_mb(max(0, measured["after_bytes"] - baseline)),
        "wall_ms": measured["wall_ms"],
        "db_bytes": int(db_bytes),
        "baseline_rss_mb": _rss_mb(baseline),
        "peak_rss_mb": _rss_mb(measured["peak_bytes"]),
        "after_rss_mb": _rss_mb(measured["after_bytes"]),
        "sample_interval_ms": int(RSS_SAMPLE_INTERVAL_S * 1000),
        "materialized_rows": materialized_rows,
    }


def _apex_client(dirpath, drop_if_exists):
    from apexbase import ApexClient

    return ApexClient(dirpath=dirpath, drop_if_exists=drop_if_exists)


def _run_apexbase(data, workload, tmpdir):
    dbdir = os.path.join(tmpdir, "apex_db")
    if workload == "load":
        client = _apex_client(dbdir, drop_if_exists=True)
        try:
            client.create_table("default")
            client.use_table("default")
            measured = _measure(lambda: client.store(data))
            client.flush()
        finally:
            client.close()
        return _metrics(measured, _path_bytes(dbdir), None)

    client = _apex_client(dbdir, drop_if_exists=True)
    try:
        client.create_table("default")
        client.use_table("default")
        client.store(data)
        client.flush()
    finally:
        client.close()

    client = _apex_client(dbdir, drop_if_exists=False)
    try:
        client.use_table("default")
        sql = QUERY[workload].format(table="default")
        result = {}
        measured = _measure(
            lambda: result.update(rows=client.execute(sql).to_dict())
        )
    finally:
        client.close()
    return _metrics(measured, _path_bytes(dbdir), len(result["rows"]))


def _run_sqlite(workload, tmpdir, rows):
    db_path = os.path.join(tmpdir, "bench.db")
    table = TABLE_NAME["sqlite"]
    if workload == "load":
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(DDL.format(table=table))
            conn.commit()
            measured = _measure(
                lambda: (conn.executemany(INSERT.format(table=table), rows),
                         conn.commit())
            )
        finally:
            conn.close()
        return _metrics(measured, _path_bytes(db_path), None)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(DDL.format(table=table))
        conn.executemany(INSERT.format(table=table), rows)
        conn.commit()
    finally:
        conn.close()

    conn = sqlite3.connect(db_path)
    try:
        sql = QUERY[workload].format(table=table)
        result = {}
        measured = _measure(
            lambda: result.update(rows=conn.execute(sql).fetchall())
        )
    finally:
        conn.close()
    return _metrics(measured, _path_bytes(db_path), len(result["rows"]))


def _run_duckdb(data, workload, tmpdir):
    import duckdb

    db_path = os.path.join(tmpdir, "bench.duckdb")
    table = TABLE_NAME["duckdb"]
    if workload == "load":
        # Public-benchmark-compatible load path: row-by-row executemany.
        rows = _row_tuples(data)
        conn = duckdb.connect(db_path)
        try:
            conn.execute(DDL.format(table=table))
            measured = _measure(
                lambda: conn.executemany(INSERT.format(table=table), rows)
            )
        finally:
            conn.close()
        return _metrics(measured, _path_bytes(db_path), None)

    conn = duckdb.connect(db_path)
    try:
        conn.execute(DDL.format(table=table))
        conn.execute(
            DUCKDB_BULK_INSERT.format(table=table),
            [
                data["name"],
                data["age"],
                data["score"],
                data["city"],
                data["category"],
            ],
        )
    finally:
        conn.close()

    conn = duckdb.connect(db_path)
    try:
        sql = QUERY[workload].format(table=table)
        result = {}
        measured = _measure(
            lambda: result.update(rows=conn.execute(sql).fetchall())
        )
    finally:
        conn.close()
    return _metrics(measured, _path_bytes(db_path), len(result["rows"]))


def run_measured_step(engine, workload, data, tmpdir):
    """Measure one (engine, workload) pair inside ``tmpdir``."""
    if engine == "apexbase":
        return _run_apexbase(data, workload, tmpdir)
    if engine == "sqlite":
        return _run_sqlite(workload, tmpdir, _row_tuples(data))
    return _run_duckdb(data, workload, tmpdir)


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def collect_versions(engine):
    versions = {
        "python": platform.python_version(),
        "psutil": getattr(psutil, "__version__", "unknown"),
        "platform": platform.platform(),
    }
    try:
        if engine == "apexbase":
            versions["engine"] = _package_version("apexbase")
        elif engine == "sqlite":
            versions["engine"] = sqlite3.sqlite_version
        else:
            import duckdb

            versions["engine"] = duckdb.__version__
    except Exception as exc:  # engine unavailable: record why, report separately
        versions["engine"] = f"unavailable: {exc}"
    return versions


def _write_report(path, report):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


def _generate_data(rows):
    from bench_vs_sqlite_duckdb import generate_data

    return generate_data(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Isolated RSS measurement for one benchmark engine/workload"
    )
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--output", required=True, help="JSON report path")
    args = parser.parse_args(argv)

    if args.rows <= 0:
        parser.error("--rows must be positive")

    report = {
        "engine": args.engine,
        "workload": args.workload,
        "rows": args.rows,
        "status": "ok",
        "versions": collect_versions(args.engine),
    }
    tmpdir = None
    try:
        data = _generate_data(args.rows)
        tmpdir = tempfile.mkdtemp(prefix=f"apexbase_mem_{args.engine}_")
        report.update(run_measured_step(args.engine, args.workload, data, tmpdir))
    except Exception as exc:
        report["status"] = "error"
        report["message"] = f"{type(exc).__name__}: {exc}"
        _write_report(args.output, report)
        print(
            f"memory benchmark failed ({args.engine}/{args.workload}): "
            f"{report['message']}",
            file=sys.stderr,
        )
        return 1
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    _write_report(args.output, report)
    print(
        f"{args.engine}/{args.workload}: peak +{report['peak_delta_mb']:.1f} MB, "
        f"retained +{report['retained_delta_mb']:.1f} MB, "
        f"{report['wall_ms']:.1f} ms, {report['db_bytes']} bytes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
