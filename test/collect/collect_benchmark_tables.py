#!/usr/bin/env python3
"""
Collect reproducible environment metadata and profile the current SIEM ablation runner.

Run from the repository root:
  python test/collect/collect_benchmark_tables.py env --data-path dataset/parquet
  python test/collect/collect_benchmark_tables.py profile-ablation \
    --root dataset/parquet --day 2026-06-21 \
    --transform artifacts/preprocessing/transform.npz \
    --output artifacts/benchmark/profile_2026-06-21_50k \
    --sample-rows 50000 --temporal-bins 5 --max-chunks 5

Requires psutil for RSS measurements:
  python -m pip install psutil
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


def command_output(args, timeout=8):
    try:
        p = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
        return p.stdout.strip() if p.returncode == 0 else None
    except Exception:
        return None


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def cpu_model():
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[-1].strip()
        except Exception:
            pass
        return command_output(["bash", "-lc", "lscpu | grep -m1 'Model name'"])
    if sys.platform == "darwin":
        return command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    if os.name == "nt":
        return command_output([
            "powershell", "-NoProfile", "-Command",
            "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"
        ])
    return platform.processor() or None


def cpu_topology():
    result = {
        "model": cpu_model() or platform.processor() or "unavailable",
        "physical_cores": None,
        "logical_threads": os.cpu_count(),
    }
    try:
        import psutil
        result["physical_cores"] = psutil.cpu_count(logical=False)
        result["logical_threads"] = psutil.cpu_count(logical=True)
    except Exception:
        if sys.platform.startswith("linux"):
            out = command_output(["bash", "-lc", "lscpu -p=Core,Socket"])
            if out:
                pairs = {
                    tuple(line.split(","))
                    for line in out.splitlines()
                    if line and not line.startswith("#") and "," in line
                }
                result["physical_cores"] = len(pairs)
    return result


def memory_info():
    result = {"installed_bytes": None, "installed_gb": None, "speed_mhz": None}
    try:
        import psutil
        total = int(psutil.virtual_memory().total)
        result["installed_bytes"] = total
        result["installed_gb"] = round(total / (1024 ** 3), 3)
    except Exception:
        if sys.platform.startswith("linux"):
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        result["installed_bytes"] = kb * 1024
                        result["installed_gb"] = round(kb / (1024 ** 2), 3)
                        break
            except Exception:
                pass
    if os.name == "nt":
        raw = command_output([
            "powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_PhysicalMemory | "
            "Select-Object -ExpandProperty Speed | ConvertTo-Json -Compress"
        ])
        if raw:
            try:
                vals = json.loads(raw)
                if not isinstance(vals, list):
                    vals = [vals]
                vals = [int(v) for v in vals if v is not None]
                result["speed_mhz"] = vals
            except Exception:
                pass
    elif sys.platform.startswith("linux"):
        raw = command_output(["bash", "-lc", "sudo -n dmidecode -t memory 2>/dev/null"])
        if raw:
            speeds = []
            for line in raw.splitlines():
                if line.strip().startswith("Configured Memory Speed:"):
                    speeds.append(line.split(":", 1)[1].strip())
            if speeds:
                result["speed_mhz"] = speeds
    return result


def storage_info(target_path):
    target = Path(target_path).resolve()
    result = {
        "target_path": str(target),
        "exists": target.exists(),
        "filesystem": None,
        "mount_point": None,
        "capacity_bytes": None,
        "free_bytes": None,
        "device_details": None,
    }
    try:
        usage = shutil.disk_usage(target if target.exists() else target.parent)
        result["capacity_bytes"] = usage.total
        result["free_bytes"] = usage.free
        result["capacity_gb"] = round(usage.total / (1024 ** 3), 3)
        result["free_gb"] = round(usage.free / (1024 ** 3), 3)
    except Exception:
        pass

    try:
        import psutil
        candidates = []
        for part in psutil.disk_partitions(all=False):
            try:
                mount = Path(part.mountpoint).resolve()
                if target == mount or mount in target.parents:
                    candidates.append((len(str(mount)), part))
            except Exception:
                continue
        if candidates:
            _, part = max(candidates, key=lambda x: x[0])
            result["filesystem"] = part.fstype or None
            result["mount_point"] = part.mountpoint
            result["device"] = part.device
    except Exception:
        pass

    if sys.platform.startswith("linux"):
        result["device_details"] = command_output([
            "bash", "-lc",
            "lsblk -o NAME,TYPE,SIZE,MODEL,ROTA,FSTYPE,MOUNTPOINT -J"
        ], timeout=10)
    elif os.name == "nt":
        result["device_details"] = command_output([
            "powershell", "-NoProfile", "-Command",
            "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,Size "
            "| ConvertTo-Json -Depth 3 -Compress"
        ], timeout=10)
    elif sys.platform == "darwin":
        result["device_details"] = command_output(["diskutil", "list"])
    return result


def git_info(root):
    root = Path(root).resolve()
    def git(*args):
        return command_output(["git", "-C", str(root), *args])
    status = git("status", "--porcelain")
    return {
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "short_commit": git("rev-parse", "--short", "HEAD"),
        "working_tree_status": status,
        "is_working_tree_clean": None if status is None else not bool(status),
    }


def collect_environment(repo_root, data_path):
    root = Path(repo_root).resolve()
    return {
        "collected_at_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "cpu": cpu_topology(),
        "ram": memory_info(),
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "libraries": {
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "pyarrow": package_version("pyarrow"),
            "psutil": package_version("psutil"),
        },
        "git": git_info(root),
        "storage": storage_info(data_path),
    }


class StageProfiler:
    def __init__(self, psutil_module, interval=0.02):
        self.psutil = psutil_module
        self.process = psutil_module.Process(os.getpid())
        self.interval = interval
        self.data = {}

    @contextmanager
    def measure(self, name, records=0):
        start = time.perf_counter()
        try:
            peak = self.process.memory_info().rss
        except Exception:
            peak = 0
        stop_event = threading.Event()

        def sample():
            nonlocal peak
            while not stop_event.wait(self.interval):
                try:
                    peak = max(peak, self.process.memory_info().rss)
                except Exception:
                    pass

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        info = {"records": int(records or 0)}
        try:
            yield info
        finally:
            stop_event.set()
            thread.join(timeout=1)
            try:
                peak = max(peak, self.process.memory_info().rss)
            except Exception:
                pass
            elapsed = time.perf_counter() - start
            row = self.data.setdefault(name, {
                "calls": 0, "seconds": 0.0, "records": 0, "peak_rss_bytes": 0
            })
            row["calls"] += 1
            row["seconds"] += elapsed
            row["records"] += int(info.get("records", 0) or 0)
            row["peak_rss_bytes"] = max(row["peak_rss_bytes"], int(peak))

    def call(self, name, records, fn, *args, **kwargs):
        with self.measure(name, records=records):
            return fn(*args, **kwargs)

    def formatted(self):
        out = {}
        for name, row in self.data.items():
            seconds = row["seconds"]
            out[name] = {
                "calls": row["calls"],
                "time_seconds": round(seconds, 6),
                "peak_rss_gb_sampled": round(row["peak_rss_bytes"] / (1024 ** 3), 4),
                "records_processed": row["records"],
                "throughput_records_per_second": (
                    round(row["records"] / seconds, 2) if seconds > 0 and row["records"] else None
                ),
            }
        return out


def run_profile(args):
    try:
        import psutil
    except ImportError as exc:
        raise SystemExit(
            "psutil is required for Peak RSS sampling. Run: python -m pip install psutil"
        ) from exc

    repo_root = Path.cwd().resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import scripts.run_ablation_study as runner
    import graph.pilot as pilot_module

    profiler = StageProfiler(psutil)
    output = Path(args.output).resolve()
    original = {}
    read_counter = {"rows": 0}

    # Count every raw Parquet batch transformed by extract_features. The first
    # next() includes Parquet scan, canonicalization, feature extraction,
    # chronological ordering and temporal sampling.
    original["extract_features"] = pilot_module.extract_features
    def counted_extract_features(batch):
        read_counter["rows"] += int(getattr(batch, "num_rows", 0))
        return original["extract_features"](batch)
    pilot_module.extract_features = counted_extract_features

    original["chunks"] = runner.chunks
    def timed_chunks(*a, **kw):
        iterator = iter(original["chunks"](*a, **kw))
        while True:
            before = read_counter["rows"]
            try:
                with profiler.measure("read_validation_and_temporal_sampling") as m:
                    item = next(iterator)
                    m["records"] = read_counter["rows"] - before
            except StopIteration:
                return
            yield item
    runner.chunks = timed_chunks

    # ZCA transform application (the fitted transform is loaded, not refitted).
    transform_cls = runner.Transform
    original["transform_apply"] = transform_cls.apply
    def timed_apply(self, x):
        return profiler.call(
            "preprocessing_and_zca_application", len(x),
            original["transform_apply"], self, x
        )
    transform_cls.apply = timed_apply

    # Raw and representative kNN candidate search + sparse graph construction.
    original["build_indexed_graph"] = runner.build_indexed_graph
    def timed_graph(x, b, c, *a, **kw):
        return profiler.call(
            "neighbor_search_and_graph_construction", len(x),
            original["build_indexed_graph"], x, b, c, *a, **kw
        )
    runner.build_indexed_graph = timed_graph

    # C/Q/D representative selection stage used by the current ablation runner.
    original["selection"] = runner._selection
    def timed_selection(x, b, c, *a, **kw):
        return profiler.call(
            "HSARS_C_Q_D_representative_selection", len(x),
            original["selection"], x, b, c, *a, **kw
        )
    runner._selection = timed_selection

    # Direct SCRAC clustering stage.
    original["scrac"] = runner._run_scrac
    def timed_scrac(x, b, c, mass, adjacency, selected, a, chunk_index, **kw):
        return profiler.call(
            "direct_SCRAC", len(x), original["scrac"],
            x, b, c, mass, adjacency, selected, a, chunk_index, **kw
        )
    runner._run_scrac = timed_scrac

    # Chunk-level weighted quotient graph construction.
    original["quotient"] = runner.quotient_graph
    def timed_quotient(adjacency, assignment, *a, **kw):
        return profiler.call(
            "chunk_level_quotient_graph", len(assignment),
            original["quotient"], adjacency, assignment, *a, **kw
        )
    runner.quotient_graph = timed_quotient

    # Output artifact writes only; raw input reads are counted in the read stage.
    original["write_text"] = Path.write_text
    def timed_write_text(path, data, *a, **kw):
        try:
            in_output = path.resolve() == output or output in path.resolve().parents
        except Exception:
            in_output = False
        if in_output:
            return profiler.call("artifact_IO_and_writes", 0, original["write_text"], path, data, *a, **kw)
        return original["write_text"](path, data, *a, **kw)
    Path.write_text = timed_write_text

    original["csv_writeheader"] = csv.DictWriter.writeheader
    original["csv_writerows"] = csv.DictWriter.writerows
    def timed_writeheader(writer, *a, **kw):
        return profiler.call("artifact_IO_and_writes", 0, original["csv_writeheader"], writer, *a, **kw)
    def timed_writerows(writer, rows, *a, **kw):
        try:
            count = len(rows)
        except Exception:
            count = 0
        return profiler.call("artifact_IO_and_writes", count, original["csv_writerows"], writer, rows, *a, **kw)
    csv.DictWriter.writeheader = timed_writeheader
    csv.DictWriter.writerows = timed_writerows

    run_args = SimpleNamespace(
        full_day=False,
        max_chunks=args.max_chunks,
        chunk_size=args.chunk_size,
        sample_rows=args.sample_rows,
        temporal_bins=args.temporal_bins,
        seed=42,
        graph_k=12,
        degree_cap=20,
        edge_threshold=0.85,
        complete_link_threshold=0.85,
        capacity=200,
        lambda_size=0.20,
        acceptance_threshold=0.75,
        structural_weight=0.35,
        rarity_weight=0.25,
        diversity_weight=0.40,
        candidate_pool=64,
        candidate_eps=0.2,
        block_size=128,
        representative_ratio=0.10,
        overwrite=False,
    )

    try:
        with profiler.measure("total_ablation_runner_pipeline", records=args.sample_rows):
            report = runner.run_ablation(
                Path(args.root), args.day, Path(args.transform), output, run_args
            )
    finally:
        runner.chunks = original["chunks"]
        pilot_module.extract_features = original["extract_features"]
        transform_cls.apply = original["transform_apply"]
        runner.build_indexed_graph = original["build_indexed_graph"]
        runner._selection = original["selection"]
        runner._run_scrac = original["scrac"]
        runner.quotient_graph = original["quotient"]
        Path.write_text = original["write_text"]
        csv.DictWriter.writeheader = original["csv_writeheader"]
        csv.DictWriter.writerows = original["csv_writerows"]

    metrics = profiler.formatted()
    metrics["daily_aggregation"] = {
        "status": "not_executed",
        "reason": "The current run_ablation_study runner stops at chunk-level analysis."
    }
    metrics["monthly_aggregation_and_monthly_quotient"] = {
        "status": "not_executed",
        "reason": "The current run_ablation_study runner does not build the daily/monthly hierarchy."
    }

    result = {
        "status": report.get("status"),
        "runner": "scripts.run_ablation_study.run_ablation",
        "day": args.day,
        "sample_rows_processed": report.get("sample", {}).get("sample_rows_processed"),
        "chunks_processed": report.get("sample", {}).get("chunks_processed"),
        "sample_rows_requested": args.sample_rows,
        "chunk_size": args.chunk_size,
        "parameters": {
            "representative_ratio": run_args.representative_ratio,
            "graph_k": run_args.graph_k,
            "degree_cap": run_args.degree_cap,
            "edge_threshold": run_args.edge_threshold,
            "complete_link_threshold": run_args.complete_link_threshold,
            "capacity": run_args.capacity,
            "lambda_size": run_args.lambda_size,
            "acceptance_threshold": run_args.acceptance_threshold,
            "structural_weight": run_args.structural_weight,
            "rarity_weight": run_args.rarity_weight,
            "diversity_weight": run_args.diversity_weight,
            "candidate_pool": run_args.candidate_pool,
            "candidate_eps": run_args.candidate_eps,
            "block_size": run_args.block_size,
            "seed": run_args.seed,
        },
        "transform_mode": "pre-fitted transform loaded; application timed; fitting excluded",
        "rss_method": "psutil RSS sampled every 20 ms; short peaks may be under-sampled",
        "metrics": metrics,
        "runner_runtime_seconds": report.get("runtime_seconds"),
        "outputs": {
            "ablation_report": str(output / "ablation_report.json"),
            "ablation_summary": str(output / "ablation_summary.csv"),
            "profile_report": str(output / "profile_report.json"),
        },
        "limitations": [
            "This is the current chunk-level ablation runner, not the full temporal pipeline.",
            "Daily and monthly aggregation are not executed and must remain unfilled.",
            "The ZCA transform is loaded from an existing artifact; fitting time is not included.",
            "HSARS C/Q/D timing refers to the current scored representative selector called by this runner.",
            "Throughput uses records passed into each measured function; stages operate on different row counts.",
            "Peak RSS is sampled process RSS, not an OS-level exact per-stage high-water mark.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "profile_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("env", help="Collect CPU/RAM/OS/Python/library/Git/storage metadata.")
    env.add_argument("--repo-root", default=".")
    env.add_argument("--data-path", default="dataset/parquet")
    env.add_argument("--output", default="benchmark_environment.json")

    prof = sub.add_parser("profile-ablation", help="Profile stages executed by run_ablation_study.")
    prof.add_argument("--root", default="dataset/parquet")
    prof.add_argument("--day", default="2026-06-21")
    prof.add_argument("--transform", default="artifacts/preprocessing/transform.npz")
    prof.add_argument("--output", required=True)
    prof.add_argument("--sample-rows", type=int, default=50000)
    prof.add_argument("--temporal-bins", type=int, default=5)
    prof.add_argument("--chunk-size", type=int, default=10000)
    prof.add_argument("--max-chunks", type=int, default=5)

    args = parser.parse_args()
    if args.command == "env":
        result = collect_environment(args.repo_root, args.data_path)
        Path(args.output).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "profile-ablation":
        run_profile(args)


if __name__ == "__main__":
    main()