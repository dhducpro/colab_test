"""Run as a script: spawned Colab workers have independent CPU clocks."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import socket
from tempfile import NamedTemporaryFile
import threading
import time
from uuid import uuid4

from inputs import NAMES, PILOT
from methods import METHODS
from report import export
from study import digest, run_one, validate

ROOT = Path(__file__).resolve().parent


def atomic(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix="partial-",
                            suffix=".tmp", delete=False) as fh:
        fh.write(data)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass  # Some Google Drive FUSE mounts do not implement fsync.
        tmp = Path(fh.name)
    tmp.replace(path)


def plan(names, seeds):
    return [(name, seed, method) for name in names for method in METHODS
            for seed in ([0] if method == "Calvo-adapted" else seeds)]


def manifest(names, seeds, seconds, capacity_factor, recharge_time, max_iterations=0):
    files = list(ROOT.rglob("*.py")) + [ROOT / "inputs.json"]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if not p.name.startswith("test_") and "__pycache__" not in p.parts}
    info = dict(protocol="battery-main-v2-ga", names=names, seeds=seeds, methods=METHODS,
                cpu_seconds=seconds, capacity_factor=capacity_factor, recharge_time=recharge_time,
                max_iterations=max_iterations, polish_fraction=.1, files=hashes,
                jobs=plan(names, seeds))
    return dict(info, signature=digest(info))


def key(job):
    name, seed, method = job
    return f"{name}__{method}__s{seed}"


def restore(folder, config):
    done = {}
    for raw_job in config["jobs"]:
        job = tuple(raw_job)
        path = folder / (key(job) + ".json")
        if not path.exists():
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            checksum = obj.pop("checksum")
            if checksum != digest(obj):
                raise ValueError("Checksum mismatch")
            validate(obj, job, config)
        except Exception as exc:
            raise RuntimeError(f"Invalid saved result {path.name}; original retained: {exc}") from exc
        done[job] = obj
    for name in config["names"]:
        hashes = {v["initial_hash"] for j, v in done.items() if j[0] == name}
        if len(hashes) > 1:
            raise ValueError("Saved methods have different initial schedules")
    return done


class Lease:
    """One writer; an interrupted runtime's lease expires after five minutes."""
    def __init__(self, out):
        self.path = out / "run.lock"
        self.token = uuid4().hex
        self.stop = threading.Event()

    def __enter__(self):
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age < 300:
                raise RuntimeError("Another run is active, or was interrupted <5 minutes ago. "
                                   "Use one runtime; after an interruption, retry after five minutes.")
            self.path.unlink()
        with self.path.open("x", encoding="utf-8") as fh:
            json.dump(dict(token=self.token, host=socket.gethostname(), pid=os.getpid()), fh)
        self.thread = threading.Thread(target=self.beat, daemon=True)
        self.thread.start()
        return self

    def beat(self):
        while not self.stop.wait(15):
            try:
                if json.loads(self.path.read_text())["token"] != self.token:
                    return
                os.utime(self.path, None)
            except OSError:
                return

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=1)
        try:
            if json.loads(self.path.read_text())["token"] == self.token:
                self.path.unlink()
        except (OSError, ValueError):
            pass


def batch(jobs, pool, out, config, done, workers):
    pending = [job for job in jobs if job not in done]
    futures = {pool.submit(run_one, job, config, workers): job for job in pending}
    try:
        for fut in as_completed(futures):
            job = futures[fut]
            row = validate(fut.result(), job, config)
            existing = {r["initial_hash"] for j, r in done.items() if j[0] == job[0]}
            if existing and existing != {row["initial_hash"]}:
                raise ValueError("Methods did not start from the same schedule")
            path = out / "jobs" / (key(job) + ".json")
            if path.exists():
                raise RuntimeError("A concurrent run created this result; refusing to overwrite")
            atomic(path, dict(row, checksum=digest(row)))
            done[job] = row
            print(f"[{len(done)}/{len(config['jobs'])}] {key(job)} "
                  f"makespan={row['final']['makespan']:.3f}, "
                  f"CPU={row['solver_cpu_s']:.1f}s, iterations={row['iterations']}", flush=True)
            export(done.values(), out, config["seeds"])
    except BaseException:
        for future in futures:
            future.cancel()
        raise


def run(args):
    names = args.instances or list(NAMES)
    if len(set(names)) != len(names) or not set(names) <= set(NAMES):
        raise ValueError("Unknown or duplicate instance")
    seeds = list(range(args.seeds))
    if args.seeds < 1 or not 1 <= args.workers <= 8 or args.seconds < 1:
        raise ValueError("Use seeds>=1, workers in 1..8, seconds>=1")
    if args.capacity_factor < 1 or args.recharge_time < 0 or args.max_iterations < 0:
        raise ValueError("Invalid model/search parameter")
    out = args.out.expanduser().resolve()
    seconds, maximum = args.seconds, args.max_iterations
    if args.mode == "smoke":
        out = out / "smoke"
        names, seeds, seconds, maximum = ["lc102"], [0], 3., 4
    config = manifest(names, seeds, seconds, args.capacity_factor, args.recharge_time, maximum)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    if args.mode == "summary":
        marker = out / "manifest.json"
        if not marker.exists():
            raise RuntimeError("No saved manifest in the selected output folder")
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved["files"] != config["files"]:
            raise RuntimeError("Saved results use different source/data; use their original code")
        config = saved
        done = restore(out / "jobs", config)
        export(done.values(), out, config["seeds"])
        print(f"Validated {len(done)}/{len(config['jobs'])} saved runs.", flush=True)
        return
    with Lease(out):
        marker = out / "manifest.json"
        if marker.exists():
            old = json.loads(marker.read_text(encoding="utf-8"))
            if digest(old) != digest(config):
                raise RuntimeError("Code, data or configuration changed. Use a new output folder.")
        else:
            if any((out / "jobs").glob("*.json")):
                raise RuntimeError("Results without manifest; use a new output folder")
            atomic(marker, config)
        done = restore(out / "jobs", config)
        export(done.values(), out, seeds)
        jobs = [tuple(job) for job in config["jobs"]]
        first = [j for j in jobs if j[0] in PILOT and j[1] == 0]
        rest = [j for j in jobs if j not in first]
        if not first:
            first, rest = jobs, []
        print(f"Output: {out}\nMode={args.mode}, workers={args.workers}, "
              f"CPU budget={seconds:g}s/run (includes construction and charge refinement).\n"
              f"Planned {len(jobs)} runs; validated {len(done)}. "
              f"Calvo-adapted runs once/instance; TSR, ALNS and GA use {len(seeds)} seeds.", flush=True)
        if len(done) == len(jobs):
            return
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            print(f"First stage: {len(first)} runs, including saved results.", flush=True)
            batch(first, pool, out, config, done, args.workers)
            if args.mode == "full" or args.mode == "smoke":
                print(f"Continuing with {len(rest)} remaining planned runs.", flush=True)
                batch(rest, pool, out, config, done, args.workers)
        models = {r["environment"]["cpu"] for r in done.values()}
        if len(models) > 1:
            print("NOTE: multiple CPU models occur in these results; see runs.csv/cpu.", flush=True)
        print(f"Saved and independently verified: {len(done)}/{len(jobs)} runs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "pilot", "smoke", "summary"), default="full")
    parser.add_argument("--seconds", type=float, default=120.)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--capacity-factor", type=float, default=1.15)
    parser.add_argument("--recharge-time", type=float, default=15.)
    parser.add_argument("--max-iterations", type=int, default=0,
                        help="0 = no iteration cap (recommended); for verification only")
    parser.add_argument("--instances", nargs="+")
    run(parser.parse_args())
