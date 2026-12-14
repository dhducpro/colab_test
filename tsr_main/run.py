"""Main experiment. Run as a file so workers also start cleanly in Colab."""
import os
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import errno
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
import time

import numpy
from experiment import BUDGETS, ITERATIONS, Q_FACTOR, THETA, digest, run_one, validate
from inputs import NAMES, PILOT
from report import export
from search import METHODS

ROOT = Path(__file__).resolve().parent


def plan():
    pilot = [(case, 0, method) for case in PILOT for method in METHODS]
    # Finish all five pairs on each case early enough for rolling summaries.
    rest = [(case, seed, method) for case in NAMES for seed in range(5)
            for method in METHODS if seed or case not in PILOT]
    if len(pilot) != 12 or len(rest) != 288 or len(set(pilot + rest)) != 300:
        raise ValueError("Expected 300 distinct runs, including 12 pilot runs")
    return pilot, rest


def atomic(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix="partial-", suffix=".tmp", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.fsync(tmp.fileno())
        except OSError as err:
            if err.errno not in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
                raise
    Path(tmp.name).replace(path)


def manifest(jobs, iterations):
    sources = (list(ROOT.glob("*.py")) + list((ROOT / "pdpcr").glob("*.py")) +
               list((ROOT / "vendor").rglob("*.py")) + [ROOT / "inputs.json"])
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in sources if not p.name.startswith("test_")}
    info = dict(jobs=jobs, iterations=iterations, budgets=BUDGETS,
                q_factor=Q_FACTOR, theta=THETA, files=hashes)
    return dict(info, signature=digest(info))


def key(job):
    return f"{job[0]}__s{job[1]}__{job[2]}"


def restore(folder, jobs, cfg):
    completed = {}
    present = {p.name for p in folder.glob("*.json")}
    for job in jobs:
        path = folder / (key(job) + ".json")
        if path.name not in present:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            checksum = data.pop("checksum")
            if checksum != digest(data):
                raise ValueError("Checksum mismatch")
            validate(data, job, cfg["signature"], cfg["iterations"])
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            # Never silently replace the only copy of a damaged result.
            invalid = path.with_suffix(f".invalid-{time.time_ns()}")
            path.rename(invalid)
            print("Invalid job, saved for inspection:", invalid, exc, flush=True)
            continue
        other = (job[0], job[1], METHODS[1 - METHODS.index(job[2])])
        if other in completed and completed[other]["initial_hash"] != data["initial_hash"]:
            raise ValueError(f"Unmatched saved initialization: {job}")
        completed[job] = data
    return completed


def cpu_model():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[-1].strip()
    return platform.processor() or platform.machine()


def batch(jobs, pool, out, cfg, completed, workers):
    pending = [job for job in jobs if job not in completed]
    if not pending:
        return
    total = len(cfg["jobs"])
    futures = {pool.submit(run_one, job, cfg["signature"], cfg["iterations"]): job
               for job in pending}
    try:
        for fut in as_completed(futures):
            job = futures[fut]
            data = validate(fut.result(), job, cfg["signature"], cfg["iterations"])
            other = (job[0], job[1], METHODS[1 - METHODS.index(job[2])])
            if other in completed and completed[other]["initial_hash"] != data["initial_hash"]:
                raise ValueError(f"Unmatched initialization: {job}")
            data["environment"] = dict(python=platform.python_version(),
                                        numpy=numpy.__version__, platform=sys.platform,
                                        cpu=cpu_model(), workers=workers)
            atomic(out / "jobs" / (key(job) + ".json"), dict(data, checksum=digest(data)))
            completed[job] = data
            print(f"[{len(completed)}/{total}] {key(job)}  "
                  f"makespan={data['final']['makespan']:.3f}  "
                  f"CPU={data['total_cpu_s']:.1f}s  wall={data['wall_s']:.1f}s",
                  flush=True)
            if len(completed) % 10 == 0:
                export(completed.values(), out)
    except BaseException:
        for fut in futures:
            fut.cancel()
        raise
    finally:
        export(completed.values(), out)


def run(out, mode, workers):
    if not 1 <= workers <= 8:
        raise ValueError("Set workers between 1 and 8")
    pilot, rest = plan()
    steps = ITERATIONS
    if mode == "smoke":
        # A short test can never be mistaken for a 5,000-iteration run.
        out = out / "smoke"
        pilot, rest, steps = pilot[:2], [], 3
    jobs = pilot + rest
    cfg = manifest(jobs, steps)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    marker = out / "manifest.json"
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf8"))
        if digest(old) != digest(cfg):
            raise RuntimeError("Different code, inputs or run plan. Use a new output directory.")
    else:
        if any((out / "jobs").glob("*.json")):
            raise RuntimeError("Existing runs without a manifest. Use a new output directory.")
        atomic(marker, cfg)
    print(f"Output: {out}  |  mode={mode}, workers={workers}, iterations={steps}", flush=True)
    done = restore(out / "jobs", jobs, cfg)
    export(done.values(), out)
    print(f"Validated {len(done)}/{len(jobs)} saved runs.", flush=True)
    if mode == "summary" or len(done) == len(jobs):
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        print(f"First stage: {len(pilot)} runs, including saved results.", flush=True)
        batch(pilot, pool, out, cfg, done, workers)
        if mode != "smoke":
            pilot_cpu = sum(done[j]["job_cpu_s"] for j in pilot)
            hours = pilot_cpu * 25 / (workers * 3600)
            print(f"12/12 pilot runs counted. Ideal CPU-based forecast for all 300: "
                  f"{hours:.2f} h at {workers} workers, excluding interruptions and I/O.", flush=True)
        if mode == "full":
            print("Continuing with the remaining runs...", flush=True)
            batch(rest, pool, out, cfg, done, workers)
    print(f"Validated and saved: {len(done)}/{len(jobs)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "pilot", "summary", "smoke"), default="full")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    opts = parser.parse_args()
    run(opts.out.expanduser().resolve(), opts.mode, opts.workers)

