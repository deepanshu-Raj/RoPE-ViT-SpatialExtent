"""Run one job step and append exactly one immutable record to an append-only run log.

Every attempted step is recorded, including failures, kills and skips, following the
course convention of one record per attempted run (results/runs.jsonl). Standard
library only.

  python scripts/log_run.py --runs results/runs.jsonl --step bench --log LOG \
      [--expect PATH ...] -- CMD [ARG ...]
  python scripts/log_run.py --runs results/runs.jsonl --step sweep --skip "reason"

The command's combined stdout/stderr is shown live and copied to --log. Expected output
paths (files or directories) are hashed into the record; if the command succeeds but an
expected output is missing, the status is "missing_outputs". The exit status mirrors the
command (0 for skips).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1


def utc(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name


def sanitize(arg: str) -> str:
    """Remove the repository path, home directory and username from a recorded argument."""
    replacements = [(str(ROOT), "."), (ROOT.as_posix(), "."), (str(Path.home()), "~"), (Path.home().as_posix(), "~")]
    for before, after in replacements:
        arg = arg.replace(before, after)
    for var in ("USER", "USERNAME", "LOGNAME"):
        name = os.environ.get(var)
        if name and len(name) > 2:
            arg = arg.replace(name, "<user>")
    return arg


def git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_outputs(paths: list[Path]) -> tuple[list[dict], bool]:
    described, missing = [], False
    for path in paths:
        if path.is_file():
            described.append({"path": rel(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
        elif path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file())
            described.append({"path": rel(path), "files": [
                {"path": rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]})
        else:
            described.append({"path": rel(path), "missing": True})
            missing = True
    return described, missing


def gpu_name() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None


def append_record(runs: Path, record: dict) -> None:
    runs.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with runs.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--step", required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--expect", type=Path, nargs="*", default=[])
    parser.add_argument("--skip", metavar="REASON")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command

    started = time.time()
    job = os.environ.get("SLURM_JOB_ID") or "local"
    record = {
        "schema": SCHEMA,
        "run_id": f"{job}-{args.step}-{utc(started).replace(':', '').replace('-', '')}",
        "step": args.step,
        "command": [sanitize(part) for part in command],
        "started_utc": utc(started),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty_tracked": bool(git("status", "--porcelain", "--untracked-files=no")),
        "slurm": {k.lower().replace("slurm_", ""): os.environ.get(k)
                  for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST")},
        "gpu": gpu_name(),
    }

    if args.skip is not None:
        record.update(status="skipped", reason=args.skip, exit_code=None,
                      finished_utc=utc(), duration_s=0.0, outputs=[])
        append_record(args.runs, record)
        print(f"[log_run] {args.step}: skipped ({args.skip})", flush=True)
        return 0
    if not command or not args.log:
        parser.error("a command after -- and --log are required unless --skip is given")

    args.log.parent.mkdir(parents=True, exist_ok=True)
    killed = {"flag": False}
    proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)

    def on_term(signum, frame):  # Slurm sends SIGTERM before the time limit kill
        killed["flag"] = True
        proc.terminate()

    for sig in (signal.SIGTERM, getattr(signal, "SIGINT", None)):
        if sig is not None:
            signal.signal(sig, on_term)

    with args.log.open("w", encoding="utf-8", newline="\n") as log:
        log.write(f"# step={args.step} started={record['started_utc']} command={' '.join(record['command'])}\n")
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
    code = proc.wait()

    outputs, missing = describe_outputs([p if p.is_absolute() else ROOT / p for p in args.expect])
    if killed["flag"]:
        status = "killed"
    elif code != 0:
        status = "failed"
    elif missing:
        status = "missing_outputs"
    else:
        status = "ok"
    finished = time.time()
    record.update(status=status, reason=None, exit_code=code, finished_utc=utc(finished),
                  duration_s=round(finished - started, 3), log=rel(args.log), outputs=outputs)
    append_record(args.runs, record)
    print(f"[log_run] {args.step}: {status} (exit {code}, {finished - started:.1f} s)", flush=True)
    return code if code != 0 else (4 if missing else 0)


if __name__ == "__main__":
    sys.exit(main())
