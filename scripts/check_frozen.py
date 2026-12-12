"""Verify the frozen held-out protocol without running any experiment.

Checks (standard library only; safe on any machine, no data or GPU needed):
  (a) the 8 SHA-256 hashes in results/final_holdout_protocol.json, computed the way
      scripts/freeze_final_holdout.py computed them: sha256(read_text().encode("utf-8"))
      on Linux. We read with explicit UTF-8 (two scripts contain a non-ASCII alpha) and
      universal newlines, so the check also works on Windows/CRLF checkouts.
  (b) each frozen runner is exactly its source plus the documented edits, re-derived with
      CONFIGS and patch_once from scripts/freeze_final_holdout.py (loaded without
      running its main()).

Historical dependency provenance is documented separately.

Exit status is 0 only if (a) and (b) pass.

Usage:  python scripts/check_frozen.py [--json OUT.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PROTOCOL = ROOT / "results" / "final_holdout_protocol.json"


def protocol_sha256(path: Path) -> str:
    """Hash text exactly as freeze_final_holdout.sha256(path.read_text()) did on Linux."""
    text = path.read_text(encoding="utf-8")  # universal newlines: CRLF -> LF
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_hashes(protocol: dict) -> list[dict]:
    rows = []
    for runner in protocol["runners"]:
        for role, path_key, hash_key in (
            ("source", "source", "source_sha256"),
            ("frozen", "frozen_script", "frozen_sha256"),
        ):
            rel = runner[path_key]
            path = ROOT / rel
            expected = runner[hash_key]
            actual = protocol_sha256(path) if path.is_file() else None
            rows.append(
                {
                    "role": role,
                    "path": rel,
                    "expected": expected,
                    "actual": actual,
                    "ok": actual == expected,
                }
            )
    return rows


def check_rederivation() -> list[dict]:
    freeze = runpy.run_path(str(SCRIPTS / "freeze_final_holdout.py"), run_name="check_frozen")
    configs, patch_once = freeze["CONFIGS"], freeze["patch_once"]
    rows = []
    for entry in configs:
        src, dst = SCRIPTS / entry["src"], SCRIPTS / entry["dst"]
        try:
            edited = src.read_text(encoding="utf-8")
            for before, after in entry["edits"]:
                edited = patch_once(edited, before, after, entry["src"])
            ok = edited == dst.read_text(encoding="utf-8")
            error = None if ok else "frozen file differs from source + documented edits"
        except Exception as exc:  # report, never crash
            ok, error = False, f"{type(exc).__name__}: {exc}"
        rows.append(
            {
                "source": f"scripts/{entry['src']}",
                "frozen": f"scripts/{entry['dst']}",
                "edits": len(entry["edits"]),
                "ok": ok,
                "error": error,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", type=Path, help="also write the results as JSON")
    args = parser.parse_args()

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    hashes = check_hashes(protocol)
    rederived = check_rederivation()

    print("(a) Protocol hashes")
    for row in hashes:
        status = "PASS" if row["ok"] else "FAIL"
        print(f"  {status}  {row['role']:6s} {row['path']}")
    print("(b) Frozen runner = source + documented edits")
    for row in rederived:
        status = "PASS" if row["ok"] else "FAIL"
        print(f"  {status}  {row['frozen']} <- {row['source']} ({row['edits']} edits)")
        if row["error"]:
            print(f"        {row['error']}")
    ok = all(r["ok"] for r in hashes) and all(r["ok"] for r in rederived)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ok": ok,
            "hashes": hashes,
            "rederivation": rederived,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    passed_hashes = sum(r["ok"] for r in hashes)
    passed_derivations = sum(r["ok"] for r in rederived)
    print(
        f"Frozen protocol check: {'PASS' if ok else 'FAIL'} "
        f"({passed_hashes}/{len(hashes)} hashes, {passed_derivations}/{len(rederived)} re-derivations)"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
