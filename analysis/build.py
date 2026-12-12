"""Build research artifacts from results/ (run from the repository root).

  python -m analysis.build numbers   # results/paper_numbers.json, docs/NUMBERS_CHECK.md
  python -m analysis.build figures   # figures/sNN_*.pdf|png
  python -m analysis.build docs      # docs/ARTIFACTS.md
  python -m analysis.build all
Strict by default: exits non-zero if any docs/EXPERIMENTS.md value fails to reproduce.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_numbers(allow_ci_drift: bool) -> int:
    from analysis import cluster, numbers

    N = numbers.compute()
    optional = cluster.add_optional(N)
    problems = N.problems(allow_ci_drift=allow_ci_drift) + [f"not in docs/EXPERIMENTS.md: {m}" for m in numbers.exp_strings_present(N)]
    payload = {"meta": {"generator": "python -m analysis.build numbers", "optional_inputs": optional},
               "numbers": numbers.to_json(N)}
    write(ROOT / "results" / "paper_numbers.json", json.dumps(payload, indent=1, sort_keys=True) + "\n")
    write(ROOT / "docs" / "NUMBERS_CHECK.md", numbers.numbers_check_md(N))
    checked = sum(e.exp is not None for e in N.entries.values())
    print(f"numbers: {len(N.entries)} values, {checked} checked against docs/EXPERIMENTS.md, {len(problems)} problems; "
          f"optional inputs {optional}")
    for p in problems:
        print("  PROBLEM:", p)
    return 1 if problems else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("target", choices=("numbers", "figures", "docs", "manifest", "all"))
    parser.add_argument("--allow-ci-drift", action="store_true")
    args = parser.parse_args(argv)
    rc = 0
    if args.target in ("numbers", "all"):
        rc |= build_numbers(args.allow_ci_drift)
    if args.target in ("figures", "all"):
        from analysis import figures

        rc |= figures.build_all()
    if args.target in ("docs", "all"):
        from analysis import artifacts

        rc |= artifacts.build()
    if args.target == "manifest":
        from analysis import artifacts

        rc |= artifacts.manifest()
    return rc


if __name__ == "__main__":
    sys.exit(main())
