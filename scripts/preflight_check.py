"""Preflight checks before any cluster job step runs (standard library only).

Hard checks (any failure: exit 2, the job runs nothing):
  - tracked files are unmodified (git status --untracked-files=no is empty);
  - the frozen held-out protocol is intact (scripts/check_frozen.py);
  - the upstream rope-vit clone is at the pinned commit and clean;
  - the pinned checkpoint revision is in the local Hugging Face cache, with the expected SHA-256;
  - CUDA is available (when --device cuda).
Soft checks (warnings only): package versions, dataset presence, the pre-registration
entry in docs/PROTOCOL.md, and whether restore/sweep outputs already exist.

  python scripts/preflight_check.py --device cuda --out results/jobs/<job>/preflight.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".cache/upstream/rope-vit"
UPSTREAM_COMMIT = "48d8df50250056a837672609bf764d80fb545869"
MODEL_DIR = ROOT / ".cache/huggingface/hub/models--naver-ai--rope_axial_deit_small_patch16_LS"
REVISION = "3e3038cc0b02816267e151414dc4eafb5937ed0b"
CHECKPOINT_SHA256 = "baf490724098cbb1831cf9df7bb43dc0e49af03bd30226fb77a8b5e253987016"
DATA = ROOT / "data/imagenetv2/imagenetv2-matched-frequency-format-val"
RESTORE_TARGET = ROOT / "results/merged_inference_imagenetv2_offset2800_n200_layers6-9_seed42.csv"
SWEEP_TARGET = ROOT / (
    "results/merged_bias_control_imagenetv2_offset4200_n1000_layers0-1-2-3-4-5-6-7-8-9-10-11"
    "_shapessquare-disconnected_seed42.csv"
)
EXPECTED_VERSIONS = {"torch": "2.14.1", "timm": "1.0.22"}


def run(cmd, cwd=ROOT):
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return out.returncode, out.stdout.strip(), out.stderr.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-dirty", action="store_true", help="local dry runs only")
    args = parser.parse_args()
    checks = []

    def check(name, ok, detail="", hard=True):
        checks.append({"name": name, "ok": bool(ok), "severity": "hard" if hard else "soft", "detail": detail})

    code, out, err = run(["git", "status", "--porcelain", "--untracked-files=no"])
    check("tracked files unmodified", code == 0 and (not out or args.allow_dirty),
          out or err or ("dirty tree allowed for a dry run" if args.allow_dirty else "clean"))

    code, out, err = run([sys.executable, "-B", "scripts/check_frozen.py"])
    check("frozen protocol intact", code == 0, (out.splitlines() or [err])[-1])

    code, out, _ = run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"])
    _, dirty, _ = run(["git", "-C", str(UPSTREAM), "status", "--porcelain"])
    check("upstream rope-vit at pinned commit and clean", code == 0 and out == UPSTREAM_COMMIT and not dirty,
          f"HEAD={out or 'missing'}{' (dirty)' if dirty else ''}; expected {UPSTREAM_COMMIT[:12]}")

    ckpt = MODEL_DIR / "snapshots" / REVISION / "pytorch_model.bin"
    if ckpt.is_file():
        digest = sha256(ckpt)
        check("checkpoint revision present with expected SHA-256", digest == CHECKPOINT_SHA256,
              f"{ckpt.relative_to(ROOT).as_posix()} sha256={digest[:16]}...")
    else:
        check("checkpoint revision present with expected SHA-256", False, "not in .cache/huggingface/hub")

    probe = ("import json, torch\ntry:\n import timm; t = timm.__version__\nexcept Exception: t = None\n"
             "print(json.dumps({'torch': torch.__version__.split('+')[0], 'timm': t, "
             "'cuda': torch.cuda.is_available(), "
             "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))")
    code, out, err = run([sys.executable, "-c", probe])
    info = json.loads(out.splitlines()[-1]) if code == 0 and out else {}
    if args.device == "cuda":
        check("CUDA available", info.get("cuda") is True, info.get("gpu") or err[-200:])
    for package, expected in EXPECTED_VERSIONS.items():
        check(f"{package} version {expected}", info.get(package) == expected, str(info.get(package)), hard=False)

    classes = sum(1 for p in DATA.iterdir() if p.is_dir()) if DATA.is_dir() else 0
    check("ImageNetV2 present (needed for restore and sweep)", classes == 1000, f"{classes} class folders", hard=False)
    prereg = (ROOT / "docs/PROTOCOL.md").read_text(encoding="utf-8")
    check("pre-registration PREREG-2026-11-30 recorded", "PREREG-2026-11-30" in prereg, "docs/PROTOCOL.md", hard=False)
    check("restore output not yet present", not RESTORE_TARGET.exists(), RESTORE_TARGET.name, hard=False)
    check("sweep output not yet present", not SWEEP_TARGET.exists(), SWEEP_TARGET.name, hard=False)

    hard_ok = all(c["ok"] for c in checks if c["severity"] == "hard")
    for c in checks:
        mark = "PASS" if c["ok"] else ("FAIL" if c["severity"] == "hard" else "WARN")
        print(f"  {mark}  {c['name']}: {c['detail']}")
    print(f"Preflight: {'PASS' if hard_ok else 'FAIL'}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"ok": hard_ok, "device": args.device, "checks": checks}, indent=2) + "\n",
                            encoding="utf-8", newline="\n")
    return 0 if hard_ok else 2


if __name__ == "__main__":
    sys.exit(main())
