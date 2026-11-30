"""The frozen held-out protocol must stay intact: 8/8 hashes and 4/4 re-derivations."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_protocol_intact(tmp_path):
    out = tmp_path / "frozen.json"
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "check_frozen.py"), "--json", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert len(payload["hashes"]) == 8 and all(r["ok"] for r in payload["hashes"])
    assert len(payload["rederivation"]) == 4 and all(r["ok"] for r in payload["rederivation"])


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        test_frozen_protocol_intact(Path(tmp))
    print("Frozen protocol test: PASS")
