#!/bin/bash
# Collect evidence about WHEN the Nov 18-19 development and frozen held-out runs happened.
# Read-only except for writing into OUT. Safe on a login node (needs no GPU).
#
#   bash slurm/collect_provenance.sh [OUT]        default OUT: results/provenance/manual_<utc>
#
# Run it in the same working copy that produced the Nov 18 results: file mtimes, old
# slurm-*.out logs and __pycache__ headers only exist there. Usernames, $HOME and the
# absolute repository path are redacted from every output.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
REPO="$PWD"
OUT="${1:-results/provenance/manual_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT/slurm_logs"
SINCE="${SINCE:-2026-11-14}"
UNTIL="${UNTIL:-2026-11-21}"
PY="${PYTHON:-python3}"
WHO="${USER:-${USERNAME:-nonexistent-user}}"
redact() { sed -e "s#${REPO}#<repo>#g" -e "s#${HOME:-/nonexistent-home}#~#g" -e "s#${WHO}#<user>#g"; }
LS=(ls -lgoa --time-style=full-iso)   # long listing without owner and group

{
  echo "collected_utc=$(date -u +%FT%TZ)"
  echo "window=$SINCE..$UNTIL"
  echo "note: mtimes reflect this working copy; a fresh clone or checkout resets them."
} > "$OUT/README.txt"

# 1. Slurm accounting for jobs whose working directory is this repository
if command -v sacct >/dev/null 2>&1; then
  sacct -u "${USER:-}" -S "$SINCE" -E "$UNTIL" -X --parsable2 \
    --format=JobID,JobName%60,Partition,QOS,State,ExitCode,Submit,Eligible,Start,End,Elapsed,NodeList,AllocTRES%80,WorkDir%400 \
    2>&1 | awk -F'|' -v repo="$REPO" 'NR == 1 || index($14, repo) > 0' | redact > "$OUT/sacct_jobs.psv"
  IDS=$(awk -F'|' 'NR > 1 {print $1}' "$OUT/sacct_jobs.psv" | paste -sd, -)
  if [ -n "$IDS" ]; then
    sacct -j "$IDS" --parsable2 --format=JobID,JobName%60,State,ExitCode,Start,End,Elapsed,MaxRSS 2>&1 \
      | redact > "$OUT/sacct_steps.psv"
  fi
else
  echo "sacct not available on this node" > "$OUT/sacct_jobs.psv"
fi

# 2. File times and hashes (name|bytes|birth|modify|change|modify-iso)
for f in results/final_* results/*.csv scripts/*.py src/ropevit/*.py docs/PROTOCOL.md docs/EXPERIMENTS.md; do
  [ -e "$f" ] && stat -c '%n|%s|%W|%Y|%Z|%y' "$f"
done > "$OUT/stat.psv" 2>/dev/null
sha256sum results/final_* scripts/*.py src/ropevit/*.py > "$OUT/sha256.txt" 2>/dev/null
"${LS[@]}" results/ results/raw results/tmp 2>/dev/null | redact > "$OUT/ls_results.txt"

# 3. __pycache__ headers: source mtime and size recorded when each module was last imported
"$PY" - "$OUT/pycache.psv" <<'EOF'
import datetime as dt, pathlib, struct, sys
def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
rows = ["pyc|source|embedded_source_mtime_utc|embedded_source_size|current_source_mtime_utc|current_source_size"]
for pyc in sorted(pathlib.Path("scripts/__pycache__").glob("*.pyc")) + sorted(pathlib.Path("src/ropevit/__pycache__").glob("*.pyc")):
    head = pyc.read_bytes()[:16]
    if len(head) < 16:
        continue
    flags = struct.unpack("<I", head[4:8])[0]
    src = pyc.parent.parent / (pyc.name.split(".")[0] + ".py")
    if flags == 0:
        mtime, size = struct.unpack("<II", head[8:16])
        embedded = (iso(mtime), size)
    else:
        embedded = ("hash-based pyc", "")
    cur = src.stat() if src.exists() else None
    rows.append("|".join(map(str, [pyc, src, *embedded, iso(cur.st_mtime) if cur else "", cur.st_size if cur else ""])))
pathlib.Path(sys.argv[1]).write_text("\n".join(rows) + "\n")
EOF

# 4. Old Slurm logs from the window (copied redacted), plus their timing lines
"${LS[@]}" slurm-*.out slurm-*.err 2>/dev/null | redact > "$OUT/slurm_logs/listing.txt"
for f in slurm-*.out slurm-*.err; do
  [ -f "$f" ] || continue
  day=$(date -u -r "$f" +%F)
  if [[ ! "$day" < "$SINCE" && ! "$day" > "$UNTIL" ]]; then redact < "$f" > "$OUT/slurm_logs/$f"; fi
done
grep -hE "ms/img|wall latency|Reference top-1|PASS" "$OUT"/slurm_logs/slurm-* 2>/dev/null | head -400 > "$OUT/slurm_logs/key_lines.txt"

# 5. Git evidence (no email addresses)
git reflog --date=iso-strict 2>/dev/null | redact > "$OUT/git_reflog.txt"
git log --format='%H|%an|%aI|%cI|%s' | redact > "$OUT/git_log.psv"

# 6. Human-readable summary
"$PY" - "$OUT" <<'EOF'
import datetime as dt, pathlib, sys
out = pathlib.Path(sys.argv[1])
def parse(s):
    try:
        return dt.datetime.fromisoformat(s.strip())
    except ValueError:
        return None
lines = [f"Historical protocol chronology: see docs/EXPERIMENTS.md and docs/frozen_provenance.json", ""]
stat = out / "stat.psv"
if stat.exists():
    lines.append("final_* files (modify time, this working copy):")
    for row in stat.read_text().splitlines():
        name, size, birth, mtime, ctime, iso = (row.split("|") + [""] * 6)[:6]
        if "final_" in name:
            lines.append(f"  {iso}  {name} ({size} bytes)")
jobs = out / "sacct_jobs.psv"
if jobs.exists() and "|" in jobs.read_text():
    rows = [r.split("|") for r in jobs.read_text().splitlines()]
    header, body = rows[0], rows[1:]
    lines += ["", f"Slurm jobs in this repository ({len(body)}):", "  " + " | ".join(header[:11])]
    lines += ["  " + " | ".join(r[:11]) for r in body]
else:
    lines += ["", "No Slurm accounting rows (sacct unavailable or no matching jobs)."]
(out / "provenance_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
EOF
echo "Provenance written to $OUT"
