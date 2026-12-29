#!/bin/bash
# Stop a running SPECTRE minimization at its current iterate and write the equilibrium (_opt.h5).
# SPECTRE only writes output when minimization ends; this resumes from the last checkpoint for one
# iteration.  Usage (SPECTRE_DRIVER set as for run_spectre.py):  bash examples/ncsx_finite_beta/finalize.sh 0.90 [1.10 ...]
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for p in "$@"; do
  run="$HERE/runs/p$p"
  toml="ncsx_p$p.toml"
  pid=$(pgrep -f "[c]alc_spectre_eq.py $toml" || true)
  if [ -n "$pid" ]; then kill $pid; sleep 5; fi
  n=$(ls "$run/xs_fixb" | wc -l)
  python - "$run/$toml" "$n" <<'EOF'
import sys, tomlkit
from pathlib import Path
p = Path(sys.argv[1]); d = tomlkit.parse(p.read_text())
d["minimization"]["resume"] = True
d["minimization"]["max_niter"] = int(sys.argv[2]) + 1
p.write_text(tomlkit.dumps(d))
EOF
  [ -f "$run/run.log" ] && mv "$run/run.log" "$run/run_minimize.log"
  (cd "$run" && PYTHONUNBUFFERED=1 python "$SPECTRE_DRIVER" "$toml" > run.log 2>&1)
  echo "p=$p: $(grep '^iter' "$run/run.log" | tail -1)"
done
