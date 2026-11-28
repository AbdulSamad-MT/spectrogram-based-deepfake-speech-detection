#!/usr/bin/env bash
# One-step setup and full experiment run on macOS/Linux: bash run.sh
# Extra arguments go to experiments.py, e.g. bash run.sh --max-train-per-class 2000
set -euo pipefail
cd "$(dirname "$0")"
# macOS allows only 256 open files per process by default; DataLoader workers need more.
ulimit -n 4096 2>/dev/null || ulimit -n "$(ulimit -Hn)" || true

PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

DATA=data/ASVspoof2019
mkdir -p "$DATA"
if [ ! -d "$DATA/LA/ASVspoof2019_LA_cm_protocols" ] && [ ! -f "$DATA/LA.zip" ]; then
  echo "Downloading ASVspoof 2019 LA (7.12 GB)..."
  curl -L --fail -C - -o "$DATA/LA.zip.part" \
    "https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download"
  # The site answers some requests with an HTML login page instead of the file.
  if head -c 2 "$DATA/LA.zip.part" | grep -q "PK"; then
    mv "$DATA/LA.zip.part" "$DATA/LA.zip"
  else
    mv "$DATA/LA.zip.part" "$DATA/LA.zip.not-a-zip.html"
    echo "The server did not send the zip file (probably a login page)."
    echo "Download LA.zip in your browser from https://datashare.ed.ac.uk/handle/10283/3336"
    echo "and put it in $DATA/, then run this script again."
    exit 1
  fi
fi

# Python rather than macOS unzip, which stops partway through archives this large.
# Files already extracted are skipped, so an interrupted extraction resumes.
python - "$DATA" <<'PY'
import os, sys, zipfile
data = sys.argv[1]
zpath = os.path.join(data, "LA.zip")
if os.path.exists(zpath):
    try:
        z = zipfile.ZipFile(zpath)
    except zipfile.BadZipFile:
        sys.exit("LA.zip is incomplete or not a zip file. Download it again from "
                 "https://datashare.ed.ac.uk/handle/10283/3336")
    def done(info):
        path = os.path.join(data, info.filename)
        return os.path.exists(path) and os.path.getsize(path) == info.file_size
    todo = [i for i in z.infolist() if not i.is_dir() and not done(i)]
    if todo:
        print(f"Extracting {len(todo)} files from LA.zip...")
        for info in todo:
            z.extract(info, data)
PY

python -m pytest -q
python experiments.py run --skip-existing --cache-dir cache --num-workers 4 "$@" 2>&1 | tee -a results/experiments_console.log
python analyze.py --per-class 500 --cache-dir cache
echo "Finished. Results are in results/ and results/analysis/."
