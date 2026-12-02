#!/bin/sh
set -eu
directory=assets/sessions/teacher-five-hour-20261202/27-distributed-field-fit
attempt=0
while [ "$attempt" -lt 75 ]; do
    available=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [ "$available" -ge 8500 ]; then
        sleep 8
        confirmed=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
        if [ "$confirmed" -ge 8500 ]; then
            if [ "$confirmed" -ge 14500 ]; then
                batch=4
            else
                batch=2
            fi
            break
        fi
    fi
    if [ "$((attempt % 6))" -eq 0 ]; then
        echo "Waiting for the shared CUDA device with ${available} MiB free"
    fi
    attempt=$((attempt + 1))
    sleep 10
done
if [ "$attempt" -ge 75 ]; then
    echo "Shared CUDA memory did not meet this run's threshold in the bounded wait"
    exit 75
fi
PYTHONPATH=../.. python - "$batch" <<'PY'
from datetime import datetime,timedelta,timezone
from pathlib import Path
import sys
from framework.methodology.state import read_json,write_json
directory=Path("assets/sessions/teacher-five-hour-20261202/27-distributed-field-fit")
source=read_json(directory/"fit-config.json")
batch=int(sys.argv[1])
now=datetime.now(timezone.utc)
source.update(batch_size=batch,max_steps=1360//batch,stop_at=(now+timedelta(seconds=1560)).isoformat())
source["checkpoint_steps"]=[count//batch for count in (96,256,512,768,1024,1280)]
write_json(directory/"actual-fit-config.json",source)
print(f"Starting the expanded fit at batch size {batch}", flush=True)
PY
exec timeout 1620s ./tools/ezbase tool teacher_wide_numeric.py "$directory/actual-fit-config.json"
