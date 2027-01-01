"""Run one stage in WSL. Release conditions are documented in docs/reproduction.md."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import subprocess

import psutil
import torch

from .pilot import train
from .qwen import Qwen
from .runner import calibrate


def now():
    """Wall time is for the event log only. The scorer uses monotonic time."""
    return datetime.now(timezone.utc)


def logger(path):
    """Flush every event to terminal and disk, keeping exact prompts and completions."""
    path.parent.mkdir(parents=True,exist_ok=True)
    def log(event, **fields):
        if event in ("qwen_loading","qwen_ready"):
            fields["message"] = f"{event} {fields['model']}"
            event = "loading"
        row = dict(time=now().isoformat(),experiment=1,event=event,**fields)
        line = json.dumps(row,ensure_ascii=False,allow_nan=False)
        with path.open("a",encoding="utf-8") as file:
            print(line,file=file)
        print(line,flush=True)
    return log


def resources(log):
    """Record whole host telemetry at stage boundaries. Counters include other activity."""
    query = "name,driver_version,temperature.gpu,clocks.sm,memory.used,memory.total,utilization.gpu,power.draw"
    try:
        measurement = subprocess.run(["nvidia-smi","--query-gpu="+query,"--format=csv"],
                                     text=True,capture_output=True,timeout=20,check=True)
        gpu, error = measurement.stdout.strip(), None
    except (OSError,subprocess.SubprocessError) as exc:
        # Preserve missing observations. CUDA availability is separately required by both learners.
        gpu, error = None, str(exc)
    log("system",gpu=gpu,gpu_error=error,cpu_percent=psutil.cpu_percent(.25),
        used_ram_mib=psutil.virtual_memory().used / 2**20)


def main():
    """Require a stable calibration before starting a resumable four-session pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["calibrate","pilot"])
    parser.add_argument("--groups",type=int,default=1,choices=range(1,33))
    parser.add_argument("--size",choices=["2B","0.8B"],default="2B")
    args = parser.parse_args()
    log = logger(Path("logs") / f"{now():%Y%m%dT%H%M%S%f}-{args.phase}.jsonl")
    results = Path("results")
    results.mkdir(exist_ok=True)
    calibration = results / "calibration.json"
    epoch = Path(".local/start")
    epoch.parent.mkdir(exist_ok=True)
    if not epoch.exists():
        epoch.write_text(str(time.time()))
    started = float(epoch.read_text())
    resources(log)
    if args.phase == "calibrate":
        if calibration.exists():
            raise FileExistsError("Preserve existing calibration. Inspect it before changing the cap.")
        attempts = []
        def record(event,**fields):
            if event == "calibration":
                attempts.append(fields)
            log(event,**fields)
        budget = calibrate(record)
        record = dict(budget=budget,attempts=attempts,created=now().isoformat(),interval=25)
        calibration.write_text(json.dumps(record,indent=2)+"\n")
        log("cap",**record)
    else:
        budget = json.loads(calibration.read_text())["budget"]
        if time.time() >= started + 12*3600:
            raise TimeoutError("Review initial pilot before extending the 12 hour window")
        torch.manual_seed(42)
        policy = Qwen(args.size,log)
        train(policy,args.size,budget,args.groups,log,started+12*3600)
    resources(log)


if __name__ == "__main__":
    main()
