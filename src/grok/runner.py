"""Child isolation and host scoring. https://github.com/containers/bubblewrap"""
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
from time import monotonic, monotonic_ns
from contextlib import contextmanager

from .evaluation import Clock, Gate
from .task.data import split

TASK = Path(__file__).parent / "task"
REFERENCE = (TASK / "method.py").read_text(encoding="utf-8")


class CandidateError(Exception):
    """The submitted program failed. Host faults instead stop the trial."""


def sandbox(source, gpu=True):
    """Mount only runtime files and edited source. Never execute directly on host."""
    if sys.platform != "linux" or sys.prefix == sys.base_prefix:
        raise RuntimeError("Run from a dedicated Linux virtualenv")
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap is required")
    cmd = ["prlimit", "--core=0", "--nofile=256", "--nproc=256", "--fsize=33554432",
           "--cpu=1800", "--", bwrap, "--unshare-all", "--die-with-parent",
           "--new-session", "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr", "/usr",
           "--ro-bind", sys.prefix, "/venv", "--symlink", "usr/bin", "/bin",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
           "--dev", "/dev", "--proc", "/proc", "--size", "67108864", "--tmpfs", "/tmp",
           "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/venv/bin:/usr/bin",
           "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--setenv", "LD_LIBRARY_PATH", "/usr/lib/wsl/lib", "--setenv", "CUDA_VISIBLE_DEVICES", "0",
           "--ro-bind", str(source.resolve()), "/work/method.py",
           "--ro-bind", str(TASK.resolve() / "worker.py"), "/work/worker.py", "--chdir", "/work"]
    if gpu:
        if not Path("/dev/dxg").exists():
            raise RuntimeError("This runner requires WSL2 CUDA")
        cmd += ["--dev-bind", "/dev/dxg", "/dev/dxg"]
    return cmd + ["--remount-ro", "/", "--", "/venv/bin/python", "-I", "-B"]


def scores(predictions, labels):
    """Class 113 is legal but always wrong."""
    if (type(predictions) is not list or len(predictions) != len(labels)
            or any(type(p) is not int or p < 0 or p > 113 for p in predictions)):
        raise ValueError("Invalid prediction vector")
    return sum(a == b for a,b in zip(predictions, labels, strict=True))


@contextmanager
def worker(source, initialization, timeout):
    """Bound the entire subprocess lifetime, including startup and blocked pipe writes."""
    with tempfile.TemporaryDirectory() as name, tempfile.TemporaryFile() as err:
        code = Path(name) / "method.py"
        code.write_text(source, encoding="utf-8")
        proc = subprocess.Popen(sandbox(code) + ["/work/worker.py"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, env={"PATH":"/usr/bin:/bin"})
        alarm = threading.Timer(timeout, proc.kill)
        alarm.daemon = True
        alarm.start()

        def request(**payload):
            """Read only bounded JSON from the worker. Never deserialize Python objects."""
            try:
                proc.stdin.write(json.dumps(payload).encode() + b"\n")
                proc.stdin.flush()
                line = proc.stdout.readline(131073)
                if not line.endswith(b"\n") or len(line) > 131072:
                    raise ValueError("No complete worker response")
                record = json.loads(line)
                if not isinstance(record,dict):
                    raise ValueError("Invalid response")
                return record
            except (BrokenPipeError,ValueError) as fault:
                err.seek(0)
                msg = err.read(16384).decode(errors="replace")[-1400:] or str(fault)
                if source == REFERENCE or "bwrap:" in msg or "local CUDA is required" in msg:
                    raise RuntimeError(msg) from fault
                raise CandidateError(msg) from fault

        try:
            if request(**initialization) != {"ready": True}:
                raise CandidateError("Missing ready signal")
            yield request
        finally:
            alarm.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stdin.close()


def calibration_budget(samples):
    """Scale three 400-update durations to twice a 40,000-update horizon."""
    if (len(samples) != 3 or min(samples) <= 0 or not all(map(math.isfinite, samples))
            or max(samples) > 1.25 * min(samples)):
        raise ValueError("Missing or unstable calibration samples")
    return math.ceil(200 * statistics.median(samples))


def train_interval(request, steps, clock):
    """Audit the worker interval against the host request and retain both durations."""
    sent = monotonic_ns()
    result = request(op="train", steps=steps)
    received = monotonic_ns()
    if set(result) != {"loss", "peak_mib", "begin_ns", "end_ns"} or any(
        type(result[k]) not in (int, float) or not math.isfinite(result[k]) for k in ("loss", "peak_mib")
    ):
        raise CandidateError("Invalid training response")
    begin, end = result["begin_ns"], result["end_ns"]
    try:
        clock.add(sent, begin, end, received)
    except ValueError as exc:
        raise CandidateError(str(exc)) from exc
    return dict(loss=result["loss"], peak_mib=result["peak_mib"],
                training_ns=end - begin, round_trip_ns=received - sent)


def run_method(source, split_seed, init_seed, budget, log, *, target="generalization",
               interval=25, max_updates=None, phase="score"):
    """Time full-batch updates only. Host grades a mixed permutation of both splits."""
    import random
    x,y,v,w = (t.tolist() for t in split(split_seed))
    indices = list(range(len(x)+len(v)))
    random.Random(split_seed + 947).shuffle(indices)
    rows = x + v
    mixed = [rows[i] for i in indices]
    clock, gate = Clock(), Gate(target,budget,interval)
    start = monotonic()
    init = dict(x=x,y=y,seed=init_seed)
    with worker(source, init, max(180, 3 * budget + 90)) as request:
        steps = 0
        stats = {}
        while True:
            result = request(op="predict", x=mixed)
            predictions = result.get("predictions")
            try:
                scores(predictions, [0]*len(rows))
            except ValueError as exc:
                raise CandidateError(str(exc)) from exc
            ordered = [0]*len(rows)
            for i, pred in zip(indices, predictions, strict=True):
                ordered[i] = pred
            train, val = scores(ordered[:len(y)], y), scores(ordered[len(y):], w)
            log("snapshot", phase=phase, update=steps, train=train/len(y), validation=val/len(w),
                train_correct=train, validation_correct=val, seconds=clock.seconds,
                elapsed=monotonic()-start, **stats)
            verdict = gate.check(steps,train,val,clock.seconds)
            if verdict:
                return verdict
            if max_updates is not None and steps >= max_updates:
                # A development observation horizon never becomes a hidden score.
                return None
            stats = train_interval(request, interval, clock)
            steps += interval


def calibrate(log):
    """Each worker discards 25 updates before constructing the measured state."""
    for attempt in range(2):
        durations = []
        for seed in range(1001,1004):
            measured = []
            def record(event,**fields):
                measured.append(fields["seconds"])
                log(event, **fields)
            run_method(REFERENCE, seed, seed+1000, 120, record, max_updates=400, phase="calibration")
            if len(measured) != 17:
                raise RuntimeError("Incomplete 400-update sample")
            durations.append(measured[-1])
        log("calibration", durations=durations, attempt=attempt)
        try:
            return calibration_budget(durations)
        except ValueError:
            if attempt:
                raise
