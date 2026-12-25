"""Resumable job runner for the robustness track.  Reads jobs.csv (name, group, out, deps, cmd),
runs at most MAXPROC jobs at once, skips jobs whose out/run_info.csv exists, waits for dependencies
(deps = ';'-separated out dirs whose run_info.csv must exist), skips dependents of failed jobs.
Create the file STOP_RUNNER to stop launching new jobs.  Log: logs/runner_log.csv."""
import csv
import os
import shlex
import subprocess
import sys
import time

MAXPROC = int(os.environ.get("MAXPROC", "2"))
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
os.makedirs("logs", exist_ok=True)
LOG = "logs/runner_log.csv"
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1")


def log(**kw):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "event", "name", "rc", "wall_s", "n_running", "n_left"])
        if new:
            w.writeheader()
        w.writerow({k: kw.get(k, "") for k in w.fieldnames})


def done(out):
    return os.path.exists(os.path.join(out, "run_info.csv"))


jobs = list(csv.DictReader(open("jobs.csv")))
pending = [j for j in jobs if not done(j["out"])]
failed, running = set(), {}
log(time=time.strftime("%F %T"), event="start", name=f"{len(pending)} pending of {len(jobs)}",
    n_running=0, n_left=len(pending))
while pending or running:
    for name, (proc, t0, j, fh) in list(running.items()):
        rc = proc.poll()
        if rc is not None:
            fh.close()
            del running[name]
            if rc != 0 or not done(j["out"]):
                failed.add(j["out"])
            log(time=time.strftime("%F %T"), event="end", name=name, rc=rc, wall_s=f"{time.time() - t0:.1f}",
                n_running=len(running), n_left=len(pending))
    stop = os.path.exists("STOP_RUNNER")
    if not stop:
        for j in list(pending):
            if len(running) >= MAXPROC:
                break
            deps = [d for d in j["deps"].split(";") if d]
            if any(d in failed for d in deps):
                pending.remove(j)
                failed.add(j["out"])
                log(time=time.strftime("%F %T"), event="skip_depfail", name=j["name"], n_left=len(pending))
                continue
            if not all(done(d) for d in deps):
                continue
            pending.remove(j)
            if done(j["out"]):
                continue
            os.makedirs(j["out"], exist_ok=True)
            fh = open(os.path.join(j["out"], "stdout.txt"), "w")
            cmd = [sys.executable] + shlex.split(j["cmd"])
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
            running[j["name"]] = (proc, time.time(), j, fh)
            log(time=time.strftime("%F %T"), event="launch", name=j["name"], n_running=len(running),
                n_left=len(pending))
    elif not running:
        break
    time.sleep(5)
log(time=time.strftime("%F %T"), event="finish", name=f"failed={len(failed)}", n_running=0, n_left=len(pending))
