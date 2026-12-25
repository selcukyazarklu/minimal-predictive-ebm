"""Hypotheses-track runner: <=3 concurrent single-threaded pcell.ring_run processes, resumable."""
import csv, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
MAXP = 3
COMMON = ["--threads", "1", "--steps", "1500", "--plan", "--tasks", "standard,darkness",
          "--plan-episodes", "200", "--counterfactual", "--quiet"]
FIRST = ["--Dh", "2", "--Dz", "1", "--Dp", "4"]
MOD = ["--Dh", "8", "--Dz", "4", "--Dp", "16"]
REFS = "random,reactive,oracle,oracle_ps,truestate"


def main_jobs(s):
    J = [("refs", "ref", ["--method", "B", "--Dp", "4", "--controllers", REFS]),
         ("eop_d16", "moderate", ["--method", "eop", "--d", "16"]),
         ("eop_d8", "moderate", ["--method", "eop", "--d", "8"]),
         ("eop_d2", "first", ["--method", "eop", "--d", "2"])]
    for m in "DE":
        J.append((f"{m}rep_Dh8_Dz4_Dp16", "moderate",
                  ["--method", m] + MOD + ["--probe-mode", "joint", "--train_H", "10"]))
    for m in "DEFG":
        J.append((f"{m}_Dh8_Dz4_Dp16", "moderate", ["--method", m] + MOD))
    J.append(("C_Dh8_Dp16", "moderate", ["--method", "C", "--Dh", "8", "--Dp", "16"]))
    J.append(("B_Dp16", "moderate", ["--method", "B", "--Dp", "16"]))
    for m in "DEFG":
        J.append((f"{m}_Dh2_Dz1_Dp4", "first", ["--method", m] + FIRST))
    J.append(("C_Dh2_Dp4", "first", ["--method", "C", "--Dh", "2", "--Dp", "4"]))
    J.append(("B_Dp4", "first", ["--method", "B", "--Dp", "4"]))
    return J


def reg_jobs(s):
    J = []
    for d in (16, 4):
        if d == 4:
            J.append(("eop_d4", "eopreg", ["--method", "eop", "--d", "4"]))
        for lam in ("0.1", "1"):
            J.append((f"eop_d{d}_P{lam}", "eopreg", ["--method", "eop", "--d", str(d), "--eop-lamP", lam]))
            J.append((f"eop_d{d}_W{lam}", "eopreg", ["--method", "eop", "--d", str(d), "--eop-lamW", lam]))
    return J


def all_jobs():
    jobs = []
    for s in range(5):
        for name, grp, a in main_jobs(s):
            ctr = [] if name == "refs" else ["--controllers", "model"]
            jobs.append((f"{name}_s{s}", grp, a + ctr + ["--seed", str(s)] + COMMON))
    for s in range(5):
        for name, grp, a in reg_jobs(s):
            jobs.append((f"{name}_s{s}", grp, a + ["--controllers", "model", "--seed", str(s)] + COMMON))
    return jobs


def run():
    LOG = os.path.join(ROOT, "logs", "runner_log.csv")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    running, queue = [], all_jobs()
    with open(os.path.join(ROOT, "jobs.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["name", "group", "args"])
        for n, g, a in queue:
            w.writerow([n, g, " ".join(a)])
    while queue or running:
        stop = os.path.exists(os.path.join(ROOT, "STOP"))
        while queue and len(running) < MAXP and not stop:
            name, grp, args = queue.pop(0)
            out = os.path.join(ROOT, "runs", name)
            if os.path.exists(os.path.join(out, "run_info.csv")):
                continue
            os.makedirs(out, exist_ok=True)
            fh = open(os.path.join(ROOT, "logs", name + ".txt"), "w")
            p = subprocess.Popen([sys.executable, "-m", "pcell.ring_run"] + args + ["--out", out],
                                 stdout=fh, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
            running.append((name, p, fh, time.time()))
            print("start", name, time.strftime("%H:%M:%S"), flush=True)
        if stop and not running:
            break
        time.sleep(3)
        for item in list(running):
            name, p, fh, t0 = item
            if p.poll() is not None:
                fh.close()
                running.remove(item)
                with open(LOG, "a") as f:
                    csv.writer(f).writerow([name, p.returncode, round(time.time() - t0, 1),
                                            time.strftime("%H:%M:%S")])
                print("end", name, p.returncode, round(time.time() - t0, 1), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    run()
