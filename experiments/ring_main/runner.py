import csv, subprocess, os, time, sys
from concurrent.futures import ThreadPoolExecutor
NW=int(sys.argv[1]) if len(sys.argv)>1 else 3
jobs=list(csv.DictReader(open("jobs.csv")))
os.makedirs("logs",exist_ok=True)
def log(msg):
    with open("logs/runner_log.txt","a") as f: f.write(time.strftime("%H:%M:%S ")+msg+"\n")
def run(j):
    out=f"runs/{j['name']}"
    if os.path.exists(f"{out}/run_info.csv"): return
    os.makedirs(out,exist_ok=True)
    cmd=[sys.executable]+f"-m pcell.run {j['args']} --threads 1 --quiet --out {out}".split()
    t=time.time(); log("START "+j['name'])
    with open(f"logs/{j['name']}.log","w") as lf:
        r=subprocess.run(cmd,stdout=lf,stderr=subprocess.STDOUT)
    log(f"END {j['name']} rc={r.returncode} wall={time.time()-t:.0f}s")
with ThreadPoolExecutor(NW) as ex:
    list(ex.map(run,jobs))
log("ALL DONE")
