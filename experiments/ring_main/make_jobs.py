import csv
E="ring"; jobs=[]
def add(group, model, seed, extra="", plan=None, name=None):
    a=f"--env {E} --model {model} --seed {seed} {extra}".strip()
    if plan: a+=f" --plan --controllers {plan}"
    jobs.append(dict(name=name, group=group, args=a))
# A main (slowest first)
for s in range(5):
    for m in ["cell","amortised"]:
        add("main",m,s,plan="model,memoryless",name=f"main_{m}_s{s}")
for s in range(5):
    add("main","persistence",s,plan="random,reactive,oracle,oracle_ps,truestate",name=f"main_persistence_s{s}")
for s in range(5):
    for m in ["noaction","window","gru"]:
        add("main",m,s,plan="model",name=f"main_{m}_s{s}")
    add("main","noinfer",s,name=f"main_noinfer_s{s}")
for s in range(3):
    add("probe_control","cell",s,extra="--steps 0",name=f"probectl_cell_steps0_s{s}")
# B capacity
for s in range(3):
    for d in [32,16]:
        add("capacity","cell",s,extra=f"--d {d} --steps 4000 --plan-episodes 200",plan="model",name=f"cap_cell_d{d}_steps4000_s{s}")
# C ablations
P="--plan-episodes 100"
for s in range(3):
    for d in [32,8,4,2]:
        add("ablation_d","cell",s,extra=f"--d {d} {P}",plan="model",name=f"abl_d{d}_s{s}")
for s in range(3):
    for H in [15,5,1]:
        add("ablation_H","cell",s,extra=f"--H {H} {P}",plan="model",name=f"abl_H{H}_s{s}")
for s in range(3):
    for K in [5,1]:
        add("ablation_K","cell",s,extra=f"--K {K} {P}",plan="model",name=f"abl_K{K}_s{s}")
for s in range(3):
    for sg in ["0.01","0.1"]:
        add("ablation_sigma","cell",s,extra=f"--sigma {sg} {P}",plan="model",name=f"abl_sigma{sg}_s{s}")
        add("ablation_sigma_ref","persistence",s,extra=f"--sigma {sg} {P}",plan="random,reactive,oracle,oracle_ps,truestate",name=f"abl_sigma{sg}_ref_s{s}")
with open("jobs.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["name","group","args"]); w.writeheader(); w.writerows(jobs)
from collections import Counter
print(len(jobs), Counter(j["group"] for j in jobs))
