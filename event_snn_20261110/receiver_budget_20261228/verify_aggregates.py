"""Validate the public aggregate snapshot; no dataset or external dependencies."""
import csv
import math
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def near(actual, expected, tol=1e-9):
    assert math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tol), (actual, expected)

def check_endpoints(name):
    groups = defaultdict(list)
    data = read(name)
    for x in data:
        c,w,t,u,a,q,late = (float(x[k]) for k in ("C","W","T","U","A","Q","AminusC"))
        assert all(-1e-9 <= z <= 1+1e-9 for z in (c,w,t,u,a,q,late))
        near(c+w+t+u, 1)
        near(a-c, late)
        assert c <= a+1e-9 and late <= t+1e-9
        h,b,d = (float(x[k]) for k in ("H","B","D"))
        near(h+b,d)
        if x["axis"]=="budget":
            groups[(x["scope"],h,x["model"])].append((b,c,a))
    for g in groups.values():
        g.sort()
        for i in range(1,len(g)):
            assert g[i][1]+1e-9 >= g[i-1][1]
            near(g[i][2],g[i-1][2])
    return data

historical=check_endpoints("historical_budget.csv")
paired=check_endpoints("interleaved_budget.csv")
pacer=read("pacer_decomposition.csv")
decomp=read("historical_decomposition.csv")
for x in decomp:
    near(x["deltaC_pp"],float(x["accuracy_component_pp"])+float(x["conditional_timeliness_component_pp"]))
for x in pacer:
    near(x["delta_C_pp"],float(x["accuracy_pp"])+float(x["conditional_timeliness_pp"]))
    near(x["accuracy_pp"],0)

def endpoint(scope, h, b, model):
    xs=[x for x in paired if x["scope"]==scope and x["axis"]=="budget" and float(x["H"])==h and float(x["B"])==b and x["model"]==model]
    assert len(xs)==1, xs
    return xs[0]
for m in ("count_cnn","relu","snn","gru","leaky_relu"):
    for h in (20,100):
        hi=endpoint("high_resolution",h,5,m)
        lo=endpoint("ordinary_sleep",h,5,m)
        near(hi["A"],lo["A"])
assert float(endpoint("high_resolution",20,5,"count_cnn")["C"]) > float(endpoint("high_resolution",20,5,"relu")["C"])
assert float(endpoint("ordinary_sleep",20,5,"count_cnn")["C"]) < float(endpoint("ordinary_sleep",20,5,"relu")["C"])
for mode,expected in (("high_resolution",(59.874608,47.962382,48.066876)),("ordinary_sleep",(12.539185,16.823406,11.494253))):
    for m,v in zip(("count_cnn","relu","snn"),expected):
        near(float(endpoint(mode,20,5,m)["C"])*100,v,1e-5)

classify=read("classification.csv")
def cls(model,condition,h):
    xs=[x for x in classify if x["model"]==model and x["condition"]==condition and int(x["H"])==h]
    assert len(xs)==1
    return xs[0]
for h,cnn,snn,nogain,silence in [(20,62.098215,51.405264,45.178529,(18,550)),(100,65.820778,56.575795,51.745010,(0,67))]:
    near(float(cls("count_cnn","joint_gain",h)["macro"])*100,cnn,1e-5)
    near(float(cls("snn","joint_gain",h)["macro"])*100,snn,1e-5)
    near(float(cls("snn","joint_nogain",h)["macro"])*100,nogain,1e-5)
    assert tuple(int(cls("snn",c,h)["silent"]) for c in ("joint_gain","joint_nogain"))==silence
for x in read("classification_pairs.csv"):
    assert sum(int(x[k]) for k in ("positive","negative","ties"))==29
lag={x["pacer"]:x for x in read("bin_release.csv")}
assert all(int(x["n"])==114840 for x in lag.values())
near(lag["high_resolution"]["p95_ms"],0.6236,1e-9)
near(lag["ordinary_sleep"]["p95_ms"],21.615275,1e-9)
print(f"PASS: {len(historical)} historical + {len(paired)} paced endpoints; {len(decomp)+len(pacer)} paired decompositions; {len(classify)} classification rows. Aggregate checks only.")
