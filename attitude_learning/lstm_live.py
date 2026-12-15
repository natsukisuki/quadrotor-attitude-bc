"""Real call durations by suite. Count each physical step exactly once."""
import json
import numpy as np
from .closed_metrics import timing,csv_save
from .lstm import ROOT
from .lstm_run import LSTMS,labels,folder

def report():
    specs=json.loads((ROOT/"protocol.json").read_text())["cases"]
    rows=[]
    for key in LSTMS:
        groups={}
        for s in specs:
            with np.load(folder(key)/(s["code"]+".npz")) as d:
                for k in ("infer_us","control_us"):
                    suite=s["suite"] if s["suite"]!="fixed" else s["family"]
                    for label in ("all",suite):
                        groups.setdefault((label,k),[]).append(d[k])
        for (label,k),arrays in groups.items():
            rows.append(dict(**labels(key),suite=label,field=k,**timing(np.concatenate(arrays))))
    csv_save(ROOT/"stats/live.csv",rows)
    for row in rows:
        if row["over_period"] or row["suite"]=="all":
            print(row)


if __name__=="__main__":
    report()
