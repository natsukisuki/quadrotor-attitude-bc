"""Serial timing control on a fixed recorded sequence. No physics or new performance scores."""
import numpy as np
import torch

from .ablation import OUT, jobs, paths
from .closed_metrics import csv_save, timing
from .closed_loop import NeuralControl
from .models import Predictor
from .phase5_scenarios import History
from .phase5_run import RUN
from .phase5_stats import summarize


def bench():
    torch.set_num_threads(1)
    rows = []
    with np.load(RUN/"PID/47.npz") as f:
        states,targets=f["state"],f["target"]
    for key in jobs():
        net=Predictor(paths(key)[1]/"best.pt")
        def controller():
            return NeuralControl(net if net.width==9 else History(net),states[0])
        warm=controller()
        for a,b in zip(states[:32],targets[:32]):
            warm.act(a,b)
        log=[]
        for _ in range(3):
            m=controller()
            log.extend(m.act(a,b) for a,b in zip(states,targets))
        row=dict(controller=key,group=key.split("_")[0],parameters=net.config["parameters"])
        for k in ("infer","control"):
            values=timing(np.array([d[k+"_us"] for d in log]))
            row.update({k+"_"+n:v for n,v in values.items()})
        rows.append(row)
        print(key,row["infer_mean_us"],row["control_mean_us"])
    csv_save(OUT/"stats/serial.csv",rows)
    csv_save(OUT/"stats/serial_groups.csv",summarize(rows,["group"]))


if __name__=="__main__":
    bench()
