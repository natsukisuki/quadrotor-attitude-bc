"""Train one phase-6 checkpoint per process. No test samples or benchmark scores."""
import argparse
import copy
import csv
import json
import random
from time import perf_counter

import numpy as np
import torch

from .ablation import SEEDS
from .collect_data import sha256, write_json
from .extra_protocol import read_plan
from .extra_train import RULE
from .lstm import ROOT, WEIGHTS, LENGTHS, CONTRACT, WindowLSTM, LSTMPredictor
from .mlp_data import FORMAL, fingerprint, fit_stats, load_split
from .train import tensors


@torch.inference_mode()
def outputs(model,x):
    return torch.cat([model(b) for b in x.split(1024)])


def train(length,seed,threads):
    start = perf_counter()
    key = f"LSTM-{length}_{seed}"
    out, ck = ROOT/"train"/key, WEIGHTS/key
    out.mkdir(parents=True)
    ck.mkdir(parents=True)
    p = dict(RULE["training"], seed=seed, threads=threads)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = load_split(FORMAL,"train",length,stride=1)
    stats = fit_stats(data)
    x,y = tensors(data,stats)
    del data
    vx,vy = tensors(load_split(FORMAL,"val",length,stride=1),stats)
    x,vx = x.view(-1,length,9),vx.view(-1,length,9)
    assert len(x)==175680 and len(vx)==21960
    if length==5:
        ref=json.loads((WEIGHTS.parent/"phase5_extra"/f"H5-S1_{seed}"/"config.json").read_text())
        assert stats==ref["normalization"]
    arch=dict(history_len=length,input_size=9,hidden_size=32,num_layers=1)
    net=WindowLSTM(**arch)
    params=sum(q.numel() for q in net.parameters())
    assert params==5603
    config=dict(model=arch,training=p,parameters=params,contract=CONTRACT,normalization=stats,
                sampling=dict(stride=1,padding="first",updates_per_validation=172),
                data_sha256=fingerprint(FORMAL),torch=str(torch.__version__),train_samples=len(x),val_samples=len(vx))
    write_json(out/"initial.json",config)
    optim=torch.optim.Adam(net.parameters(),lr=p["lr"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,p["epochs"],eta_min=p["min_lr"])
    loss=torch.nn.MSELoss()
    best,best_epoch,updates=float("inf"),0,0
    print(key,p,params,net,flush=True)
    tic=perf_counter()
    with (out/"history.csv").open("x",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["epoch","updates","train_loss","val_loss","lr","grad_norm_max","seconds"])
        for epoch in range(1,p["epochs"]+1):
            t=perf_counter()
            net.train()
            peak=0.
            lr=optim.param_groups[0]["lr"]
            for idx in torch.randperm(len(x)).split(p["batch_size"]):
                optim.zero_grad(set_to_none=True)
                loss(net(x.index_select(0,idx)),y.index_select(0,idx)).backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
                peak=max(peak,norm.item())
                optim.step()
                updates+=1
            net.eval()
            tr=loss(outputs(net,x),y).item()
            val=loss(outputs(net,vx),vy).item()
            if not np.isfinite([tr,val]).all() or updates!=172*epoch:
                raise RuntimeError("Non-finite loss or unexpected update count")
            if val<best:
                best,best_epoch=val,epoch
                state=copy.deepcopy(net.state_dict())
            scheduler.step()
            writer.writerow([epoch,updates,tr,val,lr,peak,perf_counter()-t])
            f.flush()
            print(epoch,tr,val,"best",best_epoch,"seconds",round(perf_counter()-t,3),flush=True)
            if epoch-best_epoch>=p["patience"]:
                break
    duration=perf_counter()-tic
    config.update(best_epoch=best_epoch,best_val=best)
    net.load_state_dict(state)
    path=ck/"best.pt"
    torch.save(dict(config=config,state_dict=state),path)
    write_json(ck/"config.json",config)
    before=outputs(net,vx)
    restored=LSTMPredictor(path)
    torch.testing.assert_close(outputs(restored.model,vx),before,atol=0,rtol=0)
    assert loss(before,vy).item()==best
    summary=dict(epochs=epoch,best_epoch=best_epoch,best_val=best,best_train=loss(outputs(net,x),y).item(),
                 final_train=tr,final_val=val,updates=updates,early_stop=epoch<p["epochs"],parameters=params,
                 loop_seconds=duration,total_seconds=perf_counter()-start,checkpoint_sha256=sha256(path),
                 bytes=path.stat().st_size,reload_val_exact=True)
    write_json(out/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("length",type=int,choices=LENGTHS)
    ap.add_argument("seed",type=int,choices=SEEDS)
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    train(args.length,args.seed,args.threads)
