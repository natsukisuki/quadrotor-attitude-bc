"""Train the phase-3 MLP using train and validation episodes only."""
import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

from .collect_data import sha256, write_json
from .mlp_data import FORMAL, fingerprint, fit_stats, load_split
from .models import CONTRACT, MLP, Predictor, normalized

PARAMS = dict(seed=20261214, epochs=240, batch_size=1024, lr=0.001, min_lr=0.00001,
              patience=35, optimizer="Adam", loss="MSE", schedule="CosineAnnealingLR",
              threads=1, device="cpu", dtype="float32")


def tensors(data, stats):
    return tuple(normalized(data[k], stats[k]) for k in ("x", "u"))


@torch.inference_mode()
def score(model, x, y):
    model.eval()
    return nn.functional.mse_loss(model(x), y).item()


def train(root, output, checkpoint, history_len, *, subset="train", stride=None, seed=None,
          epochs=None, patience=None):
    start = perf_counter()
    output.mkdir(parents=True)
    checkpoint.mkdir(parents=True)
    p = dict(PARAMS, seed=PARAMS["seed"] if seed is None else seed)
    if epochs is not None:
        p["epochs"] = epochs
    if patience is not None:
        p["patience"] = patience
    torch.set_num_threads(p["threads"])
    torch.use_deterministic_algorithms(True)
    random.seed(p["seed"])
    np.random.seed(p["seed"])
    torch.manual_seed(p["seed"])
    files = fingerprint(root)
    train_data = load_split(root, subset, history_len, stride=stride)
    val_data = load_split(root, "val", history_len, stride=stride)
    stats = fit_stats(train_data)
    x, y = tensors(train_data, stats)
    vx, vy = tensors(val_data, stats)
    ds = TensorDataset(x, y)
    # Pass whole index lists to TensorDataset, avoiding per-row Python collation.
    batches = BatchSampler(RandomSampler(ds), p["batch_size"], drop_last=False)
    loader = DataLoader(ds, sampler=batches, batch_size=None, num_workers=0)
    passes = {"train": 1, "train50": 2, "train25": 4}[subset]
    arch = dict(history_len=history_len, hidden=[64, 64])
    model = MLP(**arch)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, p["epochs"], eta_min=p["min_lr"])
    loss_fn = nn.MSELoss()
    config = dict(model=arch, contract=CONTRACT, normalization=stats, training=p,
                  parameters=sum(w.numel() for w in model.parameters()), data_sha256=files,
                  versions=dict(python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__),
                  train_samples=len(x), val_samples=len(vx))
    if stride is not None:
        config["sampling"] = dict(subset=subset, stride=stride, padding="first",
                                  passes=passes, updates_per_validation=len(loader)*passes)
    print(json.dumps(config))
    best, best_epoch = float("inf"), 0
    loop_start = perf_counter()
    with (output / "history.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "grad_norm_max", "seconds"])
        for epoch in range(1, p["epochs"]+1):
            tic = perf_counter()
            model.train()
            lr = optimizer.param_groups[0]["lr"]
            peak = 0.
            for xb, yb in (batch for _ in range(passes) for batch in loader):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                # Monitor only. An infinite threshold leaves finite gradients unchanged.
                norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                peak = max(peak, norm.item())
                optimizer.step()
            tr, val = score(model, x, y), score(model, vx, vy)
            if not np.isfinite([tr, val]).all():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            if val < best:
                best_epoch, best = epoch, val
                weights = copy.deepcopy(model.state_dict())
            scheduler.step()
            elapsed = perf_counter()-tic
            writer.writerow([epoch, tr, val, lr, peak, elapsed])
            f.flush()
            print(f"{epoch:3d} train={tr:.8f} val={val:.8f} lr={lr:.7f} "
                  f"grad_max={peak:.4f} seconds={elapsed:.3f} best={best_epoch}", flush=True)
            if epoch - best_epoch >= p["patience"]:
                break
    duration = perf_counter()-loop_start
    config.update(best_epoch=best_epoch, best_val=best)
    path = checkpoint / "best.pt"
    model.load_state_dict(weights)
    with torch.inference_mode():
        before = model(vx)
    torch.save(dict(config=config, state_dict=weights), path)
    write_json(checkpoint / "config.json", config)
    restored = Predictor(path)
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(vx), before, rtol=0, atol=0)
    if score(restored.model, vx, vy) != best or files != fingerprint(root):
        raise ValueError("Checkpoint or dataset changed")
    summary = dict(epochs=epoch, best_epoch=best_epoch, best_train=score(restored.model, x, y),
                   best_val=best, loop_seconds=duration, total_seconds=perf_counter()-start,
                   checkpoint_sha256=sha256(path), reload_val_exact=True)
    summary.update(updates=epoch*passes*len(loader), data_epochs=epoch*passes)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=FORMAL)
    parser.add_argument("--output", type=Path, default=Path("results/phase3/train"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/phase3"))
    parser.add_argument("--history-len", type=int, default=1)
    args = parser.parse_args()
    train(args.root, args.output, args.checkpoint, args.history_len)
