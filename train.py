"""Train the DR grader. One script covers experiments E1 to E4 through flags.

E1  python train.py --data data/processed/aptos --arch efficientnet_b0 --head cls --aug light  --out runs/e1
E2  python train.py --data data/processed/aptos --arch efficientnet_b3 --head cls --aug light  --out runs/e2
E3  python train.py --data data/processed/aptos --arch efficientnet_b3 --head ord --aug heavy  --out runs/e3
E4  python train.py --data data/processed/aptos --arch dinov2_vits14 --size 224 --head ord --aug heavy --out runs/e4

Optional EyePACS pretraining, then fine-tuning on APTOS (same --arch and --head both times):
    python train.py --data data/processed/eyepacs --arch efficientnet_b0 --head cls --epochs 5 --out runs/pre
    python train.py --data data/processed/aptos --arch efficientnet_b0 --head cls --init runs/pre/model.pt --out runs/e1

(Between E1 and E3 change one thing at a time. E3 above changes loss and
augmentation together on purpose, as in the plan. Split it if you want to know
which of the two helped.)

After training it fits temperature scaling on the validation set, picks the
referral threshold on the validation set, freezes both inside model.pt and
only then looks at the internal test split.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dr_common import (FundusDataset, build_model, choose_threshold, decode, fit_temperature, full_report,
                       head_outputs, load_labels, ordinal_targets, save_checkpoint)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True, help="processed dataset folders")
    p.add_argument("--arch", default="efficientnet_b0")
    p.add_argument("--head", default="cls", choices=["cls", "ord"])
    p.add_argument("--aug", default="light", choices=["light", "heavy"])
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=16, help="lower this if the GPU runs out of memory")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--target-sens", type=float, default=0.95, help="sensitivity to reach on validation data")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--init", default=None, help="start from this model.pt (same arch and head), e.g. after pretraining on EyePACS")
    p.add_argument("--max-train", type=int, default=None, help="use only N training images (quick tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    return p.parse_args()


@torch.no_grad()
def get_logits(model, loader, device, amp):
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outs.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy()


def main():
    a = parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_labels(a.data)
    df = df[(df["gradable"] == 1) & (df["grade"] >= 0)]
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    if a.max_train:
        tr = tr.sample(min(a.max_train, len(tr)), random_state=a.seed)
    print(f"device {device} | train {len(tr)} val {len(va)} internal test {len(te)}")
    print("train grade counts:", np.bincount(tr["grade"], minlength=5).tolist())
    if len(tr) == 0 or len(va) == 0:
        raise SystemExit("empty train or val split: check prepare_data output")

    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    train_dl = DataLoader(FundusDataset(tr, a.size, True, a.aug), a.bs, shuffle=True, drop_last=len(tr) > a.bs, **kw)
    val_dl = DataLoader(FundusDataset(va, a.size), a.bs * 2, **kw)
    test_dl = DataLoader(FundusDataset(te, a.size), a.bs * 2, **kw) if len(te) else None

    n_out = head_outputs(a.head)
    model = build_model(a.arch, n_out, not a.no_pretrained)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["state_dict"])
        print(f"initialised from {a.init}")
    model = model.to(device)

    # weight the rare grades (square root keeps it from over-correcting)
    g = tr["grade"].to_numpy()
    if a.head == "cls":
        counts = np.bincount(g, minlength=5)
        w = torch.tensor((counts.sum() / (5 * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w)
        loss_fn = lambda z, y: crit(z, y)
    else:
        pos = np.array([(g > k).sum() for k in range(4)])
        pw = torch.tensor(np.sqrt((len(g) - pos) / np.maximum(pos, 1)), dtype=torch.float32, device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        loss_fn = lambda z, y: crit(z, ordinal_targets(y))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(train_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_qwk, best_state, bad, history = -2.0, None, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        logits, ys = get_logits(model, val_dl, device, amp)
        pred, ref, _ = decode(torch.tensor(logits), a.head)
        rep = full_report(ys, pred, ref, 0.5)
        history.append({"epoch": epoch, "train_loss": run / len(train_dl), "val_qwk": rep["qwk"], "val_acc": rep["accuracy"]})
        print(f"epoch {epoch:02d}  loss {run / len(train_dl):.4f}  val QWK {rep['qwk']:.4f}  val acc {rep['accuracy']:.3f}  ({time.time() - t0:.0f}s)")
        if rep["qwk"] > best_qwk:
            best_qwk, bad = rep["qwk"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    # calibrate and set the threshold on validation data, then freeze
    model.load_state_dict(best_state)
    logits, ys = get_logits(model, val_dl, device, amp)
    temp = fit_temperature(logits, ys, a.head)
    pred, ref, _ = decode(torch.tensor(logits), a.head, temp)
    thr = choose_threshold(ref, (ys >= 2).astype(int), a.target_sens)
    val_rep = full_report(ys, pred, ref, thr)
    cfg = {"arch": a.arch, "head": a.head, "n_out": n_out, "size": a.size, "temperature": float(temp),
           "threshold": float(thr), "target_sens": a.target_sens, "aug": a.aug, "seed": a.seed,
           "datasets": [Path(d).name for d in a.data], "best_val_qwk": float(best_qwk)}
    save_checkpoint(out / "model.pt", model, cfg)
    print(f"\nsaved {out / 'model.pt'} | temperature {temp:.3f} | referral threshold {thr:.3f} (frozen)")

    metrics = {"config": cfg, "val": val_rep}
    if test_dl is not None:
        logits, ys = get_logits(model, test_dl, device, amp)
        pred, ref, _ = decode(torch.tensor(logits), a.head, temp)
        metrics["internal_test"] = full_report(ys, pred, ref, thr)
        r = metrics["internal_test"]
        print(f"internal test: sens {r['sensitivity']['value']} spec {r['specificity']['value']} "
              f"QWK {r['qwk']} ECE {r['ece_referral']} grade3/4 missed {r['grade3_4_missed']}/{r['grade3_4_total']}")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
