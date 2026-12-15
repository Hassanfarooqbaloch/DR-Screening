"""Train the quality gate: gradable (1) or ungradable (0), so the app can ask for a retake.

Where the 'ungradable' examples come from:
  - real ones, if a dataset has them (DDR: prepare it with --ungradable-label 5), and
  - synthetic ones: gradable images made unusable on the fly (blur, too dark, too bright,
    glare, eyelid covering the view, noise).
Synthetic degradations are a stand-in. Real ungradable images from your own
camera will look different, so check the gate on real examples before trusting it.

    python train_quality.py --data data/processed/ddr data/processed/aptos --out runs/quality
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dr_common import build_model, degrade, load_labels, save_checkpoint, to_tensor, wilson


class QualityDataset(Dataset):
    def __init__(self, df, size, train):
        self.paths = df["path"].tolist()
        self.gradable = df["gradable"].astype(int).tolist()
        self.size, self.train = size, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb = np.array(Image.open(self.paths[i]).convert("RGB"))
        label = float(self.gradable[i])
        if label == 1:
            if self.train:
                do, rng = np.random.rand() < 0.5, np.random.default_rng()
            else:
                do, rng = i % 2 == 1, np.random.default_rng(i)  # fixed, so val/test never change
            if do:
                rgb, label = degrade(rgb, rng), 0.0
        if self.train and np.random.rand() < 0.5:
            rgb = rgb[:, ::-1]
        if rgb.shape[0] != self.size:
            rgb = cv2.resize(np.ascontiguousarray(rgb), (self.size, self.size), interpolation=cv2.INTER_AREA)
        return to_tensor(rgb), label


@torch.no_grad()
def get_scores(model, loader, device):
    model.eval()
    s, y = [], []
    for x, t in loader:
        s.append(torch.sigmoid(model(x.to(device)).float().squeeze(1)).cpu())
        y.append(t)
    return torch.cat(s).numpy(), torch.cat(y).numpy()


@torch.no_grad()
def score_images(model, paths, size, device, bs=16):
    """Gradable score (0 to 1) for each image file, scored exactly as it is."""
    model.eval()
    out = []
    for i in range(0, len(paths), bs):
        batch = []
        for pth in paths[i:i + bs]:
            rgb = np.array(Image.open(pth).convert("RGB"))
            if rgb.shape[0] != size:
                rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            batch.append(to_tensor(rgb))
        out.append(torch.sigmoid(model(torch.stack(batch).to(device)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def report(score, y, reject_below):
    ungr = y == 0
    rejected = score < reject_below
    tp, fn = int((rejected & ungr).sum()), int((~rejected & ungr).sum())
    tn, fp = int((~rejected & ~ungr).sum()), int((rejected & ~ungr).sum())
    return {"n": int(len(y)), "reject_below": reject_below,
            "sensitivity_ungradable": {"value": round(tp / (tp + fn), 4) if tp + fn else None, "ci95": wilson(tp, tp + fn)},
            "specificity_gradable": {"value": round(tn / (tn + fp), 4) if tn + fp else None, "ci95": wilson(tn, tn + fp)},
            "share_rejected": round(float(rejected.mean()), 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reject-below", type=float, default=0.5, help="reject images whose gradable score is below this")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_labels(a.data)
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    print(f"device {device} | train {len(tr)} val {len(va)} test {len(te)} | real ungradable in train: {int((tr['gradable'] == 0).sum())}")
    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0)
    train_dl = DataLoader(QualityDataset(tr, a.size, True), a.bs, shuffle=True, drop_last=len(tr) > a.bs, **kw)
    val_dl = DataLoader(QualityDataset(va, a.size, False), a.bs, **kw)

    model = build_model("efficientnet_b0", 1, not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(train_dl), pct_start=0.15)
    crit = nn.BCEWithLogitsLoss()

    best, best_state = 1e9, None
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for x, y in train_dl:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x.to(device)).float().squeeze(1), y.float().to(device))
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        s, y = get_scores(model, val_dl, device)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(s).clamp(1e-6, 1 - 1e-6), torch.tensor(y).float()))
        print(f"epoch {epoch:02d}  train loss {run / len(train_dl):.4f}  val loss {vloss:.4f}  ({time.time() - t0:.0f}s)")
        if vloss < best:
            best, best_state = vloss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    cfg = {"kind": "quality", "arch": "efficientnet_b0", "n_out": 1, "size": a.size, "reject_below": a.reject_below}
    save_checkpoint(out / "quality.pt", model, cfg)
    metrics = {"config": cfg, "val": report(*get_scores(model, val_dl, device), a.reject_below)}
    if len(te):
        test_dl = DataLoader(QualityDataset(te, a.size, False), a.bs, **kw)
        metrics["test"] = report(*get_scores(model, test_dl, device), a.reject_below)
        print("test:", json.dumps(metrics["test"]))
    (out / "quality_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {out / 'quality.pt'}")


if __name__ == "__main__":
    main()
