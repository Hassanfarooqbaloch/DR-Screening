"""Evaluate a frozen model. Nothing here changes the model, the temperature or the threshold.

Internal test split:
    python evaluate.py --ckpt runs/e1/model.pt --data data/processed/aptos --split test
External sets (the real test of the project):
    python evaluate.py --ckpt runs/e1/model.pt --data data/processed/idrid data/processed/messidor2 \
        data/processed/mbrset --split external --quality-ckpt runs/quality/quality.pt
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dr_common import FundusDataset, decode, full_report, load_checkpoint, load_labels
from train_quality import score_images


def plot_cm(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5), range(5))
    ax.set_yticks(range(5), range(5))
    ax.set_xlabel("predicted grade")
    ax.set_ylabel("true grade")
    ax.set_title(title)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--split", default="external", choices=["test", "external", "val", "all"])
    p.add_argument("--quality-ckpt", default=None, help="also report the share of images the quality gate rejects")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(a.ckpt, device)
    out = Path(a.out) if a.out else Path(a.ckpt).parent / f"eval_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    internal = None
    mpath = Path(a.ckpt).parent / "metrics.json"
    if mpath.exists():
        internal = json.loads(mpath.read_text()).get("internal_test")
    qmodel = qcfg = None
    if a.quality_ckpt:
        qmodel, qcfg = load_checkpoint(a.quality_ckpt, device)

    print(f"model {cfg['arch']} / {cfg['head']} | temperature {cfg['temperature']:.3f} | frozen threshold {cfg['threshold']:.3f}")
    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0)
    results = {}
    for d in a.data:
        name = Path(d).name
        df = load_labels([d])
        if a.split != "all":
            df = df[df["split"] == a.split]
        res = {}
        graded = df[(df["gradable"] == 1) & (df["grade"] >= 0)]
        if len(graded):
            dl = DataLoader(FundusDataset(graded, cfg["size"]), a.bs, **kw)
            logits, ys = [], []
            with torch.no_grad():
                for x, y in dl:
                    logits.append(model(x.to(device)).float().cpu())
                    ys.append(y)
            logits, ys = torch.cat(logits), torch.cat(ys).numpy()
            pred, ref, _ = decode(logits, cfg["head"], cfg["temperature"])
            res["grading"] = full_report(ys, pred, ref, cfg["threshold"])
            plot_cm(res["grading"]["confusion_matrix"], f"{name} ({a.split})", out / f"{name}_confusion.png")
            if internal:
                res["change_from_internal"] = {
                    "qwk": round(res["grading"]["qwk"] - internal["qwk"], 4),
                    "sensitivity": None if None in (res["grading"]["sensitivity"]["value"], internal["sensitivity"]["value"])
                    else round(res["grading"]["sensitivity"]["value"] - internal["sensitivity"]["value"], 4),
                    "specificity": None if None in (res["grading"]["specificity"]["value"], internal["specificity"]["value"])
                    else round(res["grading"]["specificity"]["value"] - internal["specificity"]["value"], 4)}
        if qmodel is not None and len(df):
            scores = score_images(qmodel, df["path"].tolist(), qcfg["size"], device, a.bs)
            res["quality_gate"] = {"images": int(len(scores)),
                                   "share_rejected": round(float((scores < qcfg["reject_below"]).mean()), 4)}
        results[name] = res
        g = res.get("grading")
        if g:
            print(f"\n{name}: n={g['n']}  sens {g['sensitivity']['value']} {g['sensitivity']['ci95']}  "
                  f"spec {g['specificity']['value']} {g['specificity']['ci95']}  QWK {g['qwk']}  ECE {g['ece_referral']}  "
                  f"grade3/4 missed {g['grade3_4_missed']}/{g['grade3_4_total']}")
            if "change_from_internal" in res:
                print("   change from internal:", res["change_from_internal"])
        if "quality_gate" in res:
            print("   quality gate:", res["quality_gate"])
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
