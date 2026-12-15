"""Turn one raw dataset into a clean, resized, de-duplicated, split dataset.

Example (APTOS 2019 from Kaggle):
    python prepare_data.py --name aptos --images aptos/train_images --csv aptos/train.csv \
        --id-col id_code --label-col diagnosis --out data/processed

For a dataset you keep unseen until the end, add --external and list the
training sets with --against so that images that also appear in training are
removed from it:
    python prepare_data.py --name idrid --images ... --csv ... --id-col "Image name" \
        --label-col "Retinopathy grade" --external --against data/processed/aptos

Output folder: <out>/<name>/ with images/, labels.csv, hashes.csv,
duplicates.csv (every removed image and what it matched) and skipped.csv.
"""
import argparse
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dr_common import IMAGE_EXTS, HashIndex, fundus_hash, preprocess_bgr, read_bgr


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="short dataset name, e.g. aptos")
    p.add_argument("--images", required=True, help="folder with the raw images")
    p.add_argument("--csv", required=True, help="labels file")
    p.add_argument("--id-col", required=True, help="column with the image id (a number if --no-header)")
    p.add_argument("--label-col", required=True, help="column with the DR grade (a number if --no-header)")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--sep", default=",", help='column separator, use " " for space separated files')
    p.add_argument("--no-header", action="store_true", help="labels file has no header row")
    p.add_argument("--patient-col", default=None, help="column that identifies the patient")
    p.add_argument("--patient-regex", default=None, help='regex with one group on the id, e.g. "^(\\d+)_" for EyePACS')
    p.add_argument("--ungradable-label", type=int, default=None, help="label value meaning 'ungradable' (DDR uses 5)")
    p.add_argument("--external", action="store_true", help="whole dataset is an external test set")
    p.add_argument("--against", nargs="*", default=[], help="processed folders whose images must not appear here")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--dup-thresh", type=int, default=12, help="max differing bits (of 256) to call two images duplicates, at most 15")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def find_images(folder):
    found = {}
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTS:
                found.setdefault(Path(f).stem, Path(root) / f)
    return found


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def main():
    a = parse_args()
    if not 0 <= a.dup_thresh <= 15:
        raise SystemExit("--dup-thresh must be between 0 and 15 (the hash index only guarantees that range)")
    out = Path(a.out) / a.name
    img_dir = out / "images"
    if out.exists():
        shutil.rmtree(out)
    img_dir.mkdir(parents=True)

    header = None if a.no_header else 0
    df = pd.read_csv(a.csv, sep=a.sep, header=header, dtype=str, engine="python" if len(a.sep) > 1 or a.sep == " " else "c")
    idc = int(a.id_col) if a.no_header else a.id_col
    lbc = int(a.label_col) if a.no_header else a.label_col
    pc = (int(a.patient_col) if a.no_header else a.patient_col) if a.patient_col else None

    stems = find_images(a.images)
    print(f"{len(df)} label rows, {len(stems)} image files found")

    rows, skipped = [], []
    for _, r in df.iterrows():
        raw_id = str(r[idc]).strip()
        stem = Path(raw_id).stem if Path(raw_id).suffix.lower() in IMAGE_EXTS else raw_id
        try:
            grade = int(float(r[lbc]))
        except (TypeError, ValueError):
            skipped.append((raw_id, "label is not a number"))
            continue
        if stem not in stems:
            skipped.append((raw_id, "image file not found"))
            continue
        gradable = 1
        if a.ungradable_label is not None and grade == a.ungradable_label:
            gradable, grade = 0, -1
        elif grade not in range(5):
            skipped.append((raw_id, f"grade {grade} outside 0-4"))
            continue
        if pc is not None:
            patient = str(r[pc])
        elif a.patient_regex:
            m = re.search(a.patient_regex, stem)
            patient = m.group(1) if m else stem
        else:
            patient = stem  # no patient info: each image is its own group
        rows.append({"id": stem, "src": stems[stem], "grade": grade, "gradable": gradable, "patient": patient})
    print(f"{len(rows)} usable rows, {len(skipped)} skipped so far")

    # 1) preprocess + hash, in parallel
    def work(row):
        bgr = read_bgr(row["src"])
        if bgr is None or bgr.size == 0:
            return row["id"], None
        rgb = preprocess_bgr(bgr, a.size)
        dest = img_dir / (safe_name(row["id"]) + ".jpg")
        cv2.imwrite(str(dest), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return row["id"], fundus_hash(rgb)

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(work, rows))

    # 2) de-duplicate: against other datasets first, then inside this one
    ref = HashIndex()
    for d in a.against:
        hdf = pd.read_csv(Path(d) / "hashes.csv", dtype=str)
        for i, hx in zip(hdf["id"], hdf["hash"]):
            ref.add(bytes.fromhex(hx), f"{Path(d).name}:{i}")
    own = HashIndex()
    keep, dupes, hash_rows = [], [], []
    for row, (rid, h) in zip(rows, results):
        dest = img_dir / (safe_name(rid) + ".jpg")
        if h is None:
            skipped.append((rid, "unreadable image"))
            continue
        hit = ref.query(h, a.dup_thresh) or own.query(h, a.dup_thresh)
        if hit:
            dupes.append({"id": rid, "matches": hit[0], "distance": hit[1], "grade": row["grade"]})
            dest.unlink(missing_ok=True)
            continue
        own.add(h, rid)
        hash_rows.append({"id": rid, "hash": h.hex()})
        row["path"] = f"images/{dest.name}"
        keep.append(row)

    lab = pd.DataFrame(keep)
    if lab.empty:
        raise SystemExit("nothing left after cleaning")

    # 3) split, keeping every image of a patient in the same split
    if a.external:
        lab["split"] = "external"
    else:
        n_splits = 7  # fold 0 = test, fold 1 = val, rest = train (about 71/14/14)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=a.seed)
        lab["split"] = "train"
        for fold, (_, idx) in enumerate(sgkf.split(lab, lab["grade"], groups=lab["patient"])):
            if fold == 0:
                lab.loc[lab.index[idx], "split"] = "test"
            elif fold == 1:
                lab.loc[lab.index[idx], "split"] = "val"

    lab[["id", "path", "grade", "gradable", "patient", "split"]].to_csv(out / "labels.csv", index=False)
    pd.DataFrame(hash_rows).to_csv(out / "hashes.csv", index=False)
    pd.DataFrame(dupes, columns=["id", "matches", "distance", "grade"]).to_csv(out / "duplicates.csv", index=False)
    pd.DataFrame(skipped, columns=["id", "reason"]).to_csv(out / "skipped.csv", index=False)

    print(f"\nkept {len(lab)}, removed {len(dupes)} duplicates, skipped {len(skipped)} (see skipped.csv)")
    print("Look at duplicates.csv and open a few pairs before you trust the threshold.")
    print(pd.crosstab(lab["split"], lab["grade"]).to_string())
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
