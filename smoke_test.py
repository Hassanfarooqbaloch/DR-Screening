"""Check that the whole pipeline runs, using small synthetic 'fundus' pictures.

    python smoke_test.py

It needs no dataset and no GPU, and takes a few minutes on a CPU. It checks that the CODE works
(prepare, dedupe, train, evaluate, quality gate, API). The numbers it prints mean nothing:
the pictures are fake.
"""
import base64
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PY = sys.executable
SIZE = "128"


def make_fundus(grade, rng, h=360, w=440):
    img = np.zeros((h, w, 3), np.uint8)
    cx, cy, r = w // 2, h // 2, h // 2 - 8
    base = (int(rng.integers(25, 50)), int(rng.integers(70, 100)), int(rng.integers(150, 200)))  # BGR
    cv2.circle(img, (cx, cy), r, base, -1)
    for _ in range(10):  # vessels
        pts = np.cumsum(rng.normal(0, 18, (8, 2)), 0) + (cx + rng.normal(0, 30), cy + rng.normal(0, 30))
        cv2.polylines(img, [pts.astype(np.int32)], False, (20, 30, 90), int(rng.integers(1, 4)))
    cv2.circle(img, (cx + int(rng.integers(60, 110)), cy), 22, (120, 200, 240), -1)  # optic disc
    for _ in range(grade * 14 + int(rng.integers(0, 4))):  # red lesions
        x, y = rng.integers(cx - r + 20, cx + r - 20), rng.integers(cy - r + 20, cy + r - 20)
        if (x - cx) ** 2 + (y - cy) ** 2 < (r - 10) ** 2:
            cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 5)), (10, 10, 120), -1)
    if grade >= 3:
        for _ in range(10):
            cv2.circle(img, (int(cx + rng.normal(0, 60)), int(cy + rng.normal(0, 60))), 6, (140, 230, 250), -1)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


def step(msg):
    print(f"\n=== {msg}", flush=True)


def run(*args):
    cmd = [PY, *map(str, args)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    tail = "\n".join(r.stdout.strip().splitlines()[-6:])
    print(tail)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(f"FAILED: {' '.join(cmd[1:3])}")
    return r.stdout


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dr_smoke_"))
    rng = np.random.default_rng(0)
    print("working in", tmp)

    # ---- raw 'training' dataset: 120 images + 4 re-saved copies, 10 'ungradable' (label 5)
    raw, ext = tmp / "raw_train", tmp / "raw_ext"
    (raw / "imgs").mkdir(parents=True)
    (ext / "imgs").mkdir(parents=True)
    grades = [0] * 50 + [1] * 20 + [2] * 28 + [3] * 12 + [4] * 10
    rows = []
    for i, g in enumerate(grades):
        im = make_fundus(g, rng)
        cv2.imwrite(str(raw / "imgs" / f"img{i:03d}.png"), im)
        rows.append((f"img{i:03d}", g))
    for i in range(10):  # ungradable: very dark or very blurred
        im = make_fundus(1, rng)
        im = (im * 0.12).astype(np.uint8) if i % 2 else cv2.GaussianBlur(im, (0, 0), 14)
        cv2.imwrite(str(raw / "imgs" / f"bad{i:02d}.png"), im)
        rows.append((f"bad{i:02d}", 5))
    for k in range(4):  # near-duplicates: recompressed + slightly resized copies of 4 originals
        im = cv2.imread(str(raw / "imgs" / f"img{k * 7:03d}.png"))
        im = cv2.resize(im, (int(im.shape[1] * 0.95), int(im.shape[0] * 0.95)))
        cv2.imwrite(str(raw / "imgs" / f"copy{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 75])
        rows.append((f"copy{k}", grades[k * 7]))
    pd.DataFrame(rows, columns=["id_code", "diagnosis"]).to_csv(raw / "labels.csv", index=False)

    # ---- raw 'external' dataset: 30 images + 2 images that are also in training (must be removed)
    erows = []
    for i in range(30):
        g = int(rng.choice([0, 0, 1, 2, 2, 3, 4]))
        cv2.imwrite(str(ext / "imgs" / f"e{i:02d}.png"), make_fundus(g, rng))
        erows.append((f"e{i:02d}", g))
    for k in range(2):
        shutil.copy(raw / "imgs" / f"img{20 + k:03d}.png", ext / "imgs" / f"leak{k}.png")
        erows.append((f"leak{k}", 0))
    pd.DataFrame(erows, columns=["name", "grade"]).to_csv(ext / "labels.csv", index=False)

    proc = tmp / "processed"
    runs = tmp / "runs"

    step("1. prepare_data: training set (dedupe, ungradable label, patient-safe split)")
    run("prepare_data.py", "--name", "fake_train", "--images", raw / "imgs", "--csv", raw / "labels.csv",
        "--id-col", "id_code", "--label-col", "diagnosis", "--ungradable-label", 5, "--out", proc,
        "--size", SIZE, "--workers", 2)
    lab = pd.read_csv(proc / "fake_train" / "labels.csv")
    dup = pd.read_csv(proc / "fake_train" / "duplicates.csv")
    check(len(dup) == 4, f"4 near-duplicates removed (got {len(dup)})")
    check(len(lab) == 130 + 0, f"130 images kept (got {len(lab)})")
    check((lab["gradable"] == 0).sum() == 10, "10 ungradable images marked")
    check(set(lab["split"]) == {"train", "val", "test"}, "train/val/test splits exist")

    step("2. prepare_data: external set with --against (cross-dataset leakage removal)")
    run("prepare_data.py", "--name", "fake_ext", "--images", ext / "imgs", "--csv", ext / "labels.csv",
        "--id-col", "name", "--label-col", "grade", "--external", "--against", proc / "fake_train",
        "--out", proc, "--size", SIZE, "--workers", 2)
    edup = pd.read_csv(proc / "fake_ext" / "duplicates.csv")
    check(len(edup) == 2 and edup["matches"].str.startswith("fake_train:").all(), f"2 leaked images removed from external set (got {len(edup)})")

    for head, aug in (("cls", "light"), ("ord", "heavy")):
        step(f"3. train.py head={head} aug={aug} (EfficientNet-B0, no pretrained weights, {SIZE}px)")
        out = runs / f"e_{head}"
        run("train.py", "--data", proc / "fake_train", "--arch", "efficientnet_b0", "--head", head, "--aug", aug,
            "--size", SIZE, "--epochs", 2, "--bs", 8, "--workers", 0, "--no-pretrained", "--out", out)
        check((out / "model.pt").exists() and (out / "metrics.json").exists(), "model.pt and metrics.json written")

    step("4. train_quality.py (real ungradable + synthetic damage)")
    run("train_quality.py", "--data", proc / "fake_train", "--size", SIZE, "--epochs", 1, "--bs", 16,
        "--workers", 0, "--no-pretrained", "--out", runs / "quality")
    check((runs / "quality" / "quality.pt").exists(), "quality.pt written")

    step("5. evaluate.py on internal test and external set")
    run("evaluate.py", "--ckpt", runs / "e_ord" / "model.pt", "--data", proc / "fake_train", "--split", "test", "--workers", 0)
    run("evaluate.py", "--ckpt", runs / "e_ord" / "model.pt", "--data", proc / "fake_ext", "--split", "external",
        "--quality-ckpt", runs / "quality" / "quality.pt", "--workers", 0)
    check((runs / "e_ord" / "eval_external" / "results.json").exists(), "external results.json written")
    check((runs / "e_ord" / "eval_external" / "fake_ext_confusion.png").exists(), "confusion matrix image written")

    step("6. inference.py (single image, Grad-CAM, quality gate)")
    sample = raw / "imgs" / "img030.png"
    out = run("inference.py", "--ckpt", runs / "e_ord" / "model.pt", "--quality-ckpt", runs / "quality" / "quality.pt",
              "--image", sample, "--save-heatmap", tmp / "heat.jpg")
    check((tmp / "heat.jpg").exists() and cv2.imread(str(tmp / "heat.jpg")) is not None, "heatmap image written and readable")

    step("7. API (FastAPI test client)")
    os.environ.update(DR_CKPT=str(runs / "e_cls" / "model.pt"), DR_QUALITY_CKPT=str(runs / "quality" / "quality.pt"),
                      DR_DATA_DIR=str(tmp / "server_data"), DR_API_KEY="secret")
    sys.path.insert(0, str(HERE))
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    H = {"X-API-Key": "secret"}
    check(c.get("/health").json()["status"] == "ok", "GET /health")
    check(c.post("/predict", files={"file": ("a.png", sample.read_bytes())}).status_code == 401, "missing API key is rejected")
    r = c.post("/predict", headers=H, files={"file": ("a.png", sample.read_bytes(), "image/png")})
    j = r.json()
    check(r.status_code == 200 and "gradable" in j, "POST /predict returns a result")
    if j["gradable"]:
        check(j["grade"] in range(5) and len(j["grade_probs"]) == 5 and j["heatmap_b64"], "result has grade, probabilities, heatmap")
        cv2.imdecode(np.frombuffer(base64.b64decode(j["heatmap_b64"]), np.uint8), 1).shape
    check(c.post("/predict", headers=H, files={"file": ("a.txt", b"not an image")}).status_code == 400, "non-image upload gives 400")
    bad = (raw / "imgs" / "bad01.png").read_bytes()
    jb = c.post("/predict", headers=H, files={"file": ("b.png", bad)}).json()
    print("   dark test image -> gradable =", jb["gradable"], "(a 1-epoch gate on fake data may not catch it)")
    r = c.post("/screenings", headers=H, data={"patient_id": "P-0001", "eye": "left"}, files={"file": ("a.png", sample.read_bytes())})
    check(r.status_code == 200, "POST /screenings stores a screening")
    sid = r.json()["id"]
    check(c.post("/screenings", headers=H, data={"patient_id": "John Smith", "eye": "left"}, files={"file": ("a.png", sample.read_bytes())}).status_code == 422,
          "a patient name is rejected (anonymous codes only)")
    check(len(c.get("/screenings", headers=H, params={"status": r.json()["status"]}).json()) >= 1, "GET /screenings lists it")
    if r.json()["status"] == "pending_review":
        check(c.get(f"/screenings/{sid}/heatmap", headers=H).status_code == 200, "GET heatmap")
        rv = c.post(f"/screenings/{sid}/review", headers=H, json={"clinician_grade": 2, "notes": "ok"})
        check(rv.status_code == 200 and rv.json()["status"] == "reviewed", "clinician review saved")
    check(c.post(f"/screenings/{sid}/review", headers=H, json={"clinician_grade": 9}).status_code == 422, "grade 9 is rejected")

    print("\nALL CHECKS PASSED. (Metrics from this test are meaningless: the images are fake.)")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
