"""Shared code for the DR screening project.

Preprocessing, near-duplicate hashing, datasets, models, Grad-CAM, calibration
and metrics. Every other script imports from here, so training and the API
always preprocess images the same way.
"""
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import Dataset
from torchvision import transforms as T

IMG_SIZE = 512
GRADE_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
ACTIONS = ["Rescreen", "Rescreen", "Refer", "Refer urgently", "Refer urgently"]
REFERABLE_MIN = 2  # grade >= 2 is referable
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DISCLAIMER = "Research prototype. Not a diagnosis. A clinician must confirm every result."


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def read_bgr(path):
    """cv2.imread that also works with non-ASCII paths (Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def decode_bgr(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def crop_black_border(bgr, thresh=10):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > thresh
    rows = np.where(mask.sum(1) > 5)[0]
    cols = np.where(mask.sum(0) > 5)[0]
    if len(rows) < 10 or len(cols) < 10:  # almost entirely black: leave it alone
        return bgr
    return bgr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def preprocess_bgr(bgr, size=IMG_SIZE):
    """Crop black border, pad to square, resize. Returns an RGB uint8 array."""
    img = pad_to_square(crop_black_border(bgr))
    interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
    img = cv2.resize(img, (size, size), interpolation=interp)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(rgb):
    """RGB uint8 HxWx3 -> normalised float tensor 3xHxW."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x - mean) / std


# --------------------------------------------------------------------------
# Near-duplicate hashing (used to stop leakage between and within datasets)
# --------------------------------------------------------------------------
_POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def fundus_hash(rgb) -> bytes:
    """256-bit difference hash of the central part of the image.

    The image is contrast-normalised first (so vessels dominate over the
    lighting gradient), and only the centre is hashed (the black corners are
    identical in every fundus photo and would make all hashes look alike).
    """
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = g - cv2.GaussianBlur(g, (0, 0), g.shape[0] / 30.0) + 128.0
    g = np.clip(g, 0, 255).astype(np.uint8)
    h, w = g.shape
    g = g[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]
    g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()  # 16 x 16 = 256 bits
    return np.packbits(bits).tobytes()  # 32 bytes


class HashIndex:
    """Find hashes within a Hamming distance. 16 bands of 16 bits: two hashes
    that differ in at most 15 bits must share at least one whole band."""

    def __init__(self, bands=16):
        self.bands = bands
        self.buckets = [dict() for _ in range(bands)]
        self.arr = []
        self.names = []

    def add(self, h: bytes, name: str):
        idx = len(self.arr)
        self.arr.append(np.frombuffer(h, np.uint8))
        self.names.append(name)
        for b in range(self.bands):
            self.buckets[b].setdefault(h[2 * b:2 * b + 2], []).append(idx)

    def query(self, h: bytes, thr: int):
        """Return (name, distance) of the closest hash within thr, or None."""
        cand = set()
        for b in range(self.bands):
            cand.update(self.buckets[b].get(h[2 * b:2 * b + 2], ()))
        hv = np.frombuffer(h, np.uint8)
        best = None
        for c in cand:
            d = int(_POPCNT[np.bitwise_xor(hv, self.arr[c])].sum())
            if d <= thr and (best is None or d < best[1]):
                best = (self.names[c], d)
        return best


# --------------------------------------------------------------------------
# Augmentation and datasets
# --------------------------------------------------------------------------
class RandomJPEG:
    def __init__(self, p=0.5, q=(30, 95)):
        self.p, self.q = p, q

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(np.random.randint(*self.q)))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownUp:
    """Shrink then enlarge: mimics a lower-resolution camera."""

    def __init__(self, p=0.3, f=(0.35, 0.8)):
        self.p, self.f = p, f

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        w, h = img.size
        s = np.random.uniform(*self.f)
        small = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def train_transform(size, aug="light"):
    ops = [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
    if aug == "heavy":
        ops += [
            T.RandomRotation(180),
            T.RandomAffine(0, scale=(0.9, 1.1)),
            T.ColorJitter(0.4, 0.4, 0.3, 0.05),
            T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3),
            RandomDownUp(0.3),
            RandomJPEG(0.5),
        ]
    else:
        ops += [T.RandomRotation(30), T.ColorJitter(0.2, 0.2, 0.1, 0.02)]
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


def eval_transform():
    return T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def _load_pil(path, size):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return img


class FundusDataset(Dataset):
    """df needs columns: path (absolute) and grade (0-4)."""

    def __init__(self, df, size, train=False, aug="light"):
        self.paths = df["path"].tolist()
        self.grades = df["grade"].astype(int).tolist()
        self.size = size
        self.tf = train_transform(size, aug) if train else eval_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(_load_pil(self.paths[i], self.size)), self.grades[i]


def load_labels(dirs):
    """Read labels.csv from each processed dataset folder; paths become absolute."""
    frames = []
    for d in dirs:
        d = Path(d)
        df = pd.read_csv(d / "labels.csv", dtype={"id": str})
        df["path"] = df["path"].map(lambda p, d=d: str((d / p).resolve()))
        df["dataset"] = d.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Synthetic degradations (stand-in for ungradable images, see train_quality.py)
# --------------------------------------------------------------------------
def degrade(rgb, rng):
    img = rgb.copy()
    h, w = img.shape[:2]
    kind = rng.choice(["blur", "dark", "bright", "glare", "eyelid", "noise"])
    if kind == "blur":
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(6, 16) * h / 512)
    elif kind == "dark":
        img = (img.astype(np.float32) * rng.uniform(0.08, 0.25)).astype(np.uint8)
    elif kind == "bright":
        img = np.clip(img.astype(np.float32) * rng.uniform(2.5, 4.0) + 30, 0, 255).astype(np.uint8)
    elif kind == "glare":
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = rng.uniform(0.25, 0.75, 2) * (h, w)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (rng.uniform(0.15, 0.3) * h) ** 2))
        img = np.clip(img.astype(np.float32) + 255 * blob[..., None] * rng.uniform(0.7, 1.0), 0, 255).astype(np.uint8)
    elif kind == "eyelid":
        cut = int(h * rng.uniform(0.4, 0.6))
        if rng.random() < 0.5:
            img[:cut] = (img[:cut] * 0.05).astype(np.uint8)
        else:
            img[h - cut:] = (img[h - cut:] * 0.05).astype(np.uint8)
    else:  # noise
        noisy = img.astype(np.float32) + rng.normal(0, 45, img.shape)
        img = cv2.GaussianBlur(np.clip(noisy, 0, 255).astype(np.uint8), (0, 0), 2 * h / 512)
    return img


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def head_outputs(head):
    """cls: 5 logits (softmax). ord: 4 cumulative logits, P(grade > k) for k = 0..3."""
    return 5 if head == "cls" else 4


def build_model(arch, n_out, pretrained=True):
    weights = "DEFAULT" if pretrained else None
    if arch.startswith("efficientnet"):
        m = getattr(torchvision.models, arch)(weights=weights)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, n_out))
    elif arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=weights)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_out)
    elif arch == "dinov2_vits14":  # E4. Needs internet to fetch the repo. Use --size 224.
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained)
        m = nn.Sequential(backbone, nn.Linear(backbone.embed_dim, n_out))
    else:
        raise ValueError(f"unknown arch {arch}")
    return m


def cam_layer(model, arch):
    if arch.startswith("efficientnet") or arch == "convnext_tiny":
        return model.features[-1]
    return None  # Grad-CAM is not set up for ViT models


def save_checkpoint(path, model, cfg):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = ck["cfg"]
    n_out = cfg.get("n_out", head_outputs(cfg.get("head", "cls")))
    model = build_model(cfg["arch"], n_out, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cfg


# --------------------------------------------------------------------------
# Decoding, calibration, thresholds
# --------------------------------------------------------------------------
def ordinal_targets(y):
    y = torch.as_tensor(y)
    return (y.unsqueeze(1) > torch.arange(4, device=y.device)).float()


def grade_probs(logits, head, temperature=1.0):
    z = torch.as_tensor(logits, dtype=torch.float32) / temperature
    if head == "cls":
        return F.softmax(z, dim=1)
    c = torch.cummin(torch.sigmoid(z), dim=1).values  # P(grade > k), forced monotone
    return torch.cat([1 - c[:, :1], c[:, :-1] - c[:, 1:], c[:, -1:]], dim=1)


def decode(logits, head, temperature=1.0):
    """Returns (pred_grade, referral_score, grade_probs) as numpy arrays."""
    p = grade_probs(logits, head, temperature)
    if head == "cls":
        pred = p.argmax(1)
    else:
        pred = torch.cumsum(p.flip(1), 1).flip(1)[:, 1:].gt(0.5).sum(1)  # count of P(>k) > 0.5
    ref = p[:, REFERABLE_MIN:].sum(1)
    return pred.numpy(), ref.numpy(), p.numpy()


def fit_temperature(logits, grades, head):
    logits = torch.as_tensor(logits, dtype=torch.float32)
    y = torch.as_tensor(grades)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        z = logits / log_t.exp()
        if head == "cls":
            loss = F.cross_entropy(z, y)
        else:
            loss = F.binary_cross_entropy_with_logits(z, ordinal_targets(y))
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0).item())


def choose_threshold(scores, y_ref, target_sens=0.95):
    """Largest threshold that still reaches target_sensitivity on this data.
    Call it on validation data only, then freeze the value."""
    pos = np.sort(np.asarray(scores)[np.asarray(y_ref) == 1])
    if len(pos) == 0:
        return 0.5
    k = int(math.floor((1 - target_sens) * len(pos)))
    return float(pos[k])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(centre - half, 4), round(centre + half, 4)]


def ece_binary(prob, y, bins=10):
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & ((prob < hi) if hi < 1 else (prob <= hi))
        if m.any():
            err += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(err)


def full_report(grades, pred, ref_score, threshold):
    grades, pred, ref_score = map(np.asarray, (grades, pred, ref_score))
    y_ref = (grades >= REFERABLE_MIN).astype(int)
    flag = (ref_score >= threshold).astype(int)
    tp = int(((flag == 1) & (y_ref == 1)).sum())
    fn = int(((flag == 0) & (y_ref == 1)).sum())
    tn = int(((flag == 0) & (y_ref == 0)).sum())
    fp = int(((flag == 1) & (y_ref == 0)).sum())
    sev = grades >= 3
    return {
        "n": int(len(grades)),
        "referral_threshold": round(float(threshold), 4),
        "sensitivity": {"value": round(tp / (tp + fn), 4) if tp + fn else None, "ci95": wilson(tp, tp + fn), "tp": tp, "fn": fn},
        "specificity": {"value": round(tn / (tn + fp), 4) if tn + fp else None, "ci95": wilson(tn, tn + fp), "tn": tn, "fp": fp},
        "qwk": round(float(cohen_kappa_score(grades, pred, weights="quadratic", labels=[0, 1, 2, 3, 4])), 4),
        "accuracy": round(float((grades == pred).mean()), 4),
        "ece_referral": round(ece_binary(ref_score, y_ref), 4),
        "grade3_4_total": int(sev.sum()),
        "grade3_4_missed": int((sev & (flag == 0)).sum()),
        "confusion_matrix": confusion_matrix(grades, pred, labels=[0, 1, 2, 3, 4]).tolist(),
    }


# --------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------
class GradCAM:
    """Heatmap of the evidence for 'referable' (grade >= 2)."""

    def __init__(self, model, layer, head):
        self.model, self.head = model, head
        self.act = self.grad = None
        self._h = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.act = out
        if out.requires_grad:  # not the case under torch.no_grad()
            out.register_hook(lambda g: setattr(self, "grad", g))

    def close(self):
        self._h.remove()

    def __call__(self, x):
        """x: 1x3xHxW tensor. Returns (logits [1,n], cam HxW in 0..1)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if self.head == "cls":
                target = torch.logsumexp(logits[:, REFERABLE_MIN:], 1) - torch.logsumexp(logits, 1)
            else:
                target = logits[:, 1]  # P(grade > 1) = P(grade >= 2)
            target.sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        self.act = self.grad = None
        return logits.detach(), cam


def overlay_heatmap(rgb, cam, alpha=0.4):
    cam = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * rgb + alpha * heat)
