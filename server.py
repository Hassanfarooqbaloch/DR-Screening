"""FastAPI service for the Flutter app (research prototype).

    set DR_CKPT=runs/e1/model.pt                      (Windows cmd; use export on Linux/Mac/Colab)
    set DR_QUALITY_CKPT=runs/quality/quality.pt       (optional)
    set DR_API_KEY=some-long-random-string            (optional, then send it as the X-API-Key header)
    uvicorn server:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /health
    POST /predict                    multipart: file             -> result (nothing is stored)
    POST /screenings                 multipart: patient_id, eye, file -> stores result for clinician review
    GET  /screenings?status=pending_review
    GET  /screenings/{id}
    GET  /screenings/{id}/heatmap    image/jpeg
    POST /screenings/{id}/review     json: clinician_grade (0-4), notes

Not included: user accounts and roles. The API key is a single shared secret.
Use an anonymous patient code (for example P-0042), never a name.
"""
import base64
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from dr_common import DISCLAIMER
from inference import DRPredictor

DATA_DIR = Path(os.environ.get("DR_DATA_DIR", "server_data"))
(DATA_DIR / "heatmaps").mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "screenings.db"
MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(title="DR screening API (research prototype)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_predictor = None
_plock = threading.Lock()


def get_predictor():
    global _predictor
    with _plock:
        if _predictor is None:
            ckpt = os.environ.get("DR_CKPT")
            if not ckpt:
                raise HTTPException(503, "DR_CKPT is not set on the server")
            _predictor = DRPredictor(ckpt, os.environ.get("DR_QUALITY_CKPT"))
        return _predictor


def check_key(x_api_key: Optional[str] = Header(default=None)):
    key = os.environ.get("DR_API_KEY")
    if key and x_api_key != key:
        raise HTTPException(401, "Missing or wrong X-API-Key header")


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS screenings (
        id TEXT PRIMARY KEY, created REAL, patient_id TEXT, eye TEXT, status TEXT,
        result TEXT, clinician_grade INTEGER, notes TEXT, reviewed REAL)""")
    return con


def as_dict(row):
    d = dict(row)
    d["result"] = json.loads(d["result"])
    d["has_heatmap"] = (DATA_DIR / "heatmaps" / f"{d['id']}.jpg").exists()
    d["disclaimer"] = DISCLAIMER
    return d


def run_model(data: bytes, heatmap: bool):
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB")
    try:
        return get_predictor().predict(data, heatmap)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/health")
def health():
    p = get_predictor()
    c = p.cfg
    return {"status": "ok", "model": {k: c[k] for k in ("arch", "head", "size", "threshold", "temperature")},
            "quality_gate": p.quality is not None, "disclaimer": DISCLAIMER}


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(file: UploadFile = File(...), heatmap: bool = True):
    return run_model(file.file.read(), heatmap)


@app.post("/screenings", dependencies=[Depends(check_key)])
def create_screening(patient_id: str = Form(...), eye: str = Form(...), file: UploadFile = File(...)):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", patient_id):
        raise HTTPException(422, "patient_id must be an anonymous code: letters, digits, - and _ (max 40)")
    if eye not in ("left", "right"):
        raise HTTPException(422, "eye must be 'left' or 'right'")
    result = run_model(file.file.read(), True)
    sid = uuid.uuid4().hex[:12]
    hm = result.pop("heatmap_b64", None)
    if hm:
        (DATA_DIR / "heatmaps" / f"{sid}.jpg").write_bytes(base64.b64decode(hm))
    status = "pending_review" if result["gradable"] else "retake"
    with db() as con:
        con.execute("INSERT INTO screenings VALUES (?,?,?,?,?,?,NULL,NULL,NULL)",
                    (sid, time.time(), patient_id, eye, status, json.dumps(result)))
        row = con.execute("SELECT * FROM screenings WHERE id=?", (sid,)).fetchone()
    return as_dict(row)


@app.get("/screenings", dependencies=[Depends(check_key)])
def list_screenings(status: Optional[str] = None, patient_id: Optional[str] = None, limit: int = 200):
    q, args = "SELECT * FROM screenings WHERE 1=1", []
    if status:
        q += " AND status=?"
        args.append(status)
    if patient_id:
        q += " AND patient_id=?"
        args.append(patient_id)
    q += " ORDER BY created DESC LIMIT ?"
    args.append(min(limit, 500))
    with db() as con:
        return [as_dict(r) for r in con.execute(q, args).fetchall()]


def get_row(sid):
    with db() as con:
        row = con.execute("SELECT * FROM screenings WHERE id=?", (sid,)).fetchone()
    if row is None:
        raise HTTPException(404, "No such screening")
    return row


@app.get("/screenings/{sid}", dependencies=[Depends(check_key)])
def get_screening(sid: str):
    return as_dict(get_row(sid))


@app.get("/screenings/{sid}/heatmap", dependencies=[Depends(check_key)])
def get_heatmap(sid: str):
    row = get_row(sid)
    path = DATA_DIR / "heatmaps" / f"{row['id']}.jpg"
    if not path.exists():
        raise HTTPException(404, "No heatmap for this screening")
    return FileResponse(path, media_type="image/jpeg")


class Review(BaseModel):
    clinician_grade: int = Field(ge=0, le=4)
    notes: str = Field(default="", max_length=2000)


@app.post("/screenings/{sid}/review", dependencies=[Depends(check_key)])
def review_screening(sid: str, body: Review):
    row = get_row(sid)
    if row["status"] == "retake":
        raise HTTPException(409, "This image was rejected as ungradable. Capture a new photo instead.")
    with db() as con:
        con.execute("UPDATE screenings SET status='reviewed', clinician_grade=?, notes=?, reviewed=? WHERE id=?",
                    (body.clinician_grade, body.notes, time.time(), row["id"]))
        row = con.execute("SELECT * FROM screenings WHERE id=?", (row["id"],)).fetchone()
    return as_dict(row)
