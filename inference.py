"""One image in, one result out. Used by the API and by quick command line tests.

    python inference.py --ckpt runs/e1/model.pt --quality-ckpt runs/quality/quality.pt --image eye.jpg
"""
import argparse
import base64
import json
import threading

import cv2
import numpy as np
import torch

from dr_common import (ACTIONS, DISCLAIMER, GRADE_NAMES, GradCAM, cam_layer, decode, decode_bgr, head_outputs,
                       load_checkpoint, overlay_heatmap, preprocess_bgr, to_tensor)


class DRPredictor:
    def __init__(self, ckpt, quality_ckpt=None, device=None, low_confidence=0.6):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.cfg = load_checkpoint(ckpt, self.device)
        self.quality = self.qcfg = None
        if quality_ckpt:
            self.quality, self.qcfg = load_checkpoint(quality_ckpt, self.device)
        layer = cam_layer(self.model, self.cfg["arch"])
        self.cam = GradCAM(self.model, layer, self.cfg["head"]) if layer is not None else None
        self.low_confidence = low_confidence
        self.lock = threading.Lock()  # Grad-CAM hooks keep state, so one image at a time

    def _quality_score(self, bgr):
        size = self.qcfg["size"]
        x = to_tensor(preprocess_bgr(bgr, size)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(torch.sigmoid(self.quality(x).float()).item())

    def predict(self, data: bytes, heatmap=True):
        bgr = decode_bgr(data)
        if bgr is None or bgr.size == 0:
            raise ValueError("The file is not a readable image.")
        with self.lock:
            q = None
            if self.quality is not None:
                q = self._quality_score(bgr)
                if q < self.qcfg["reject_below"]:
                    return {"gradable": False, "quality_score": round(q, 4), "grade": None, "grade_name": None,
                            "referable": None, "action": "Retake the photo", "referral_score": None,
                            "referral_threshold": self.cfg["threshold"], "confidence": None, "low_confidence": None,
                            "grade_probs": None, "heatmap_b64": None,
                            "message": "Image quality is too low to grade. Retake the photo (dilated pupil, steady focus, no glare).",
                            "disclaimer": DISCLAIMER}
            rgb = preprocess_bgr(bgr, self.cfg["size"])
            x = to_tensor(rgb).unsqueeze(0).to(self.device)
            cam = None
            if heatmap and self.cam is not None:
                logits, cam = self.cam(x)
            else:
                with torch.no_grad():
                    logits = self.model(x).float()
            pred, ref, probs = decode(logits.cpu(), self.cfg["head"], self.cfg["temperature"])
        grade, ref, probs = int(pred[0]), float(ref[0]), probs[0]
        referable = ref >= self.cfg["threshold"]
        conf = float(probs.max())
        action = ACTIONS[max(grade, 2)] if referable else "Rescreen"
        msg = "Heatmap shows the areas that raised the referral score." if cam is not None else ""
        if referable and grade < 2:
            msg = "The grade looks mild, but the referral score passed the safety threshold, so referral is advised. " + msg
        elif not referable and grade >= 2:
            msg = "The predicted grade is 2 or higher but the referral score is below the threshold. A clinician should look closely. " + msg
        hm = None
        if cam is not None:
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay_heatmap(rgb, cam), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            hm = base64.b64encode(buf.tobytes()).decode() if ok else None
        return {"gradable": True, "quality_score": None if q is None else round(q, 4),
                "grade": grade, "grade_name": GRADE_NAMES[grade], "referable": bool(referable),
                "action": action,
                "referral_score": round(ref, 4), "referral_threshold": round(self.cfg["threshold"], 4),
                "confidence": round(conf, 4), "low_confidence": conf < self.low_confidence,
                "grade_probs": [round(float(v), 4) for v in probs], "heatmap_b64": hm,
                "message": msg.strip(), "disclaimer": DISCLAIMER}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--quality-ckpt", default=None)
    ap.add_argument("--image", required=True)
    ap.add_argument("--save-heatmap", default=None, help="write the heatmap overlay to this .jpg")
    a = ap.parse_args()
    pr = DRPredictor(a.ckpt, a.quality_ckpt)
    res = pr.predict(open(a.image, "rb").read(), heatmap=bool(a.save_heatmap))
    if a.save_heatmap and res.get("heatmap_b64"):
        open(a.save_heatmap, "wb").write(base64.b64decode(res["heatmap_b64"]))
    res = {k: v for k, v in res.items() if k != "heatmap_b64"}
    print(json.dumps(res, indent=2))
