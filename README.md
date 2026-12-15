# Diabetic retinopathy screening: training pipeline and API

Code for the semester project plan "Diabetic Retinopathy Screening and Grading System".
It takes a fundus photo, rejects unusable images, grades 0 to 4, flags referral (grade 2 or higher),
and draws a Grad-CAM heatmap. A FastAPI server exposes it to your Flutter app.

**Research prototype. Not a diagnosis.** Using real patient images needs ethics approval and consent.

## What was tested, and what was not

Tested (on a CPU, with fake "fundus" pictures drawn by `smoke_test.py`): data preparation, duplicate
removal, the patient-safe split, training with both heads, calibration, threshold selection,
evaluation, the quality gate, Grad-CAM, and every API endpoint. On a larger fake set the model's
loss fell and its QWK rose from 0 to about 0.75, so the training loop does learn.

Not tested, because it needs things that were not available:
- Any real dataset. No real accuracy figure exists yet. Your numbers come from your runs.
- Pretrained ImageNet weights (they download on first use; the download was blocked in the test
  environment, so every test used `--no-pretrained`).
- GPU training and mixed precision (the code path is standard, but it never ran on a GPU).
- `dinov2_vits14` (E4) needs internet to fetch the model. RETFound is not included: its weights
  have to be requested and loaded separately.
- The Flutter files and the Colab notebook were written but not compiled or run.

Run `python smoke_test.py` on your own machine first. If it ends with `ALL CHECKS PASSED`, your setup is fine.

## Files

| File | What it does |
|---|---|
| `dr_common.py` | Preprocessing, duplicate hashing, datasets, models, calibration, metrics, Grad-CAM |
| `prepare_data.py` | Raw dataset to resized, de-duplicated, split dataset |
| `train.py` | Trains the grader. E1 to E4 are flags |
| `train_quality.py` | Trains the gradable/ungradable gate |
| `evaluate.py` | Frozen model on internal or external sets: sensitivity and specificity with 95% CI, QWK, calibration error, confusion matrix, grade 3/4 missed |
| `inference.py` | One image in, one result out (also a command line tool) |
| `server.py` | FastAPI service for the app |
| `smoke_test.py` | End-to-end check with fake images |
| `flutter_client/` | `dr_api.dart` (API client) and `main.dart` (demo screen) |
| `DR_Screening_Colab.ipynb` | Colab version of the steps below |

## Setup

PC: Python 3.10 or newer. Install PyTorch from pytorch.org first (pick the CUDA build for your GPU), then:

    pip install -r requirements.txt
    python smoke_test.py

Colab: open `DR_Screening_Colab.ipynb`, set the runtime to GPU. PyTorch is already installed there.

## Step by step

### 1. Prepare data

Do one dataset at a time. Each run writes `data/processed/<name>/` with the resized images, `labels.csv`,
`duplicates.csv` (open a few pairs and look before you trust it) and `skipped.csv`.
Duplicates are found with an image hash (at most `--dup-thresh` of 256 bits different, default 12).
Both eyes of one patient stay in the same split when the labels give a patient (`--patient-col`
or `--patient-regex`). APTOS has no patient IDs, so each image is its own group there. That is a
limitation to mention in your report.

APTOS 2019 (Kaggle `aptos2019-blindness-detection`, accept the rules first):

    python prepare_data.py --name aptos --images aptos/train_images --csv aptos/train.csv --id-col id_code --label-col diagnosis

EyePACS (Kaggle `diabetic-retinopathy-detection`; it is very large, and the plan's fallback of
skipping it is fine). Prepare it before APTOS, so APTOS can be checked against it:

    python prepare_data.py --name eyepacs --images eyepacs/train --csv eyepacs/trainLabels.csv --id-col image --label-col level --patient-regex "^(\d+)_"
    python prepare_data.py --name aptos ... --against data/processed/eyepacs

DDR (also gives real "ungradable" images; as far as I know its labels use 5 for those, so check your copy). Look at the layout of your copy, then something like:

    python prepare_data.py --name ddr --images ddr/images --csv ddr/DR_grading.txt --sep " " --no-header --id-col 0 --label-col 1 --ungradable-label 5 --against data/processed/aptos

External test sets (IDRiD, Messidor-2, mBRSET). These stay unseen until E5. `--external` puts every
image in one split, and `--against` removes anything that also appears in training:

    python prepare_data.py --name idrid --images ... --csv ... --id-col "Image name" --label-col "Retinopathy grade" --external --against data/processed/aptos data/processed/ddr

Column names differ between copies of these datasets, so read the CSV header and adjust `--id-col`
and `--label-col`. Messidor-2 needs the third-party grade file from the plan: use it as `--csv` and
write down which one you used. If a file lists ids with extensions (`abc.jpg`), that is fine.

### 2. Train (experiments from the plan)

    python train.py --data data/processed/aptos --arch efficientnet_b0 --head cls --aug light --out runs/e1   # E1
    python train.py --data data/processed/aptos --arch efficientnet_b3 --head cls --aug light --out runs/e2   # E2
    python train.py --data data/processed/aptos --arch efficientnet_b3 --head ord --aug heavy --out runs/e3   # E3
    python train.py --data data/processed/aptos --arch dinov2_vits14 --size 224 --head ord --aug heavy --out runs/e4   # E4

Train on several datasets by listing them: `--data data/processed/aptos data/processed/ddr`.
`--head cls` is a 5-class softmax with class weights. `--head ord` is the ordinal loss: four
"is the grade above k" outputs. To change one thing at a time between E1 and E3, run the two
changes separately (`--head ord --aug light`, then `--head cls --aug heavy`).
If the GPU runs out of memory, lower `--bs`.

At the end of each run, `train.py` fits temperature scaling on the **validation** split, picks the
referral threshold on the validation split (the highest one that still reaches `--target-sens`,
default 95%), freezes both inside `model.pt`, and only then reports the internal test split.
Results are in `runs/<name>/metrics.json`.

### 3. Quality gate

    python train_quality.py --data data/processed/ddr data/processed/aptos --out runs/quality

Without DDR it still trains, using only synthetic damage (blur, dark, bright, glare, eyelid, noise).
That is a stand-in. Test it on real bad photos before you rely on it.

### 4. Evaluate on unseen sets (E5)

    python evaluate.py --ckpt runs/e3/model.pt --data data/processed/idrid data/processed/messidor2 data/processed/mbrset --split external --quality-ckpt runs/quality/quality.pt

Nothing is tuned here. It prints sensitivity and specificity with 95% intervals, QWK, calibration
error (ECE of the referral probability), grade 3/4 cases missed, the change from the internal
result, and the share of images the quality gate rejects. Confusion matrices are saved as PNG.

### 5. Serve it

    # Windows cmd (use export on Linux, Mac and Colab)
    set DR_CKPT=runs/e3/model.pt
    set DR_QUALITY_CKPT=runs/quality/quality.pt
    uvicorn server:app --host 0.0.0.0 --port 8000

Open http://localhost:8000/docs to try it in the browser. For a real phone, find your PC's address
(`ipconfig`), use `http://<that address>:8000`, and allow port 8000 in the Windows firewall. On Colab, the notebook's
last cell opens a free Cloudflare tunnel and prints an https address.

## API

`POST /predict` with a multipart field `file`. If you set `DR_API_KEY`, send it as the `X-API-Key` header.

    {
      "gradable": true,
      "quality_score": 0.97,
      "grade": 2, "grade_name": "Moderate NPDR",
      "referable": true, "action": "Refer",
      "referral_score": 0.91, "referral_threshold": 0.35,
      "confidence": 0.72, "low_confidence": false,
      "grade_probs": [0.02, 0.07, 0.72, 0.15, 0.04],
      "heatmap_b64": "<base64 JPEG>",
      "message": "Heatmap shows the areas that raised the referral score.",
      "disclaimer": "Research prototype. Not a diagnosis. A clinician must confirm every result."
    }

If the quality gate rejects the image: `gradable` is false, the grade fields are null, and `message` says to retake it.
The grade and the referral flag can disagree, because the threshold is set for high sensitivity.
The `message` says so when they do. Always show both.

Review queue endpoints (`/screenings`, see the top of `server.py`) store each result in a local
SQLite file, list the ones waiting for review, and save the clinician's confirmed grade.
There are no user accounts or roles. The API key is one shared secret. Patient IDs must be anonymous codes.

## Not included

PDF report export (the Flutter `pdf` package can build one from the result), sign-in with separate
operator and clinician roles, macular edema, and on-device TFLite.

## Report checklist

- Say which datasets were used for training and which stayed unseen, and how duplicates were removed.
- Quote the external-set results with their 95% intervals, and the drop from the internal result.
- Report the grade 3/4 cases missed, and the quality gate's rejection rate.
- Say that the quality gate was trained with synthetic damage, if it was.
- Check dataset terms before sharing anything: the images and `data/` must never go in a public repository.
