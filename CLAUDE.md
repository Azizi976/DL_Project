# DL_Project - הוראות עבודה

Course project: **Campus Image-to-GPS Regression** (Deep Learning course, BGU). A model gets one RGB image taken on campus and returns (lat, lon).
The user, Tal, writes Hebrew: **reply to Tal in Hebrew**. Code, comments in the repo, the report and the README are in English (the report must be English).

## First, always
1. Read `docs/PROJECT_LOG.md` (what was decided, what was done, what is open).
2. After every finished step, **append to `docs/PROJECT_LOG.md`**: what you did, what you decided, what is next. Keep "Tal's decisions" separate from "recommendations".
3. Do not change a decision of Tal without asking.

## Folder layout (see `docs/PROJECT_LAYOUT.md`)
`src/` shared code, `experiments/` one script per experiment, `scripts/` standalone tools, `docs/` log, plan and results, `outputs/` generated files (maps in `outputs/maps/`). Run scripts from the project root.

## Rules for any model/agent working in this folder
- Real data is only under `raw/` (one subfolder per area). `Demo_Photos/` is trial data: never train on it, never put it in `metadata_full.csv`.
- Never rename, move or delete the original photos in `raw/`. Outputs go to `dataset_root/`.
- Do not share photos or the dataset with other teams.
- Do not use AI to generate long report text (the course forbids it). Help with structure, code, checks, figures.
- Keep paths as arguments, pin versions in `requirements.txt`, make training resumable (checkpoints), so the same code runs on Colab and on the university cluster.
- Required deliverables (the PDF says deadline 12 January 2026, which is already past: **confirm the real date and PDF version with the lecturer**, do not assume): report PDF (English, up to 25 pages, ablation required), GitHub repo with README + requirements, `predict_gps(image: np.ndarray) -> np.ndarray` (input (H,W,3) RGB uint8; output shape (2,) float32 [lat, lon] absolute degrees), `gt.csv` (3 columns), data on a shared drive.

## The metadata script: `src/extract_gps_metadata.py`
Reads GPS from EXIF of phone photos (HEIC supported with `pillow-heif`) and builds the dataset.

    pip install pillow pillow-heif
    python src/extract_gps_metadata.py raw --out dataset_root --copy
    python src/extract_gps_metadata.py --out dataset_root --gt-only     # only at submission time

Options: `--max-error 10` (metres, flag threshold), `--drop-flagged`, `--exclude NAME`, `--gt`.

How it behaves (do not break these):
- `metadata_full.csv` is the working file. It has one row per scanned photo, including rejected ones (`status`, `has_gps`). It accumulates across runs; earlier rows are kept.
- `area` = name of the subfolder under `raw/`. High GPS error is **flagged** (`high_error_flag`, `error_level`: ok/high/unknown), not removed, unless `--drop-flagged`.
- Every photo gets a unique `image_name` = `<original stem>_<8 chars of SHA1>.jpg`, with `original_name` and `file_hash` kept. Same content twice is marked `duplicate image`.
- `--copy` saves upright full-resolution JPG (quality 95) in `dataset_root/images/`. Originals stay untouched.
- `gt.csv` has exactly 3 columns (image_name, latitude, longitude), no header, and is created only on request.
- `gps_h_error_m` is the phone's reported uncertainty radius, not a measured error. Android photos may lack it (then `unknown`).
- When training, join the flag to the labels by `image_name`. Validation = a **separate folder shot independently** under `raw/` (Tal, 22.12; now `Validation ניסוי 1`, lawn only), not a random split of the training photos. Training photos are still grouped by standing point (for KNN train error and the learning curve). The final test (photos by another person) is a third set, used by someone else, never by us.

## Photo requirements (from the project PDF)
4:3, no zoom, no portrait/special camera modes, chest-to-head height, no sky/ground/empty walls, 08:00-20:00, must work across phones and lighting. Weak-GPS spots (between buildings) should be explored and documented.

## How Tal wants the work done (decided 22.12)
- Follow the submission instructions exactly. Before building anything, summarise your understanding to Tal and wait for approval.
- The folders in `raw/` are **training/validation** photos. The final test is a separate set of independent photos taken by another person; keep it apart and never train or tune on it.
- Train two models on an identical dataset and choose between them on our own validation split.
- Work like the course practice sessions: a Python notebook (Jupyter/Colab), with reusable code in `.py` files.
- New photos exist for every area but may not be in `raw/` yet; check before assuming the data is complete.

## Models / networks
**Leading rule (Tal, 22.12): keep it SIMPLE and like the lectures/practice sessions.** Plain PyTorch, a few small files (`dataset.py`, `models.py`, `train.py`, `utils.py`), explicit training loop with Adam, no frameworks, config systems or abstract classes, no test suite (one `--check` mode in `predict.py`). Add something the course did not teach only if the task needs it, with a one-line comment why. If unsure, leave it out and tell Tal.

Decided (Tal): train **two models on an identical dataset and split** and choose on our own validation: (A) ResNet18 pretrained with a 2-output head, (B) a small CNN from scratch, baseline 0 = training centre, plus (C) KNN on frozen ResNet18 features. Stages 1-5 are a one-area case study; stage 6 expands; the independent test is opened once in stage 7.
Recommended defaults (not yet confirmed by Tal): 5-layer CNN, MSE loss (L1 only as an ablation), local metres with R = 6,371,000 and one shared centre, metrics include the share within 5/10/20 m, three main ablations (pretrained or not, MSE vs L1, learning curve). Details: **`docs/BUILD_PLAN.md`, follow it.**

Still open, do not assume: whether a pretrained model is allowed (ask the lecturer), the first area (parameter, default lawn), the submission date, who shoots the independent test photos, Colab vs cluster. Results on the 175 lawn photos are a pipeline check only.
