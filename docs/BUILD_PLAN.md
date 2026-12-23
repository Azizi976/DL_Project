# BUILD_PLAN.md - what Claude Code should build, stage by stage

You are Claude Code, opened in the `DL_Project` folder. Tal is the user (reply to Tal in Hebrew; code, comments, README in English).
**Read `CLAUDE.md` and `PROJECT_LOG.md` first.** Follow this file in order. Do not ask again about anything it already decides.

## 0. Leading rule: SIMPLE, like the lectures (Tal's request, 22.12)
Build the simplest thing that works, in the style of the course lectures and practice sessions (notebooks 3, 5, 6, 7: `nn.Module`, `nn.Conv2d`, `Dataset`/`DataLoader`, an explicit training loop with Adam, train/validation split, early stopping, pretrained ResNet18 features, KNN).
- Plain PyTorch + torchvision + numpy + pandas + matplotlib. **No** frameworks (Lightning, Hydra, timm...), config systems, abstract classes, registries, or a package-style code base.
- Few small files, short functions, readable top to bottom. A student should be able to explain every line in the presentation.
- Use something the course did not teach only if the task needs it (the split by standing point, the metre conversion, `predict_gps`, colour jitter). Say in one comment line why. Do not add features "just in case". If unsure whether something is overkill, leave it out and tell Tal.
- Every stage ends with a **STOP** for Tal. Do not start the next stage alone.

## 1. Working rules
- **Experiments:** write the hypothesis in `PROJECT_LOG.md` BEFORE the run, then result and conclusion (format in the log). Failed experiments are logged too.
- Current data is only the **175 lawn photos** (`מדשאה`, about 11 standing points). New photos exist but are not uploaded yet. Label every result "preliminary" until they are in.
- Do not touch `raw/` or use `Demo_Photos/`. Do not commit photos, `dataset_root/` or weights (`.gitignore`). `.git` and `.github` exist: check `git status`, never push without asking Tal.
- The independent test photos (taken by another person) are used **exactly once, at the end**. Never train, tune or choose a model on them.
- The report text is written by Tal's group, not by you. You may help with structure, figures, tables.
- Paths with `pathlib`, work on Windows and Colab; roots (`DL_DATA_ROOT`, `DL_OUTPUT_ROOT`) are two variables at the top of `utils.py`, scripts take paths as arguments. Save a checkpoint every epoch (Colab can disconnect). Fix seeds. `requirements.txt` from the packages actually used.

## 2. Decided vs recommended vs open
**Decided by Tal:** baseline 0 + two trained models + a KNN on identical data and split, chosen on our own validation; notebooks in the style of the practice sessions; train/val photos from `raw/`; independent test; metadata script; flagged high-error photos stay in; simplicity (section 0).
**Recommended by the coordinator (not yet confirmed by Tal, follow as default, log as recommendations):** 5-layer CNN (3 layers as optional ablation); one linear output layer; KNN with L2-normalised features; local metres with R = 6,371,000 and one shared centre; metrics include the share within 5/10/20 m; split by standing point.
**Open (parameters or TODO, tell Tal):** first area `AREA` (default `מדשאה`); whether a pretrained model is allowed (ask the lecturer; keep `pretrained=True/False` switchable); submission date (PDF says 12 Jan 2026, already past); who shoots the test photos; Colab vs cluster.

## 3. Repository (small)
```
DL_Project/
  extract_gps_metadata.py   exists, do not break
  notebooks/  01_data.ipynb  02_compare.ipynb  03_ablations.ipynb  04_final_test.ipynb
  src/  dataset.py  models.py  train.py  utils.py
  predict.py   demo.py   splits/   requirements.txt  README.md  .gitignore
  PROJECT_LOG.md  CLAUDE.md  BUILD_PLAN.md
```
- `utils.py`: roots, GPS<->metres, metrics, haversine, plots, the standing-point clustering and split, and the resized-image cache function (about 150 lines total; split into a second file only if it becomes unreadable).
- `dataset.py`: one `Dataset` class + transforms. `models.py`: the CNN and the ResNet18 (a few lines each); KNN is a short function (features, then nearest neighbours), not a class. `train.py`: one `train(model, ...)` loop shared by both models.
- No unit-test suite. Instead, `predict.py` has a `python predict.py --check` mode (about 15 lines) that runs `predict_gps` on a few photos and a random array and asserts type, shape `(2,)`, dtype float32, finite, in range; and a one-cell round-trip assert (lat/lon -> metres -> lat/lon) in notebook 01.

## 4. Notebook style (as the practice sessions, `resnet_viz_feature.ipynb`)
Short cells, each does one thing and shows a result. Section headers as comments `# ===== 1) Load data =====`. All tunable values in one cell `# ========= PARAMETERS (CHANGE THESE) ==========`. Lots of plots. First cell: Colab (mount Drive, clone repo, `pip install -r requirements.txt`) or local.

## 5. Data and labels
- Input: `metadata_full.csv` + `images/*.jpg` from the script; use rows with `status == "ok"` and `in_gt == True`. Flagged (`high_error_flag`) photos stay in. `gt.csv` is only for submission.
- Photos are about 4284x5712 (portrait 3:4). Make once a resized copy (short side about 224, aspect kept, so about 298x224 H x W) in `DL_CACHE_ROOT/images_224/` and train on it; in Colab copy it to the local disk first. `predict_gps` resizes the same way. If mixed orientations appear in notebook 01, stop and ask Tal.
- **Local metres** (needed because the output must be GPS but a network learns better from small numbers in equal units): centre `(lat0, lon0)` = mean of the **training** labels, one centre for all methods, saved next to the model. `x = R*cos(lat0)*radians(lon-lon0)`, `y = R*radians(lat-lat0)`, `R = 6_371_000` (same radius as the haversine metric). Targets are divided by the training std; `predict_gps` inverts both. The original GPS file is never changed.
- **UPDATE 22.12 (Tal): validation is a separate, independently shot folder** (`raw/Validation ניסוי 1`, lawn only). Train = the area folder, val = that folder, saved in `splits/<area>_v1.json`; training photos are clustered by standing point (average linkage, 7 m) only for KNN train error and the learning curve. The text below is the original plan, kept for history.
- **Split by standing point, never random** (neighbouring photos from one spot are near-duplicates and would leak): cluster by position (about 6 m, check on the map), split clusters about 70/30 with a fixed seed, at least 2 validation clusters, assert no cluster on both sides. Save once in `splits/<area>_v1.json` and reuse. New photos mean `v2`; old results are then not comparable.

## 6. Models (same data, split, input size, optimiser and epoch budget)
- **Baseline 0:** always predict the training centre. A model that does not beat it learned nothing.
- **A, ResNet18 pretrained** (ImageNet weights, as in practice 6): replace `fc` by `nn.Linear(512, 2)`, fine-tune the whole network with a small learning rate. Adam (lr about 1e-4).
- **B, small CNN from scratch:** 5 blocks `Conv2d(3x3)-BatchNorm-ReLU-MaxPool` (channels 32, 64, 128, 256, 256), global average pooling, `Linear(256, 2)`. Adam (lr about 1e-3).
- **C, KNN on frozen ResNet18 features** (practice 7): features = ResNet18 without `fc` (512 numbers per photo), L2-normalised; the prediction is the average of the metre positions of the `k` nearest training photos (`k` in 1, 3, 5, 10 chosen on validation). Measuring train error: remove the query's **whole standing point** from the neighbours. It can only return positions near training photos.
- **Loss:** MSE on the normalised targets (what lecture 8 derives for regression). **Training:** mini-batches (about 16-32), up to N epochs, keep the best epoch by validation median error (early stopping, as in practice 5), log train/validation loss and metre error per epoch to a CSV.
- **Augmentation:** light colour jitter (brightness/contrast) only, because phones and hours differ. **No horizontal flip** (a mirrored place does not exist). Switch it off/on as one parameter.
- **Metrics (`utils.py`), identical for all methods, in metres:** median, mean, 90th percentile, and the share within 5, 10, 20 m, for train and validation, plus the train-validation gap. About 5 m is roughly the GPS limit itself.
- **Plots:** loss curves, predicted vs true on a metre map (lines between them), error histogram, a few good and bad example photos. Model selection: validation median, one rule written in the log in advance.
- Research questions (basis for the hypotheses): B: is our data enough to learn from scratch, overfitting, where does it fail. A: how much does transfer learning help, does fine-tuning help, does it work on unseen places. C: does visual similarity mean geographic closeness, which `k`, does photo density matter.

## 7. predict.py (exactly as the PDF)
`def predict_gps(image: np.ndarray) -> np.ndarray`: input `(H, W, 3)` RGB uint8; output shape `(2,)`, float32, `[lat, lon]` absolute degrees. No input prompts, loads weights + centre/std (for KNN: saved features, positions, `k`) from a checkpoint path (argument or env variable), same preprocessing as training, runs on CPU.

## 8. Stages (STOP for Tal after each)
Stages 1-5 are the case study on one area; 6-8 are the main model.
1. **Scaffold:** folders, `utils.py` (roots, metres, metrics), `requirements.txt`, `.gitignore`. *Check:* imports work; metres round trip is exact.
2. **Data (notebook 01):** load metadata, map of photos, GPS error plot, orientation check, clusters, saved split, resized cache. *Check:* split file exists, no-leakage assert, counts printed.
3. **Models (notebook 02):** first check that the CNN can overfit 20 photos; then baseline 0, A, B, C on the same split. *Check:* comparison table + plots; hypothesis logged before the runs.
4. **predict.py** + `--check`. *Check:* passes on CPU.
5. **Ablations (notebook 03), one change at a time, hypothesis first. Four main ones:** (1) ResNet18 with vs without pretrained weights; (2) MSE vs L1; (3) learning curve on 25/50/100% of the training clusters; (4) training with vs without the brightness/contrast change (the project PDF, page 2, asks to explore augmentations). *Optional list, only if time and only if Tal asks:* frozen vs fine-tuned backbone, 3 vs 5 CNN layers, with/without flagged photos, KNN plain vs distance-weighted average, raw GPS vs local metres, few spots with many photos vs many spots with few (needs new photos). **STOP: choose the model with Tal.**
6. **Expansion:** pick the model by one rule written beforehand; check it on a second area (for example `מרחב 27`); if it holds, retrain on all areas with split `v2`. **STOP.**
7. **Final test (notebook 04):** only after model, preprocessing and settings are frozen and logged; the independent test is run once; report metres and the prediction-vs-truth map.
8. **Submission:** `README.md` (install from `git clone`, data layout, training, inference/evaluation, exact commands), `demo.py` (`--split train|val|test`, `--n`, `--test-dir`; calls `predict_gps`, prints error in metres per image and the median), final `requirements.txt`, `gt.csv` via `--gt-only`, data on a shared drive. The report and slides are written by the group.

## 9. Reading the results (put in the log)
High error also on train: model or training problem. Low on train, high on new places: too few places or overfitting. Good on new places but bad at another hour: not enough lighting variety. Compare with baseline 0 and KNN before calling anything good.
