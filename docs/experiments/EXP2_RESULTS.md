# Experiments 2 and 3 on the lawn (23.12) [PRELIMINARY]

Task file: `EXP1_NEXT_STEPS.md`. Same split (`splits/מדשאה_v1.json`), same 33 validation photos, KNN k=1. Experiment 1 files were not changed. No training.
Reference reproduced: ResNet18, 340 photos, validation median 12.75 m.

## Run
    .venv\Scripts\python.exe src\exp2_dinov2.py          # outputs/exp2_dinov2/ (first run downloads DINOv2)
    .venv\Scripts\python.exe src\exp3_angles.py          # outputs/exp3_angles/
    .venv\Scripts\python.exe src\exp_followup_checks.py  # GPS flags, bootstrap, weak areas (needs the knn_audit run)

## 2. ResNet18 vs DINOv2 ViT-S/14 (frozen, no fine-tuning)
DINOv2: `torch.hub`, commit 7764ea0, CLS token, L2 normalised, input 224x294 (w x h; ResNet18 gets 224x299, same field of view).

| Method | Gallery | Median | Mean | p90 | ≤5 m | ≤10 m | ≤20 m | >30 m |
|---|---|---|---|---|---|---|---|---|
| ResNet18 | 340 | 12.8 | 19.2 | 41.9 | 5 (15%) | 11 (33%) | 22 (67%) | 7 |
| DINOv2 | 340 | 11.3 | 16.6 | 28.6 | 5 (15%) | 15 (45%) | 24 (73%) | 3 |

- The two largest errors: 74.2 -> 9.8 m (IMG_7697), 63.5 -> 6.4 m (IMG_7695).
- Per photo: 10 better, 12 worse, 11 unchanged. Worst new error: IMG_7694, 17.0 -> 66.3 m.
- Paired bootstrap (DINOv2 minus ResNet18, 95%): median -9.1..1.7 m, p90 -37..26 m, share within 10 m -3..27 points. All intervals include zero.

## 3. Directions per standing point (ResNet18, mean ± std over 10 repeats)
| Max per point | Photos | Median | Mean | p90 | ≤5 m | ≤10 m | ≤20 m | >30 m |
|---|---|---|---|---|---|---|---|---|
| 4 | 84 | 18.2 ± 2.8 | 24.0 ± 1.4 | 54.9 ± 7.4 | 3.8 (11%) | 9.9 (30%) | 17.8 (54%) | 9.9 |
| 8 | 168 | 13.1 ± 0.7 | 20.7 ± 1.9 | 46.8 ± 7.9 | 4.6 (14%) | 11.7 (36%) | 20.9 (63%) | 8.2 |
| 12 | 246 | 12.4 ± 0.2 | 19.4 ± 0.5 | 43.2 ± 2.2 | 5.1 (16%) | 12.0 (36%) | 21.9 (66%) | 7.7 |
| all | 340 | 12.8 | 19.2 | 41.9 | 5 (15%) | 11 (33%) | 22 (67%) | 7 |

3 of the 21 points had fewer than 12 photos. No training heading is missing.
The std only reflects which directions were picked. Moving the budget to new standing points was not tested, and DINOv2 was not tested here.

## GPS labels
No missing coordinates, no point farther than 60 m from the training centre. 26 training photos report accuracy > 10 m (`outputs/exp2_dinov2/gps_flags.csv`); nothing removed or changed.

## Recommendations (not yet approved by Tal)
1. Continue with DINOv2 by the fixed selection rule, as a preliminary choice; confirm on new validation photos. Ask the lecturer whether a pretrained model is allowed.
2. Next shoot: 8-12 directions per standing point (4 is clearly worse; more than 12 showed no gain here), and use the saved time for new standing points.
3. Weak area: the south edge, x about -31..+15 m, y about -36..-24 m from the centre (IMG_7704-7710; no training photo within 10 m; both models wrong). Also near IMG_7693 (east).
4. Add validation photos from the middle of the area, record an id per standing point, keep the original validation set separate.

These results apply to the lawn, daytime, one phone.


---

## Folder reorganisation (23.12), after this text was written
Files moved (see `docs/PROJECT_LAYOUT.md`): experiment scripts `src/exp*.py`, `src/knn_audit.py` -> `experiments/`; plot scripts -> `scripts/`; `src/exp_followup_common.py` -> `src/evaluation.py`; `extract_gps_metadata.py` -> `src/`; log, plan and result documents -> `docs/`; maps -> `outputs/maps/`.
Old commands `python src\<script>.py` are now `python experiments\<script>.py`.
