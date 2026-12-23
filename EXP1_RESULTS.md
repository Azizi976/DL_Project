# Experiment 1: method comparison on the lawn (22.12) [PRELIMINARY]

Notebook: `notebooks/02_compare.ipynb` (executed copy: `outputs/02_compare_executed.ipynb`).
Outputs: `outputs/exp1_compare/` (`results.csv`, `cnn/`, `resnet18/`, `knn.pt`, `figures/`).
Hypothesis, decisions and the reasoning are in `PROJECT_LOG.md` (item 19, "Experiment 1").

## 1. Question
Which method predicts the position best on the separate validation set? Validation was shot at another hour. Is there a difference between validation photos taken near a training photo and photos taken farther away?

## 2. Data
| | Training | Validation |
|---|---|---|
| Folder (`raw/`) | `מדשאה` | `Validation ניסוי 1/Validation ניסוי 1` |
| Photos | 340 | 33 |
| Time (22.12.2026) | 10:59 - 11:17 | 15:01 - 15:06 |
| Phone | iPhone 15 Pro, 24 mm, portrait 4284x5712 | same |
| Reported GPS error (median) | 5.7 m (26 photos > 10 m, kept) | 3.7 m |
| Area covered | about 82 x 77 m | about 76 x 76 m |
| Standing points | 21 (average linkage, cut at 7 m; 9-21 photos each) | - |

- Split file: `splits/מדשאה_v1.json`. No photo is in both sets, checked by name and by file hash.
- Validation to the nearest training photo: median 4.9 m. 17 photos are within 5 m ("near") and 16 are farther ("far"). Max 24.3 m.
- Camera heading (`GPSImgDirection` from EXIF, `outputs/headings.csv`): each standing point covers almost the full 360° (about 17 photos). 22 of the 33 validation photos have a training photo within 10 m whose heading is within 30°.

## 3. Setup (identical for all methods)
- Input: resized photos, short side 224 (224x299), ImageNet normalisation.
- Targets: local metres around the training centre (31.261901, 34.804815), divided by one training std (23.1 m).
- Training (A and B): Adam, batch 32, up to 40 epochs, early stopping after 10 epochs without a better validation median, MSE loss, colour jitter (brightness/contrast 0.3), no flip, seed 0. lr: A 1e-4, B 1e-3.
- KNN (C): frozen ImageNet ResNet18 features (512), L2-normalised, cosine similarity. k is chosen on validation from {1, 3, 5, 10}. For the train error, the query's whole standing point is removed from the neighbours.
- Selection rule (fixed before the run): lowest validation median; if two methods are within 1 m, the lower validation p90.
- Hardware: RTX 3060 Laptop (6 GB), about 4 s per epoch. The whole notebook runs in a few minutes.

## 4. Results (error in metres)
| Method | Train median | Val median | Val mean | Val p90 | Val ≤5 m | Val ≤10 m | Val ≤20 m | Val near (median) | Val far (median) |
|---|---|---|---|---|---|---|---|---|---|
| 0: training centre | 33.6 | 36.3 | 34.7 | 41.8 | 0% | 0% | 9% | 37.0 | 36.2 |
| B: small CNN, from scratch | 23.9 | 24.8 | 29.5 | 53.8 | 0% | 3% | 30% | 23.6 | 25.7 |
| A: ResNet18, pretrained, fine-tuned | 3.5 | 21.3 | 23.3 | 40.1 | 3% | 9% | 42% | 18.0 | 26.8 |
| **C: KNN, k=1** | 15.9* | **12.8** | 19.2 | 41.9 | 15% | 33% | 67% | 12.1 | 16.3 |

\* KNN train error with the query's own standing point left out.

Train - validation gap (median): centre 2.7, CNN 0.9, ResNet18 17.7, KNN -3.1.

KNN by k:
| k | Train median | Val median | Val p90 |
|---|---|---|---|
| 1 | 15.9 | 12.8 | 41.9 |
| 3 | 16.2 | 18.2 | 41.3 |
| 5 | 16.9 | 20.4 | 38.0 |
| 10 | 18.9 | 20.8 | 43.6 |

Training runs:
- Sanity check: the CNN overfits 20 photos (median 0.03 m), so the pipeline works.
- CNN: the best epoch is 5 (val 24.8 m), early stop at epoch 15. Val jumps between 25 and 44 m while train falls from 26 to 12 m.
- ResNet18: the best epoch is 10 (val 21.3 m), early stop at epoch 20. Train falls to about 4-5 m while val stays at 21-25 m from epoch 1 onward.

## 5. Figures
- Learning curves: `outputs/exp1_compare/figures/learning_curves.png`
- Validation map, predicted vs true: `outputs/exp1_compare/figures/val_map_pred_vs_true.png`
- Validation error histograms: `outputs/exp1_compare/figures/val_error_hist.png`
- KNN, 4 best and 4 worst validation photos: `outputs/exp1_compare/figures/knn_best_worst_val.png`
- One training batch: `outputs/exp1_compare/figures/batch_examples.png`

(`outputs/` is not in git, because the figures contain photos.)

## 6. Observations
- The predictions of ResNet18 and the CNN shrink towards the centre of the area. MSE pulls towards the mean when the model is unsure.
- KNN always returns the position of a training photo. When it is right it is within 1-5 m; when it is wrong it is off by tens of metres (up to 74 m).
- ResNet18 memorises the training photos (3.5 m) but does not generalise to the other hour and the slightly different positions (21.3 m).
- The CNN from scratch barely learned: 23.9 m even on the training photos in eval mode.
- Near validation photos are better than far ones for every method, but even near photos are 12-18 m off. Most validation views are covered by training views (see the headings in section 2), so lack of coverage alone does not explain the error.

## 7. Comparison with the hypothesis
| Method | Expected (val median) | Got |
|---|---|---|
| 0: centre | about 30 m | 36.3 m |
| B: CNN | 10-15 m, overfitting | 24.8 m, almost no learning |
| A: ResNet18 | best, 5-8 m | 21.3 m, strong overfitting |
| C: KNN | good near, bad far | best overall (12.8 m), near 12.1 / far 16.3 |

## 8. Status
- By the selection rule, KNN (k=1) is chosen at this point. This is preliminary: there are only 33 validation photos, and p90 is about 40 m for every method.
- Nothing was changed after seeing the results.
- Open options for Tal (none started):
  1. Stage 4: `predict.py` + `--check` (next in the plan).
  2. Ablation MSE vs L1 (planned).
  3. Learning curve on 25/50/100% of the standing points (planned).
  4. More training photos: more standing points (walk and shoot every 2-3 m), at different hours.
