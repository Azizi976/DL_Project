# מבנה הפרויקט: Campus Image-to-GPS Regression (עדכון 23.12)

```
DL_Project/
├── CLAUDE.md                         הוראות העבודה בפרויקט
├── PROJECT_LOG.md                    יומן: החלטות, מה נעשה, מה פתוח
├── BUILD_PLAN.md                     תוכנית הבנייה בשלבים
├── requirements.txt                  גרסאות הספריות
├── .gitignore                        מוציא מ-Git תמונות, תוצרים ומשקולות
├── extract_gps_metadata.py           בניית הדאטה והמטא-דאטה מה-EXIF
├── extract_metadata.py               סקריפט כללי לחילוץ מטא-דאטה מתמונות
│
├── md_stepguide/                     מסמכי משימות ותוצאות
│   ├── EXP1_RESULTS.md
│   ├── EXP1_KNN_AUDIT.md
│   ├── EXP1_NEXT_STEPS.md
│   ├── EXP2_RESULTS.md
│   └── LAWN_SUMMARY_HE.md            סיכום ניסויי המדשאה
│
├── src/
│   ├── dataset.py                    Dataset ועיבוד התמונה
│   ├── models.py                     CNN קטנה, ResNet18, KNN
│   ├── train.py                      לולאת האימון
│   ├── utils.py                      נתיבים, GPS למטרים, מדדים
│   ├── knn_audit.py                  ניתוח טעויות ה-KNN
│   ├── exp_followup_common.py        טעינה ומדדים משותפים
│   ├── exp2_dinov2.py                ניסוי 2: DINOv2 מול ResNet18
│   ├── exp2_figures.py               מפה והיסטוגרמה לניסוי 2
│   ├── exp3_angles.py                ניסוי 3: מספר הכיוונים (ResNet18)
│   ├── exp4_angles_dinov2.py         ניסוי 4: מספר הכיוונים (DINOv2)
│   ├── exp_followup_checks.py        בדיקות GPS ויציבות
│   ├── plot_positions.py             מפת מיקומים לפי שעה
│   └── plot_satellite.py             מפת כיסוי על צילום לוויין
│
├── notebooks/
│   ├── 01_data.ipynb                 הכנת הנתונים
│   └── 02_compare.ipynb              ניסוי 1: השוואת שיטות
│
├── splits/
│   └── מדשאה_v1.json                 חלוקת אימון (340) וולידציה (33)
│
├── raw/                              תמונות מקור (לא ב-Git, לא לשנות)
│   ├── מדשאה/                        427
│   ├── מרחב 26/                      193
│   ├── מרחב 32-34/                   301
│   └── מרחב המקסיקני/                302
│
├── dataset_root/                     הדאטה של ניסויים 1-4 (לא ב-Git)
│   ├── images/
│   └── metadata_full.csv
│
├── outputs/                          תוצרים (לא ב-Git)
│   ├── 01_data_executed.ipynb, 02_compare_executed.ipynb
│   ├── headings.csv                  כיווני צילום
│   ├── cache/images_224/             תמונות מוקטנות
│   ├── exp1_compare/                 cnn/, resnet18/, knn.pt, results.csv, figures/, knn_audit/
│   ├── exp2_dinov2/                  מאפיינים, מדדים, גרפים
│   ├── exp3_angles/
│   ├── exp4_angles_dinov2/
│   ├── all_areas_scan/               סריקה מההעלאה התקולה (לתיעוד)
│   ├── all_areas_scan_v2/            סריקה עדכנית של ארבעת האזורים (1223 תמונות)
│   └── satellite_tiles/              אריחי מפה שהורדו
│
├── photo_positions_by_time.png       מפה ראשונה (העלאה תקולה)
├── photo_positions_by_time_v2.png    מפה עדכנית
└── photo_coverage_satellite.png      כיסוי על צילום לוויין
```

לא מפורטים: `.git/`, `.venv/`, `__pycache__/`, `.github/modernize/` (קבצים של כלי חיצוני, לא חלק מהפרויקט).

## מה עדיין חסר להגשה
- `predict.py` עם `predict_gps`
- `README.md`
- דוח PDF באנגלית
- `gt.csv` (נוצר רק בזמן ההגשה)

## לתשומת לב
- `dataset_root/` כולל רק את תמונות המדשאה והוולידציה של הניסויים, לא את כל 1223 התמונות.
- ב-`raw/` אין כרגע תיקיית ולידציה.
- קובצי המשימות והתוצאות עברו ל-`md_stepguide/`. אזכורים ישנים שלהם (ב-`PROJECT_LOG.md` למשל) מתייחסים לתיקייה הראשית.


---

## Folder reorganisation (23.12), after this text was written
Files moved (see `docs/PROJECT_LAYOUT.md`): experiment scripts `src/exp*.py`, `src/knn_audit.py` -> `experiments/`; plot scripts -> `scripts/`; `src/exp_followup_common.py` -> `src/evaluation.py`; `extract_gps_metadata.py` -> `src/`; log, plan and result documents -> `docs/`; maps -> `outputs/maps/`.
Old commands `python src\<script>.py` are now `python experiments\<script>.py`.
