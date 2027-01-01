# DL_Project - לוג עבודה

> קובץ זה מתעד מה נעשה ומה הבא. מי שעובד בתיקייה (כולל Claude Code): קרא אותו קודם, והוסף שורה בסוף כל שלב.
> הפרדה חשובה: **החלטות של טל** הן סופיות. **המלצות** הן רק הצעות עד שטל מאשר.

## רקע
- קורס: מערכות עתירות ביצועים / למידה עמוקה (תיקיית הקורס ב-OneDrive: `...\LImudim_At_Docs\סמסטר ה\עמוקה`).
- פרויקט 4: **Campus Image-to-GPS Regression** - רשת שמקבלת תמונה אחת מהקמפוס ומחזירה (lat, lon).
- קבוצה של 3-4 סטודנטים. הגשה והצגה: ה-PDF כותב **12 בינואר 2026**, תאריך שכבר עבר. **לברר עם המרצה** את המועד האמיתי ואם ה-PDF הוא של השנה הנוכחית. עד אז כל אזכור של 12 בינואר כאן הוא לא מאושר.
- ציון: ביצועים על מבחן סמוי 30%, דוח 20%, מקוריות 15%, מאמץ 15%, שחזוריות 10%, מצגת 10%.
- בונוס למי שמגיע לדיוק טוב עם פחות תמונות. 5 מטר נחשב תוצאה מושלמת.

## דרישות הגשה (מתוך Final Instructions.pdf)
- דוח PDF באנגלית, עד 25 עמודים, בסגנון מאמר. ablation חובה. סעיף "What did not work" רצוי.
- ריפו GitHub: קוד, `requirements.txt`, `README.md` (התקנה, אימון, הרצת inference/הערכה, דמו על train/val/test).
- הדאטה חייב להיות בדרייב משותף. מבנה: `dataset_root/images/` ו-`gt.csv` עם 3 עמודות: `image_name.png/.jpg`, lat, lon. שורה לכל תמונה.
- פונקציית הערכה: `predict_gps(image: np.ndarray) -> np.ndarray`. קלט (H,W,3) RGB uint8; פלט צורה (2,) float32: [lat, lon] מוחלטים (לא מטרים).
- מצגת 7-10 דקות. אתר github.io אופציונלי. אין להשתמש ב-ChatGPT ליצירת טקסט ארוך לדוח.

## דרישות צילום (מתוך ה-PDF של הפרויקט)
4:3, בלי זום, בלי פורטרט/מצבים מיוחדים, גובה חזה-ראש, בלי שמיים/ריצפה/קיר ריק. שעות 08:00-20:00. חוסן בין טלפונים ובין תאורות. אסור לשתף תמונות בין קבוצות. מתועדים: אזורים מתחת לבניינים (GPS חלש).

## סביבת העבודה
- תיקיית הפרויקט: `C:\Users\Talaz\.vscode\Projects\DL_Project` (נפתחת ב-VS Code).
- `raw\` - תמונות אמיתיות, תיקיית משנה לכל אזור: `מרחב המקסיקני`, `מרחב 34-32`, `מרחב 27`, `מדשאה` (שמות זהים לתיקיות המשותפות של חבר הקבוצה).
- `Demo_Photos\` - תמונות ניסיון בלבד. **לא** חלק מהדאטה האמיתי (לא להריץ עליהן, או `--exclude Demo_Photos`).
- קבצים ישנים שאפשר למחוק (לא נמחקו כי לא היתה הרשאה): `extract_metadata.py`, `demo_dataset\`.

## החלטות של טל
- **(22.12) תמונות חדשות:** צולמו תמונות חדשות בכל אחד מהאזורים, אך **טרם הועלו** ל-`raw\`. מה שיש כרגע ב-`raw\` (מדשאה, 175 תמונות) הוא רק חלק מהסט.
- **(22.12) תפקיד התמונות:** תמונות התיקיות ב-`raw\` הן **תמונות אימון** (אימון + ולידציה שלנו). **הטסט המרכזי** יהיה תמונות בלתי תלויות שאדם אחר צילם, כדי למדוד את הדיוק האמיתי של המודל.
- **(22.12) שני מודלים:** מאמנים שני מודלים על דאטה-סט זהה ובוחרים ביניהם לפי הוולידציה שלנו (אילו מודלים, ראה "הצעות": CNN קטנה מול ResNet18 מאומנת מראש - טרם אושר).
- **(22.12) מחברת:** העבודה תתבצע במחברת פייתון כמו בתרגולים של הקורס (Jupyter / Colab).
- **(22.12) מבנה ומודלים:** טל אישר את מבנה הריפו (מחברות 01-04 + `src/` + `predict.py`) ואת שני המודלים (ResNet18 מאומנת מראש עם ראש רגרסיה, CNN קטנה מאפס, על דאטה וחלוקה זהים). פירוט מלא ב-`BUILD_PLAN.md`. הבנייה עצמה תיעשה ב-Claude Code במחשב של טל, בשלבים עם עצירה לבדיקה אחרי כל שלב.
- **(22.12) KNN ושלב הרחבה:** טל אישר להוסיף להשוואה KNN על פיצ'רים קפואים של ResNet18 (בלי אימון, k נבחר על הוולידציה), ושלב הרחבה מפורש לפני ההערכה הסופית: בחירת מודל במקרה הבוחן, בדיקה על אזור שני, אימון על כל השטח, ורק אז פותחים את הטסט הבלתי תלוי פעם אחת. שלבים 1-5 הם מקרה הבוחן, 6 הרחבה, 7 הערכה סופית, 8 הגשה.
- **(22.12) הצמדות להוראות:** להיצמד להוראות ההגשה אחד לאחד. טל מאשר כל שלב לפני שמתקדמים: קודם מסכמים מה הבנו, ורק אחרי אישור נבנה.
- המטא-דאטה = GPS מתוך EXIF של תמונות הטלפון.
- אזור נקבע לפי שם תיקיית המשנה של התמונה.
- תמונות עם שגיאת GPS גבוהה **מסומנות בדגל ולא מוצאות** מהנתונים (`high_error_flag`).
- `metadata_full.csv` הוא קובץ העבודה; כל תמונה שנסרקה מופיעה בו, גם נפסלות, עם `status` ו-`has_gps`.
- `gt.csv` נוצר רק בעת ההגשה (`--gt-only`).
- לכל תמונה מזהה ייחודי (שם + hash). ההעתקה ל-`images/` ב-JPG זקוף.
- תמונות הניסיון לא נכנסות לדאטה האמיתי.
- **גישת עבודה (22.12):** מתחילים ממקרה בוחן על תת-אזור קטן ולא על כל השטח. מבררים שם איזה מודל עובד הכי טוב ומתקדמים משם. את תהליך החשיבה מתעדים בלוג, כי צריך להציג אותו. בונים מודל ראשוני (CNN) כדי לענות על שתי שאלות נפרדות: האם CNN רשת טובה למשימה, והאם הצילום היה טוב.
- **(22.12) ולידציה:** תמונות הוולידציה צולמו בנפרד, בלי קשר לתמונות האימון, ונמצאות בתיקייה משלהן ב-`raw\` (`Validation ניסוי 1`, תיקייה לכל אזור; כרגע רק למדשאה). אימון = תיקיית האזור, ולידציה = התיקייה הזו; לא מחלקים בעצמנו. הטסט השלישי (אדם אחר) לא קשור אלינו: הוא לבדיקת המודל על ידי אדם אחר.
- **(22.12) אושר:** שינוי מחברת 01 בהתאם; אשכולות נקודות עמידה נשארים רק לתמונות האימון (לשגיאת אימון של KNN ולעקומת הלמידה).

## המלצות שטרם אושרו
- Colab חינמי מספיק לכ-2,000 תמונות; הקלאסטר של האוניברסיטה כגיבוי. הקוד ייכתב שירוץ בשניהם: קבצי .py בריפו, נתיבים כארגומנטים, requirements נעוצים, checkpoints שאפשר להמשיך מהם. (טל נוטה להתחיל בקולאב ואולי לעבור לקלאסטר; לא אושר סופית.)
- סף שגיאת GPS של 10 מטר (ברירת מחדל בסקריפט, ניתן לשינוי).
- חלוקה לאימון/ולידציה **לפי נקודת עמידה** ולא אקראית.
- לבחון: רגרסיה במטרים מקומיים, L1/Huber, backbone מאומן מראש, סיווג על רשת תאים, KNN על embeddings, אוגמנטציות תאורה, בלי היפוך אופקי.

## הצעות לתהליך (טרם אושרו על ידי טל)
> ההצעות הבאות הן של הקואורדינטור. טל טרם אישר: אזור, מודלים, שלבים, ופורמט הרשומה.

**אזור לדוגמה:** המדשאה (175 תמונות עם GPS טוב, כ-50x50 מ', ניסויים מהירים). "מרחב 26" שטל הזכיר לא קיים בתיקיות (יש 27, 34-32, מקסיקני, מדשאה); לא ברור אם התכוון ל-27.

**שתי שאלות שצריך להפריד:**
- האם CNN טובה? אותן תמונות, כמה מודלים.
- האם צילמנו טוב? אותו מודל, כמה הרכבים של תמונות.
אם נריץ ניסוי אחד בלבד, שגיאה גבוהה לא תגיד אם המודל חלש או שהצילום גרוע.

**מודלים לבדיקה (מתוך חומר הקורס):**
| # | מודל | מקור בקורס | מה נלמד |
|---|---|---|---|
| 0 | ניחוש קבוע: מרכז האזור | - | רף תחתון; מודל שלא מנצח אותו לא למד |
| 1 | CNN קטנה מאפס, 4-5 שכבות | שיעור 10, תרגולים 5-6 | האם CNN פשוטה מספיקה |
| 2 | ResNet18 מאומנת מראש + ראש רגרסיה | שיעור 11, תרגול 6 | כמה תורם ידע מוקדם |
| 3 | KNN על פיצ'רים של ResNet18 | תרגולים 6-7 | האם התמונות מובחנות מספיק, בלי אימון |
ViT/STN: להמשך. השערה (לא מאומתת): מודל 1 ישנן וייכשל בנקודות חדשות, מודל 2 ינצח.

**שלבים מוצעים:**
0. לקבע סט בדיקה מנקודות חדשות (30-40 תמונות, שעה אחרת) ומדד: שגיאה חציונית במטרים + אחוזון 90. לא משנים באמצע.
1. איזה מודל: 0 עד 3 על אותן תמונות; ממשיכים עם שני הטובים.
2. איזה דאטה: מודל מוביל על הצילום הקיים (11 נקודות) מול צילום מפוזר באותה כמות תמונות; עקומת למידה על 25/50/100% מהנקודות.
3. מה משפר: שינוי אחד בכל פעם (L2 מול L1, אוגמנטציות תאורה, גודל תמונה).
4. האם מחזיק: בדיקה על אזור שני (למשל 27), ורק אז אימון על כל השטח.
צילום נדרש להתחלה: כ-60 נקודות x 3 כיוונים לאימון + כ-15 נקודות אחרות לבדיקה, עדיף בשעה שונה.

**איך קוראים תוצאה:** שגיאה גבוהה גם באימון = בעיית מודל/אימון; נמוכה באימון וגבוהה בנקודות חדשות = כיסוי חסר או אוברפיטינג; טובה בנקודות חדשות וגרועה בשעה אחרת = חסר גיוון תאורה. כ-5 מ' הוא בערך הגבול (דיוק ה-GPS עצמו).

**שאלות פתוחות:** האם מותר מודל מאומן מראש (ה-PDF לא מציין; כדאי לשאול את המרצה); מתי ובאיזה טלפון אפשר לצלם סט בדיקה.

### פורמט רשומת ניסוי (לשימוש מרגע שמתחילים להריץ)
```
### ניסוי N - שם קצר (תאריך)
- שאלה: מה רצינו לדעת
- השערה (לפני ההרצה): מה חשבנו שיקרה ולמה
- מה שינינו: דבר אחד בלבד
- תוצאה: שגיאה באימון ובבדיקה (חציון, p90, במטרים) + מפה חיזוי מול אמת
- מסקנה והחלטה: מה למדנו, מה הצעד הבא
```
ניסוי שנכשל נרשם גם הוא (נכנס לסעיף "What Did Not Work" בדוח).

## מה נעשה (בסדר כרונולוגי)
1. 22.12: נוצרה `DL_Project`. נקראו שני ה-PDF. הוגדר שה"מטא-דאטה" הוא GPS מה-EXIF.
2. נכתב `extract_gps_metadata.py` (ראה למטה). נבדק על תמונות HEIC מ-iPhone 15 Pro.
3. תמונות ניסיון ראשונות (10) יצאו בלי GPS: מיקום כבוי בצילום או נמחק בהעברה. תוקן בתמונות הבאות.
4. נוספו לסקריפט: אזור לפי תיקייה, רמת שגיאה ודגל, סטטוס פסילה, הצטברות בין הרצות, מזהה ייחודי, המרה ל-JPG, `--gt` / `--gt-only`.
5. נוצרה `raw\` עם ארבע תיקיות אזור.
6. נבדקו 176 תמונות מ"מדשאה": 175 תקינות, אחת כפולה (`IMG_7192(1)` = `IMG_7192`), שגיאת GPS 2.3-8.1 מ' (חציון 5). **ציון איכות 68/100.**
   - חולשות: כל הצילום ב-10.5 דקות בצהריים; ~11 נקודות עמידה בלבד (16-21 תמונות כל אחת, מרווח 12-15 מ'); מכשיר אחד; הרבה דשא בפריים.
   - 7340 ו-7341 הכי פחות חדות (הילת שמש); הומלץ להוציא. **טל טרם החליט.**
7. הסקריפט **טרם הורץ על המחשב של טל**; `dataset_root` עדיין לא קיים אצלו. (ההרצות נעשו בסביבת הענן.)
8. נוצרו `PROJECT_LOG.md` ו-`CLAUDE.md` (חלק הרשתות ב-CLAUDE.md נשאר "לא הוחלט").
9. 22.12: סיעור מוחין על מקרה בוחן. נסקרו שיעורי CNN/ResNet/STN/Transformers והתרגולים; נוספו "הצעות לתהליך" (למעלה). לא נבנה קוד.
10. 22.12: עודכנו הלוג ו-CLAUDE.md: תאריך ההגשה סומן 'לברר עם המרצה', ונרשמו החלטות טל (תמונות חדשות טרם הועלו, raw = אימון/ולידציה, טסט עצמאי מאדם אחר, שני מודלים על דאטה זהה, מחברת פייתון, אישור לפני כל שלב).
11. 22.12: נכתב `BUILD_PLAN.md` (תוכנית בנייה ל-Claude Code, בשלבים). `CLAUDE.md` עודכן: שני המודלים הוחלטו; אזור, מודל מאומן מראש, תאריך, מי מצלם טסט ו-Colab/קלאסטר נשארו פתוחים.
12. 22.12: עודכן `BUILD_PLAN.md` ו-`CLAUDE.md`: נוסף KNN (שיטה C) ושלב הרחבה (שלב 6). ViT מאומן מראש נרשם כרעיון אופציונלי בלבד, לא מאושר.
13. 22.12: תוקן `BUILD_PLAN.md` אחרי השוואה למבנה שהוצע: KNN מופיע גם בתיאור מחברת 02; נוסף `prepare_images.py` (עותק מוקטן חד-פעמי, צלע קצרה ~512, במטמון נפרד; ב-Colab מועתק לדיסק המקומי); נוסף `demo.py` (הדמו שה-PDF דורש על תמונות אימון, ולידציה וטסט) למבנה ולשלב ההגשה.
14. 22.12: טל שלח שתי הצעות ממודל אחר (ניסוי שלושת המודלים, והמרת קואורדינטות למטרים מקומיים). `BUILD_PLAN.md` עודכן לפי המלצות הקואורדינטור (**לא החלטות של טל, טרם אושרו**): CNN של 5 שכבות (3 כ-ablation), הפסד L1 (MSE כ-ablation), ראש לינארי אחד עם dropout 0.2, ב-KNN נרמול L2 וממוצע רגיל מול משוקלל, והוצאת כל נקודת העמידה של השאילתה בבדיקת train, ResNet18 בלי משקולות מאומנות כ-ablation, אחוז תחזיות בטווח 5/10/20 מ', נוסחת כדור עם R=6,371,000, מרכז אחד משותף לכל השיטות ששמור ליד המודל, ו-raw GPS מול מטרים מקומיים כ-ablation. נשמרו: נרמול היעדים לפי סטיית התקן של האימון, וחלוקה לפי נקודת עמידה. סדר ה-ablations: משקולות מאומנות, L1 מול MSE ועקומת למידה קודם. לא נבנה עדיין קוד (נבדק: אין notebooks/src/tests).
15. 22.12: טל ביקש פשטות, בלי אוברקיל ולפי ההרצאות. `BUILD_PLAN.md` נכתב מחדש: כלל מוביל של פשטות, 4 קבצי src (dataset, models, train, utils), KNN כפונקציה קצרה, בלי חבילת בדיקות (רק `predict.py --check`), 3 ablations עיקריים (משקולות מאומנות, MSE מול L1, עקומת למידה) והשאר רשימה אופציונלית, בלי ViT, בלי AdamW/dropout/שלבי הקפאה. ברירת מחדל של ההפסד חזרה ל-MSE (כמו בהרצאה 8), L1 כ-ablation. נשמרו: חלוקה לפי נקודת עמידה, מטרים מקומיים, מבחן עצמאי פעם אחת, predict_gps, demo, README, requirements. נבדק מול שקפי הקורס (תרגול 3,5,6,7, הרצאות 8,9,11); הרצאות 10 ו-13 לא נבדקו.

16. 22.12: **שלב 1 (שלד) של BUILD_PLAN נבנה.** תיקיות `src/`, `notebooks/`, `splits/` (שתי האחרונות ריקות, עם `.gitkeep`). `src/utils.py`: שלושה נתיבי שורש (`DL_DATA_ROOT`, `DL_OUTPUT_ROOT`, `DL_CACHE_ROOT`, ניתנים לשינוי במשתנה סביבה ל-Colab), `gps_to_metres` / `metres_to_gps` (R=6,371,000, מרכז lat0/lon0 כפרמטר), `haversine`, `metrics` (חציון, ממוצע, p90, אחוז בתוך 5/10/20 מ'). `requirements.txt`, `.gitignore` (raw, Demo_Photos, dataset_root, outputs, משקולות, `__pycache__`).
    - בדיקה: הייבוא עובד; הלוך-חזור מעלות→מטרים→מעלות על 1,000 נקודות בטווח ±200 מ' נותן שגיאה 0.0 מעלות; המרחק במטרים המקומיים שונה מ-haversine בפחות מ-1.3 מ"מ; `metrics` נותן 0 על חיזוי מושלם.
    - לא נעשה (שלבים הבאים, לפי התוכנית): פונקציות הגרפים, האשכולות והחלוקה, והמטמון המוקטן ב-`utils.py` (שלב 2); `dataset.py`, `models.py`, `train.py` (שלב 3).
    - לטל לדעת: torch, torchvision ו-pillow-heif **לא מותקנים** במחשב (Python 3.12.10), לכן ב-`requirements.txt` הם עדיין בלי גרסה; ננעץ אותם בהתקנה הראשונה. `__pycache__/` כבר במעקב של git, ו-`.gitignore` לא מוציא קבצים שכבר במעקב (צריך `git rm --cached`, לא בוצע בלי אישור). תיקיית `raw\` במחשב **ריקה** כרגע, כך שגם 175 תמונות המדשאה עדיין לא כאן. לא בוצע commit.
17. 22.12: **שלב 2 (מחברת 01) נבנה, אבל עדיין לא רץ על תמונות אמיתיות.** טל ביקש להמשיך בינתיים ולהעלות את התמונות אחר כך.
    - `notebooks/01_data.ipynb`: תא Colab/מקומי, תא PARAMETERS, טעינת `metadata_full.csv` (status ok + in_gt, לפי `AREA`), בדיקת כיוון ומידות (עוצרת עם הודעה אם יש כיוונים מעורבים), היסטוגרמת שגיאת GPS, המרה למטרים עם assert הלוך-חזור, מפת תמונות, אשכולות נקודות עמידה + מפה, חלוקה 70/30 לפי אשכולות שנשמרת פעם אחת ב-`splits/<area>_v1.json` (בהרצה הבאה נטענת ולא נוצרת מחדש) עם asserts של אי-דליפה, מפת train/val, מטמון מוקטן (צלע קצרה 224) ותמונה אחת מכל נקודה.
    - `utils.py` קיבל: `cluster_points`, `split_clusters`, `resize_short_side` (תשמש גם את `predict_gps`), `make_resized_cache`.
    - **שינוי מהתוכנית (המלצה, טרם אושר):** התוכנית אמרה "אשכול לפי מיקום, כ-6 מ'". השיטה החמדנית הראשונה שכתבתי פיצלה נקודת עמידה (תמונה בודדת באשכול משלה), וזו דליפה. בדיקה על נתונים מזויפים (11 נקודות × 16 תמונות, 20 חזרות): כשרעש ה-GPS בתוך נקודה הוא 1.5 מ' והמרווח 13 מ', השיטה החמדנית פיצלה בממוצע 1.65 נקודות, ו-average linkage עם סף 8 מ' (scipy, שתי שורות) פיצלה 0. לכן עברנו ל-average linkage עם סף 8 מ' ונוסף `scipy` ל-requirements. **סיכון:** כשהרעש בתוך נקודה הוא 3 מ', אף שיטה שמבוססת רק על מיקום לא מפרידה נקודות במרחק 10-13 מ'. אם זה יקרה בדאטה האמיתי, החלופה היא קיבוץ לפי זמן הצילום (`datetime`). זה לא נבנה; נחליט כשנראה את המפה.
    - בדיקה: המחברת הורצה מתחילתה ועד סופה פעמיים על דאטה מזויף בתיקייה זמנית (176 תמונות, 11 נקודות): נמצאו 11 אשכולות, train 128 תמונות / 8 נקודות, val 48 / 3, ה-asserts עברו, בהרצה השנייה החלוקה נטענה והמטמון לא נבנה מחדש. קובץ החלוקה המזויף נמחק; `splits/` ריקה.
    - כשהתמונות יעלו: `python extract_gps_metadata.py raw --out dataset_root --copy --exclude Demo_Photos`, להריץ את המחברת, להסתכל על מפת האשכולות ולבדוק שכל נקודה בצבע אחד. רק אז שלב 2 גמור. את `splits/*.json` צריך להכניס ל-git (מכיל רק שמות תמונות), כדי ש-Colab יקבל אותה חלוקה.
    - ב-Colab: כתובת הדרייב בתא הראשון היא TODO, וה-clone עובד רק אם הריפו ציבורי (או עם token).
18. 22.12: **שלב 2 הושלם על התמונות האמיתיות.** טל העלה ל-`raw\`: `מדשאה` (340 HEIC; קודם נרשמו 175, אז התמונות החדשות של המדשאה כבר בפנים) ו-`Validation ניסוי 1\Validation ניסוי 1` (33 HEIC). הותקן `pillow-heif==1.9.0` (נוסף ל-requirements). הורץ `python extract_gps_metadata.py raw --out dataset_root --copy`: 373 נסרקו, כולן עם GPS, אין כפולות, 26 עם שגיאה גבוהה (כולן באימון, נשארות). הסקריפט לא שונה; `area` של הוולידציה הוא `Validation ניסוי 1/Validation ניסוי 1`.
    - המחברת שונתה לפי החלטת טל: אימון = `מדשאה`, ולידציה = תיקיית הוולידציה (שני פרמטרים). נוספו: מפה של אימון+ולידציה, מרחק מכל תמונת ולידציה לתמונת האימון הקרובה, בדיקה שאין אותו תוכן (hash) בשני הצדדים, ותמונות ולידציה קרובות/רחוקות. `split_clusters` נמחק מ-`utils.py` (לא בשימוש).
    - נתונים: כל התמונות לאורך 4284x5712, iPhone 15 Pro, 24 מ"מ (בלי זום). אימון צולם 10:59-11:17, ולידציה 15:01-15:06 (תאורה שונה, צללים ארוכים). שגיאת GPS מדווחת: חציון 5.7 מ' באימון, 3.7 מ' בוולידציה. שטח כ-80x77 מ'.
    - **ממצא:** חציון המרחק מתמונת ולידציה לתמונת האימון הקרובה הוא 4.9 מ' (52% בתוך 5 מ', 27% מעל 10 מ', מקסימום 24 מ'). כלומר רוב הוולידציה בודקת בעיקר שעה ותאורה אחרות ליד מקומות מוכרים, ורק כרבע ממנה בודק מקומות חדשים. כדאי לדווח שגיאה גם בנפרד לשתי הקבוצות האלה (בשלב 3).
    - נקודות עמידה באימון: הפיזור בתוך נקודה כמטר (ה-GPS יציב). בסף 8 מ' שתי נקודות התאחדו (38 תמונות); בסף 5-6 מ' נוצר אשכול של תמונה אחת; **נבחר 7 מ': 21 נקודות, 9-21 תמונות בכל אחת** (המלצה, טרם אושר; משמש רק ל-KNN ולעקומת הלמידה).
    - פלט: `splits/מדשאה_v1.json` (340 אימון, 33 ולידציה, נקודת עמידה לכל תמונת אימון), מטמון מוקטן `outputs/cache/images_224/` (373 תמונות, 224x299), עותק מורץ של המחברת `outputs/01_data_executed.ipynb` (ב-gitignore כי יש בו תמונות). המחברת בריפו בלי פלטים.
    - עודכנו `CLAUDE.md` ו-`BUILD_PLAN.md` (סעיף 5) לגבי הוולידציה הנפרדת. לא בוצע commit.
    - הבא: שלב 3 (מחברת 02, מודלים). תוצאות על המדשאה הן מקדימות.
19. 22.12: ב-`BUILD_PLAN.md` נוסף ablation עיקרי רביעי: אימון עם ושבלי שינוי בהירות/ניגודיות (ה-PDF של הפרויקט, עמ' 2, מבקש לחקור augmentations). הוצא מהרשימה האופציונלית. (המלצת הקואורדינטור.)
19. 22.12: טל אישר את סף 7 מ' לנקודות העמידה ואת המעבר לשלב 3. נוצרה סביבה וירטואלית `.venv` בתיקיית הפרויקט (ב-Python הראשי, מה-Microsoft Store, התקנת torch נכשלה בגלל נתיבים ארוכים ב-Windows; השאריות נמחקו). הותקנו torch 2.14.1+cu126 ו-torchvision 0.29.1; המחשב של טל: RTX 3060 Laptop, 6GB, האימון רץ מקומית על GPU. pillow ננעץ ל-13.0.0 (התקנת pillow-heif שדרגה אותו). נכתבו `src/dataset.py`, `src/models.py`, `src/train.py` ו-`notebooks/02_compare.ipynb`.

### ניסוי 1 - השוואת שיטות על המדשאה (22.12) - תוצאות מקדימות
- שאלה: איזו שיטה מנבאת הכי טוב מיקום על הוולידציה הנפרדת (שעה אחרת), ומה ההבדל בין תמונות ולידציה ליד נקודות אימון לבין תמונות רחוקות.
- הגדרות: חלוקה `מדשאה_v1` (340 אימון / 33 ולידציה), תמונות 224x299, batch 32, Adam, עד 40 epochs, early stopping אחרי 10 בלי שיפור (לפי חציון ולידציה), MSE על מטרים מנורמלים, color jitter (בהירות/ניגודיות 0.3), lr: ResNet18 1e-4, CNN 1e-3. KNN: k מתוך 1/3/5/10 לפי הוולידציה. seed 0.
- **כלל הבחירה (נקבע לפני ההרצה):** השיטה עם השגיאה החציונית הנמוכה ביותר על הוולידציה; אם שתיים בטווח 1 מ' זו מזו, זו עם אחוזון 90 נמוך יותר.
- השערה (של Claude, לפני ההרצה): (0) מרכז: חציון כ-30 מ' (השטח 80x77 מ'). (B) CNN מאפס: אוברפיטינג חזק (שגיאת אימון נמוכה), ולידציה בינונית, כ-10-15 מ'; רק 340 תמונות. (A) ResNet18 מאומנת: הכי טובה, כ-5-8 מ' בוולידציה. (C) KNN: טוב בתמונות שליד נקודות אימון (כמרחק לנקודה הקרובה), גרוע בתמונות הרחוקות כי הוא מחזיר רק מקומות שראה; שגיאת אימון גבוהה כשמוציאים את כל נקודת העמידה. לכל השיטות: תמונות ולידציה רחוקות מהאימון יהיו גרועות בבירור מהקרובות, וגם שינוי התאורה (15:00 מול 11:00) יפגע.
- תוצאה (שגיאה במטרים; "קרובות" = 17 תמונות ולידציה עד 5 מ' מתמונת אימון, "רחוקות" = 16 האחרות):

| שיטה | חציון אימון | חציון ולידציה | p90 ולידציה | ולידציה בתוך 10 מ' | חציון קרובות | חציון רחוקות |
|---|---|---|---|---|---|---|
| 0 מרכז | 33.6 | 36.3 | 41.8 | 0% | 37.0 | 36.2 |
| B CNN מאפס (epoch 5 הטוב, עצר ב-16) | 23.9 | 24.8 | 53.8 | 3% | 23.6 | 25.7 |
| A ResNet18 מאומנת (epoch 10 הטוב, עצר ב-21) | 3.5 | 21.3 | 40.1 | 9% | 18.0 | 26.8 |
| C KNN, k=1 (נבחר מתוך 1/3/5/10) | 15.9* | **12.8** | 41.9 | 33% | 12.1 | 16.3 |

  \* שגיאת אימון של KNN כשמוציאים את כל נקודת העמידה של התמונה. KNN לפי k: חציון ולידציה 12.8 / 18.2 / 20.4 / 20.8 מ' ל-k=1/3/5/10.
  - בדיקת שפיות: ה-CNN שינן 20 תמונות (חציון 0.03 מ'), כלומר הצנרת תקינה. זמן: כ-4 שניות ל-epoch על ה-GPU; ההרצה כולה כמה דקות.
  - מפה: התחזיות של ResNet18 ו-CNN מתכווצות למרכז השטח (MSE מושך לממוצע כשהמודל לא בטוח). KNN מחזיר תמיד מיקום של תמונת אימון: כשהוא צודק הוא מדויק (1-5 מ'), וכשהוא טועה, הטעות היא של עשרות מטרים (עד 74 מ').
  - בדיקה נוספת (קריאה בלבד, `GPSImgDirection` מה-EXIF של קובצי המקור, נשמר ב-`outputs/headings.csv`; הסקריפט לא שונה): בכל נקודת עמידה צולם כמעט כל המעגל (כ-17 תמונות ב-360°). ל-22 מתוך 33 תמונות הוולידציה יש תמונת אימון בטווח 10 מ' ובכיוון דומה (עד 30°). כלומר רוב הוולידציה "מכוסה" באימון, ובכל זאת המודלים נכשלים עליה.
- מסקנה (מקדימה): ההשערה נכשלה לגבי A. ResNet18 שינן את האימון (3.5 מ') אבל לא הכליל לשעה אחרת ולמיקום מעט שונה (21 מ', כמעט כמו CNN ורק 15 מ' טוב מהמרכז). ה-CNN מאפס כמעט לא למד (24 מ' גם באימון במצב eval). KNN עם k=1 הכי טוב, ולפי כלל הבחירה הוא נבחר בשלב הזה, אבל 33 תמונות ולידציה זה מעט וה-p90 של כל השיטות כ-40 מ'. ההסבר הסביר: 21 נקודות עמידה בלבד, כך שלמודל יש בפועל 21 "תשובות" ללמוד, ותאורה שונה (צללים ארוכים ב-15:00). לפי סעיף 9 של התוכנית: נמוך באימון וגבוה בוולידציה = מעט מדי מקומות או אוברפיטינג.
- הצעות להמשך (לא בוצעו, טל מחליט): (1) ה-ablation המתוכנן MSE מול L1, שאמור להקטין את המשיכה למרכז; (2) עקומת הלמידה המתוכננת על 25/50/100% מהנקודות, כדי לראות אם עוד נקודות עוזרות; (3) צילום אימון נוסף: יותר נקודות עמידה (הליכה וצילום כל 2-3 מ') ובשעות שונות. לא שינינו כלום אחרי שראינו את התוצאות.

20. 22.12, סוף היום: לבקשת טל נכתב `EXP1_RESULTS.md` בשורש הפרויקט (סיכום מסודר של ניסוי 1: דאטה, הגדרות, טבלאות, גרפים, השוואה להשערה, מצב). הגרפים נשמרו ב-`outputs/exp1_compare/figures/`. **טל עצר להיום וביקש לא לעשות שום דבר נוסף.** לא בוצע commit.

### נקודת ההמשך (מחר)
- שלבים 1, 2, 3 של BUILD_PLAN גמורים. ניסוי 1 רץ ונרשם (סעיף 19 + `EXP1_RESULTS.md`).
- **ממתין להחלטה של טל** בין: (1) שלב 4 `predict.py` + `--check`; (2) ablation MSE מול L1; (3) עקומת למידה 25/50/100% מנקודות העמידה; (4) צילום אימון נוסף (יותר נקודות, שעות שונות). לא להתחיל אף אחד מהם בלי אישור.
- סביבה: להריץ עם `.venv\Scripts\python` (torch 2.14.1+cu126, GPU RTX 3060). מחברות ב-VS Code עם kernel "DL_Project (.venv)". נתונים: `dataset_root\` (373 תמונות), מטמון `outputs\cache\images_224\`, חלוקה `splits\מדשאה_v1.json`.
- עדיין פתוח: commit (כלום לא נשמר ב-git; `__pycache__` במעקב), נתיב הדרייב ב-Colab (TODO), שאלת המודל המאומן מראש מול המרצה, מועד ההגשה.

## הסקריפט `extract_gps_metadata.py`
הרצה: `python extract_gps_metadata.py raw --out dataset_root --copy` (דורש `pip install pillow pillow-heif`).
- `--max-error 10` סף לדגל. `--drop-flagged` מוציא תמונות עם דגל מ-gt/העתקה (ברירת מחדל: לא).
- `--exclude NAME` תיקייה/תבנית שלא נסרקת (למשל `Demo_Photos`).
- `--gt` כותב גם `gt.csv`. `--gt-only` בונה `gt.csv` מתוך `metadata_full.csv` בלי לסרוק (להגשה).
- פלט: `metadata_full.csv` (image_name ייחודי, original_name, file_hash, source_path, area, status, has_gps, in_gt, latitude, longitude, gps_h_error_m, error_level, high_error_flag + נתוני EXIF), `rejected.csv`, `images/*.jpg` (עם `--copy`).
- `gps_h_error_m` הוא רדיוס אי-ודאות שהטלפון מדווח, לא שגיאה שנמדדה. טלפוני אנדרואיד עשויים לא לדווח אותו (יסומן unknown).
- הרצה על 176 HEIC לוקחת כמה דקות (קריאת hash והמרה).

## פתוח / השלבים הבאים
- [ ] להריץ את הסקריפט במחשב של טל ולוודא ש-`dataset_root` נוצר.
- [ ] להחליט מה עם 7340/7341 ועם IMG_7192(1).
- [ ] עוד צילום: אזורים אחרים (מקסיקני, 34-32, 27), שעות שונות, טלפון שני, הליכה וצילום כל 2-3 מטר.
- [ ] מי בקבוצה ובאילו טלפונים.
- [ ] (נפתח ב-BUILD_PLAN) אזור ראשון הוא פרמטר, ברירת מחדל מדשאה; אימון על 175 התמונות הקיימות הוא בדיקת צנרת בלבד.
- [ ] לאשר אזור למקרה בוחן (המלצה: מדשאה), מודלים ושלבים (ראה "הצעות לתהליך"). בינתיים הרשת **לא נבחרה**; אחרי ההחלטה לכתוב אותה ב-`CLAUDE.md`.
- [ ] לברר עם המרצה אם מודל מאומן מראש מותר.
- [ ] להחליט איפה מאמנים: Colab חינמי או קלאסטר האוניברסיטה (המלצה: להתחיל בקולאב; הקוד ייכתב שירוץ בשניהם). טרם אושר.
- [ ] לצלם סט בדיקה נפרד (מתי, באיזה טלפון).
- [ ] חלוקה לפי נקודת עמידה; מדד שגיאה במטרים; ויזואליזציה על מפה.
- [ ] ריפו GitHub, README, requirements, `predict_gps`, דוח, מצגת. מועד ההגשה: **לברר עם המרצה** (ה-PDF כותב 12 בינואר 2026, כבר עבר).
- [ ] להעלות את התמונות החדשות של כל האזורים ל-`raw\` ולהריץ את הסקריפט.
- [ ] להשיג תמונות טסט בלתי תלויות שמישהו אחר צילם (מי, מתי, באיזה טלפון). הן נשמרות בנפרד ולא נכנסות לאימון/ולידציה.
- [ ] לסכם לטל מה הבנו מההוראות ולקבל אישור לפני שמתחילים לבנות את המחברת.

---

## KNN audit of experiment 1 (23.12) - task file `EXP1_KNN_AUDIT.md`

**Tal's decision:** run the audit; never overwrite earlier work (old files stay as research documentation).

**Done** (no training; split, `knn.pt`, results and notebooks unchanged):
- New script `src/knn_audit.py`. Run: `.venv\Scripts\python.exe src\knn_audit.py`
- Outputs in `outputs/exp1_compare/knn_audit/` (not in git): `gallery.html` + 11 `gallery_page_*.png`, `knn_audit.csv` (manual_cause / next_action kept on rerun), `coverage_vs_error.png`, `summary.md`.
- Addition beyond the task file: 4 `similar_views_page_*.png` + `similar_view_*` columns, because the nearest-by-GPS photo often faces another direction, so the gallery alone cannot show the photo that makes the coverage flag "yes".
- Reproduction matches the original run (val median 12.75 m, mean 19.16 m, 22/33 covered).

**Measured:** within 10 m: nearest by GPS 24/33, KNN top-1 11/33, visual top-5 21/33. Median error 10.4 m with a similar view (n=22) vs 21.1 m without (n=11). Of the 11 covered queries with error > 10 m, the best similar view is in the visual top-10 for 8.

**Observations from looking at similar_views pages 1-2 (hypotheses, only 6 cases viewed):** in IMG_7697/7695/7678/7680 the similar view shows the same buildings, but KNN preferred a photo with a similar foreground/composition (lawn, tree, path). In IMG_7686/7694 the "similar heading" photo shows only partly the same scene. Training was 11:00, validation 15:00 (different shadows).

**Recommendations (not approved by Tal):**
1. Add standing points near the 9 queries with no training photo within 10 m (list in `summary.md`; mostly the south edge, y about -24 to -36 m). Do not shoot at the exact validation positions/angles; cover the area in general, and keep the validation folder separate.
2. Add headings at the standing points near IMG_7684 / IMG_7688, and shoot training photos also in the afternoon.
3. Only after the new photos: try to improve the similarity step (the right view is often ranked close to the top).

**Open:** fill `manual_cause` in `knn_audit.csv`; the 4 options from experiment 1 are still waiting for Tal.

---

## Experiments 2 and 3 (23.12) - task file `EXP1_NEXT_STEPS.md`

**Tal's decisions:** GPS depth check and label correction are postponed (only flag); run the two experiments separately, new output folders.
**Done:** `src/exp_followup_common.py`, `src/exp2_dinov2.py`, `src/exp3_angles.py`, `src/exp_followup_checks.py`; outputs in `outputs/exp2_dinov2/`, `outputs/exp3_angles/`; full tables in `EXP2_RESULTS.md`.
**Result:** DINOv2 median 11.3 vs 12.8 m, p90 28.6 vs 41.9 m, within 10 m 15 vs 11 (10 photos better, 12 worse; bootstrap intervals include zero). Directions: 4 -> 18.2 m, 8 -> 13.1, 12 -> 12.4, all -> 12.8.
**Recommendations (not approved):** DINOv2 (preliminary); 8-12 directions and more standing points, especially the south edge.
**Open:** is a pretrained model (ResNet18 / DINOv2) allowed; Tal to approve the choice.

---

## Experiment 4 (23.12): directions per standing point with DINOv2

**Tal's decision:** repeat the directions experiment (4/8/12/all) with DINOv2.
**Done:** `src/exp4_angles_dinov2.py`, outputs `outputs/exp4_angles_dinov2/` (same selected photos and seeds as experiment 3).
**Result (median m, ResNet18 -> DINOv2):** 4: 18.2 -> 16.6, 8: 13.1 -> 11.7, 12: 12.4 -> 11.7, all: 12.8 -> 11.3. p90 with all: 41.9 -> 28.6. 4 directions stays clearly weaker.

---

## Position map of the four areas (23.12)

**Tal's decision:** plot only the four areas (not the trial or validation folders), orange before 16:00, blue from 16:00.
**Done:** `src/plot_positions.py` -> `photo_positions_by_time.png`. Metadata scanned into `outputs/all_areas_scan/` (no copy), `dataset_root/` not touched.
**Result:** 487 photos (Lawn 125, Area 26 94, Area 32-34 142, Mexican 126); 375 before 16:00, 112 after. 162 flagged with high GPS error.
**Open, check with Tal:** `raw/מדשאה` now has 125 files, only 81 of the 340 photos used in experiments 1-4 are among them; `raw/Validation ניסוי 1` has 15 files, not 33. Upright JPG copies of the old photos are still in `dataset_root/images/`.

---

## Position map v2 (23.12), after Tal re-uploaded the photos

**Done:** new scan in `outputs/all_areas_scan_v2/`, map `photo_positions_by_time_v2.png` (the first map and scan are kept; they used a faulty upload).
**Result:** 1223 photos, all 22.12 (Lawn 427, Area 26 193, Area 32-34 301, Mexican 302); 993 before 16:00, 230 after; iPhone 17 626, iPhone 15 Pro 597; 361 flagged high GPS error. All 340 lawn training photos of experiments 1-4 are back in `raw/`.
**Open:** `raw/` has no validation folder now (the 33-photo set exists as copies in `dataset_root/images/`).

---

## Satellite coverage map (23.12)

**Done:** `src/plot_satellite.py` -> `photo_coverage_satellite.png` (Esri World Imagery zoom 18, about 0.5 m/pixel; green = within 5 m of a photo; `--radius` to change). Uses the v2 scan (1223 photos).
**Seen on the map:** the largest open gaps are inside the Lawn (east side). Green near buildings may include roofs/walls (GPS error, circle size). If the figure goes into the report, keep the Esri credit and check the usage terms.


---

## Folder reorganisation (23.12), after this text was written
Files moved (see `docs/PROJECT_LAYOUT.md`): experiment scripts `src/exp*.py`, `src/knn_audit.py` -> `experiments/`; plot scripts -> `scripts/`; `src/exp_followup_common.py` -> `src/evaluation.py`; `extract_gps_metadata.py` -> `src/`; log, plan and result documents -> `docs/`; maps -> `outputs/maps/`.
Old commands `python src\<script>.py` are now `python experiments\<script>.py`.

---

## Reorganisation by `docs/PROJECT_LAYOUT.md` (23.12)

**Tal's decision:** reorganise the folders according to the layout file.
**Done:** moves as listed in the note above; `_path.py` in `experiments/` and `scripts/`; `CLAUDE.md` paths updated. All experiment and plot scripts were run from the new places on a copy of `outputs/`: all passed, every CSV identical.
**Deviation:** the metrics stay in `src/utils.py` (notebook 02 uses `utils.metrics`); `src/evaluation.py` is the renamed follow-up helper and imports them.
**Not done (marked for later in the layout):** README.md, predict.py, `__init__.py` files, exp5, `raw/<date>/train|val` folders, pilot backup.
**Open:** the planned `raw/<date>/val/<area>/<photographer>/` nesting needs a change in the extract script (today `area` = the whole subfolder path).

---

## Summary PDF of the lawn results (29.12)

**Tal's request:** one PDF in `outputs/` with (1) train/validation photo maps, (2) training/validation curves, (3) predictions vs true positions, (4) neighbour comparisons and success examples, (5) the experiments on the number of shooting directions.
**Done:** `scripts/make_summary_pdf.py` -> `outputs/DL_Project_summary.pdf` (19 pages, Hebrew captions, English figure labels). No training and no new experiments; it reads the existing outputs, and draws the lawn train/val maps and the success examples from saved data. Intermediates in `outputs/summary_pdf/`.
**Noted:** `docs/experiments/LAWN_SUMMARY_HE.md` section 11 says DINOv2 "within 10 m, all" = 46%; the CSVs give 15/33 = 45.5% (experiment 2 says 45%). The PDF uses the CSV value; the old document was not changed.
**Note for the report:** the PDF is an internal summary; the course report must be in English.

---

## Campus collection of 29.12: extraction only (30.12) - task file `CAMPUS_DATA_AUDIT.txt`

**Tal's decisions:** run only the extraction for now (no DINOv2, filtering simulations, coverage/leakage checks, maps or report). Produce four files: full metadata and 3-column gt, separately for train and validation.
**Done:** `scripts/campus_audit_extract.py` then `scripts/campus_audit_tables.py` -> `outputs/campus_audit_2026-12-29/` (`train_metadata.csv`, `val_metadata.csv`, `train_gt.csv`, `val_gt.csv`, `folder_map.csv`, `exceptions.csv`, `centre.json`, `all_files.csv`). Source: `תמונות V2/` (read-only, added to `.gitignore`). `dataset_root/` not touched.
**Counts:** 5500 files = 5470 unique photos + 20 exact copies + 1 screenshot + 9 desktop.ini. Train 4649, validation 821, all with GPS; no identical content across the two. Flagged (> 10 m): train 1562, validation 141 (kept, only flagged).
**Choices (not approved):** rounds by capture hour (day_1 < 13:00, day_2 13:00-17:00, evening >= 17:00); photographer = unknown (not in the folders). Full tables list the copies and the screenshot with a status; gt files leave them out.
**Next (only if Tal asks):** the rest of the task file (GPS quality, overlap, DINOv2, validation independence, simulations, Hebrew summary). The extraction also stored sharpness/exposure values (`all_files.csv`) and resized copies (`cache/`). No full-size `images/` folder was made. No commit.

---

## Campus audit 29.12, sections 3-5: checks and filtering simulations (31.12)

**Tal's decision:** run sections 3-5 of `CAMPUS_DATA_AUDIT.txt`. Simulations only.
**Done:** `scripts/campus_audit_base.py` (stops, DINOv2, calibration sheets), `campus_audit_analyze.py` (checks, scenarios, coverage, leakage), `campus_audit_figures.py` (maps, galleries). Outputs and `AUDIT_SUMMARY_HE.md` in `outputs/campus_audit_2026-12-29/`. No source photo touched, no filtering applied, no training, no commit.
**Result:** 4,649 training / 821 validation photos, 908 estimated training stops. Spatial rule (3 m, 15 deg) removes 654 but the median similarity to the replacement is only 0.78 (GPS noise), so it is not a duplicate test. Conservative combination removes 53 with no coverage lost. GPS > 15 m removes 750 and 124 stops. Six validation photos to review for independence.
**Choices (not approved):** stop gap 4 s / 15 m / full turn; visual threshold 0.95 within 5 m and 30 deg; severe blur lap_p90_tile < 100; added sensitivity scenario `conservative_direct_only`.
**Recommendations (not approved):** later compare full data with `combined_conservative` and `visual_0.92`; do not filter by GPS error up front.
**Open:** Tal to review the results and `galleries/train_val_suspects.jpg`.

**31.12, review pack + bug fix:** Tal asked for five items -> `scripts/campus_audit_review_pack.py` -> `outputs/review_2026-12-31/`. Found that lawn day_1 training was shot by two iPhone 17 phones in parallel (names with and without " (1)"); the stop estimate interleaved them. Fixed (training stops 908 -> 914; removal counts unchanged); earlier results kept in `outputs/campus_audit_2026-12-29/before_stop_fix/`.

---

## campus_clean_v1 (31.12) - task file `CAMPUS_CLEAN_V1.txt`

**Tal's decisions (after manual review):** manual map pin for four Mexican day_1 photos; drop the blurred photo and four training photos that overlap validation; dedupe only the 40 `visual` pairs, keeping the lower GPS error; lawn suspect sequence = one standing point (group median).
**Done:** `scripts/campus_clean_v1.py`, loader `src/campus_clean.py`, `splits/campus_clean_v1.json`, `outputs/campus_clean_v1/`. Training 4,649 -> 4,604 (45 removed); validation 821, byte-identical. No training.
**Pending:** lawn GPS correction. 30 candidates (`IMG_1866 (1)`-`IMG_1896 (1)`), boundaries not unambiguous, and their own GPS median is about 50 m from where similar day_2 photos place them, so a group median would keep that error.
**Correction:** the "suspicious lawn sequence" in `review_2026-12-31/2_lawn_sequence` (two phones interleaved) was not the one Tal meant; it is this far-look-alike group.

**31.12, lawn decision (Tal):** of every suspect lawn pair keep the photo with the lower reported GPS error. All 34 suspect day_1 photos (`IMG_1853-1856 (1)`, `IMG_1866-1896 (1)`) were less accurate than their day_2 look-alike, so they are left out; no GPS median. Training 4,570 (79 removed: 40 visual duplicates, 34 lawn, 4 overlap, 1 blur). Previous build kept in `outputs/campus_clean_v1/before_lawn_decision/`.

---

## Experiments 5-7, infrastructure and local DINOv2 (31.12) - task file `CAMPUS_EXP_5_7.txt`

**Tal's decisions:** shared code and Colab notebook first; local and Colab kept fully separate; free Colab only; earlier experiments untouched.
**Done:** `src/campus_exp.py`, `src/campus_train.py`, `experiments/exp5_{prepare,convnext,dino_knn,report}.py`, `notebooks/05_convnext_colab_free.ipynb`, package `outputs/campus_exp_5_7/package/campus_exp_package.zip` (171 MB). ConvNeXt load/gradient check and a resume test passed locally (resumed run identical to a continuous one). `src/train.py` not changed.
**DINOv2 KNN (K=1):** 25/50/75/100% -> median 10.57/8.80/8.04/7.74 m, p90 48.9/36.5/31.9/26.8 m. K=1 best at 100%.
**Choices (not approved):** subsets = round-robin over standing points per area x round; DINO input 224x294 as in exp. 2; ConvNeXt input 224x224 padded; downsample before the last stage stays frozen; losses in normalised units (Huber delta = 5 m converted).
**Pending:** 7 ConvNeXt runs on Colab; DINOv3 (weights need access approval). Nothing committed.

## DINOv3 local run (31.12)

**Tal's decision:** download the DINOv3 weights (Meta access approved by e-mail) and run the pending experiment.
**Done:** `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` saved in `C:\Users\Talaz\models\` (outside the repo; signed URL not stored). Ran `experiments/exp5_dino_knn.py --dinov3-weights ...` and `exp5_report.py`. Added `torchmetrics==1.9.0` and `termcolor==3.4.0` to `requirements.txt` (the DINOv3 torch.hub repo imports them). Updated `EXP5_7_SUMMARY_HE.md`.
**Result (K=1, 25/50/75/100%):** median 9.44/8.02/7.65/7.12 m, p90 30.9/26.4/22.3/21.5 m. Best at 100%: weighted K=3, median 6.88, p90 20.6 (K chosen on validation).
**Note:** the DINOv3 hub repo is not pinned to a commit (DINOv2 is). Recommendation (not approved): pin it.
**Next:** 7 ConvNeXt runs on Colab. Nothing committed.

## DINOv2 + SALAD local run (31.12)

**Tal's decision:** add DINOv2 + SALAD + KNN (original implementation and pretrained weights, no fine-tuning), same experiments as DINOv2/v3, separate feature cache, existing runs untouched.
**Done:** new `experiments/exp5_salad_knn.py` (reuses `extract`/`run` from `exp5_dino_knn.py`, which is unchanged). Repo `serizba/salad` pinned at 6aede13; input 224x294; 8448-d descriptor; peak VRAM 0.86 GB. Report regenerated; previous report kept in `report_before_salad/`. Added `pytorch-lightning==2.6.6`, `pytorch-metric-learning==2.9.0` to `requirements.txt` (newer metric-learning needs numpy>=2.5, numpy stays 2.2.4).
**Result (K=1, 25/50/75/100%):** median 7.20/6.58/5.96/5.62 m, p90 21.9/15.5/13.7/13.4 m. Best median: weighted K=5 (4.89, p90 12.0); best p90: weighted K=3 (5.02, 11.1).
**Note:** released SALAD weights are ViT-B/14 only, so backbone size differs from the ViT-S runs.
**Recommendation (not approved):** run frozen DINOv2 ViT-B/14 CLS to separate backbone size from SALAD.
**Next:** 7 ConvNeXt runs on Colab. Nothing committed.

## Experiment 8: DINOv3 multi-task head (31.12)

**Tal's decision:** frozen DINOv3 ViT-S/16 + shared MLP (ReLU, dropout 0.2) + xy head (Huber) + 4-area head (CE), lambda 0/0.1/0.3/0.5, AdamW 1e-3, early stopping, max 50 epochs, cached embeddings, compare with DINOv3 KNN, separate directory.
**Done:** `experiments/exp8_mtl.py`, outputs `outputs/exp8_mtl/` (results.md, all_runs.csv, comparison_by_group.csv, largest_errors.*). Existing experiments unchanged.
**Choices (not approved):** hidden 256, batch 64; early stopping on 15% of training standing points, then retrain on all 4,570; 3 seeds; Huber delta 1.0 normalised (main) plus delta = 5 m as a check; 100% of the data only.
**Result (median/mean/p90 m):** KNN k=1 7.12/10.55/21.5; MTL lambda 0: 11.82/14.66/28.9; 0.1: 12.65/15.35/29.2; 0.3: 13.24/15.83/29.6; 0.5: 13.23/15.95/29.7. Area head ~98% accurate when lambda > 0. Selected lambda = 0 (training holdout): the auxiliary task did not help.
**Errors (lambda 0):** evening 46% of the worst 10% (28% of all); predictions pulled inwards from the edges of the areas.
**Note:** best epochs are close to the 50 cap, so the head may be under-trained.
**Recommendation (not approved):** check standardised embeddings and a longer cap, chosen on the training holdout.

## Analysis of experiments 5-8 (31.12)

**Tal's decision:** analyse the finished DINO, SALAD and MTL results (no retraining, ConvNeXt left alone), report-ready material and ZIP.
**Done:** `scripts/analyze_results.py` -> `outputs/analysis_2026-12-31/` and `.zip`. Later: `--include-convnext` or `--convnext-zip <file>` (writes a new folder; path smoke-tested on a fake copy in the scratchpad). Report text files are fact outlines, not prose (course rule on AI text).
**Result (preliminary):** chosen by the rule: SALAD K=3 weighted (median 5.02, mean 6.62, P90 11.14 m). All consistency checks passed. Validation is not independent (307/821 have a training photo within 2 m and 15 deg).
**Finding:** IMG_3152-3159 (Mexican, evening) look like wrong GPS labels in validation (hypothesis, see VISUAL_OBSERVATIONS.md). Labels not changed.
**Next:** Tal checks those labels on a map; ConvNeXt; independent test set. Nothing committed.

## Colab notebook runs all ConvNeXt runs (1.1.2027)

**Tal's decisions:** one `Run all` instead of editing `RUN` by hand; runs 1 and 2 are already done, continue from 3.
**Done:** `notebooks/05_convnext_colab_free.ipynb` loops over `TO_RUN = [3,4,5,6,7]` (check, then training per run). The training script and the package are unchanged. Loop logic tested locally with a fake process; not yet run on Colab.
**Choices (not approved):** out of memory retries with batch 8; any other failure stops the notebook.
**Next:** Tal runs it on Colab.

**1.1.2027, fix:** the open VS Code buffer overwrote the edited notebook with the old version while run 2 ran. Edit applied again, cell outputs cleared; the version with the outputs of run 2 is in `outputs/campus_exp_5_7/notebook_runs_1_2_outputs.ipynb`. Status on Drive: run 1 done (best val median 9.08 m), run 2 done (12.56 m), 3-7 waiting.

## ConvNeXt runs 1-7 finished on Colab (1.1.2027)

**Result** (best validation median, m; as printed by the status table): 100% Huber partial 9.08 (50 epochs); 50% 12.56 (39); 25% 15.46 (44); 75% 10.15 (50); MSE 9.56 (50); MAE 9.22 (50); all layers (`full`) 5.89 (42).
**Recommendation (not approved):** continue with ConvNeXt-Tiny full fine-tuning; keep DINOv2+SALAD+KNN as the comparison. P90 and per-area results of run 7 not compared yet.
**Next:** Tal downloads `campus_exp_colab_results.zip`; keep the run 7 folder on Drive (weights are not in the zip).
