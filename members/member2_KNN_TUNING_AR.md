# عضو 2: ضبط KNN بالـ cross-validation

| الملف | وظيفته |
|---|---|
| `knn_tuning.ipynb` | الضبط كله، وبيحفظ النتايج والرسومات في `results/` |
| `check_split.py` | فحص التكرار في `arasl_index.csv` (من غير ما يفتح صور) |

## التشغيل على جهازك
1. نزل الداتاسيت وفك الضغط: https://data.mendeley.com/datasets/y7pckrw6z2/1
2. `pip install numpy pandas matplotlib pillow scikit-image scikit-learn joblib notebook`
3. حط `arasl_index.csv` جنب النوتبوك.
4. في أول خلية كود غير `ROOT` لمسار الفولدر اللي جواه فولدرات الكلاسات.
5. Run All.

## الكود بيعمل إيه وليه (للمناقشة)
- **HOG**: بيوصف اتجاهات الحواف، يعني شكل الإيد، بدل قيم البكسلات الخام.
- **StandardScaler + PCA(300)**: توحيد المقياس وتقليل الأبعاد من 1,764 لـ 300. بيتعمل لهم fit على جزء التدريب في كل fold بس، عشان مفيش معلومة تتسرب من جزء الاختبار.
- **Cross-validation (5 folds) جوه fit**: بنختار الإعدادات من متوسط 5 تجارب، من غير ما نلمس test.
- **StratifiedGroupKFold بالـ md5**: كل fold فيه نفس نسب الكلاسات تقريباً، والصور المتطابقة بتفضل في fold واحد.
- **k**: عدد الجيران اللي بيصوتوا. الصغير حساس للـ noise، والكبير بينعم الحدود وممكن يخلط الكلاسات القريبة.
- **المسافة**: euclidean و manhattan و cosine و chebyshev.
- **weights**: `uniform` كل جار له صوت، و`distance` الأقرب صوته أتقل.
- **val**: تأكيد أخير بعد الاختيار، مش للاختيار نفسه.
- **acc_no_duplicates**: دقة val بعد استبعاد الصور اللي ليها نسخة طبق الأصل في fit.

## المخرجات في `results/`
- `summary.md`: ملخص النتايج
- `knn_best_params.json`: أحسن إعدادات (يستخدمها باقي الفريق)
- `cv_results.csv` و `cv_folds.csv` و `cv_pca_dims.csv`
- `val_results.csv` و `val_per_class.csv` و `val_top_confusions.csv`
- 3 رسومات PNG
