# MediBuddy insurance cost analysis

## Data checks

- Price workbook rows: 1,338
- Personal-details workbook rows: 1,338
- Matched policies analyzed: 1,338
- Price rows without personal details: 0
- Personal-details rows without a price record: 0
- Missing predictor cells before model imputation: 0
- Matched records missing charges and excluded: 0
- **Join key:** `Policy no.` (one-to-one); this is a row-wise join, not concatenation.

## Answers to the assignment questions

1. **Gender:** compare the sex groups in the table below. These are observed
   mean charges of INR 13,956.75 for male policyholders
   and INR 12,569.58 for female policyholders; their
   medians are INR 9,369.62 and
   INR 9,412.96, respectively. This descriptive
   difference is not evidence that gender causes a charge difference or should
   constrain policy issuance.
2. **Average policy charge:** INR 13,270.42 across
   1,338 matched policies. The median is INR 9,382.03;
   reporting both helps show the effect of unusually high charges.
3. **Geography:** the lowest and highest observed regional means are
   southwest (INR 12,346.94)
   and southeast
   (INR 14,735.41). Differences alone are
   insufficient grounds for separate geographic policies; local costs,
   confounding, and fairness must be investigated.
4. **Dependents:** the table compares charges by number of children, the
   available dependent-count proxy. Mean charges do not increase monotonically
   with children; for example, the 5-child group has only 18 policies. It does
   not directly measure all dependents covered.
5. **BMI:** mean charges are INR 10,409.34 for
   normal-range BMI and INR 15,552.34 for the
   obesity range. This unadjusted comparison is not a diagnosis and does not
   establish a BMI effect independent of smoking, age, or other factors.
6. **Smoking:** mean charges are INR 32,050.23
   for smokers and INR 8,434.27 for
   non-smokers. Both smoker categories are represented.
7. **Age:** mean charges range from INR 8,407.35
   in the <=19 group to INR 21,248.02 in the 60+
   group. This observed pattern is not, by itself, an eligibility barrier or a
   causal age effect.
8. **BMI discounts:** these data alone do not establish that BMI-based
   discounts are appropriate. Avoid using BMI alone for pricing or eligibility;
   consider validated clinical evidence, regulatory requirements, and fairness.

### Mean and median charges by group

| feature      | group         |   policies |   mean_charges_inr |   median_charges_inr |
|:-------------|:--------------|-----------:|-------------------:|---------------------:|
| sex          | female        |        662 |          12,569.58 |             9,412.96 |
| sex          | male          |        676 |          13,956.75 |             9,369.62 |
| region       | northeast     |        324 |          13,406.38 |            10,057.65 |
| region       | northwest     |        325 |          12,417.58 |             8,965.80 |
| region       | southeast     |        364 |          14,735.41 |             9,294.13 |
| region       | southwest     |        325 |          12,346.94 |             8,798.59 |
| children     | 0             |        574 |          12,365.98 |             9,856.95 |
| children     | 1             |        324 |          12,731.17 |             8,483.87 |
| children     | 2             |        240 |          15,073.56 |             9,264.98 |
| children     | 3             |        157 |          15,355.32 |            10,600.55 |
| children     | 4             |         25 |          13,850.66 |            11,033.66 |
| children     | 5             |         18 |           8,786.04 |             8,589.57 |
| smoker       | no            |       1064 |           8,434.27 |             7,345.41 |
| smoker       | yes           |        274 |          32,050.23 |            34,456.35 |
| age_band     | <=19          |        137 |           8,407.35 |             2,138.07 |
| age_band     | 20-29         |        280 |           9,561.75 |             3,560.25 |
| age_band     | 30-39         |        257 |          11,738.78 |             6,082.40 |
| age_band     | 40-49         |        279 |          14,399.20 |             8,606.22 |
| age_band     | 50-59         |        271 |          16,495.23 |            11,729.68 |
| age_band     | 60+           |        114 |          21,248.02 |            14,255.40 |
| bmi_category | Underweight   |         20 |           8,852.20 |             6,759.26 |
| bmi_category | Normal        |        225 |          10,409.34 |             8,603.82 |
| bmi_category | Overweight    |        386 |          10,987.51 |             8,659.38 |
| bmi_category | Obesity range |        707 |          15,552.34 |             9,964.06 |

## Prediction model

The 20% test set was held out before model tuning. Ridge, Random Forest, and
Extra Trees were tuned using five-fold shuffled cross-validation on the
training set, with mean absolute error (MAE) as the selection metric. The
selected model is **Random Forest**, chosen by cross-validation MAE.

| Model | CV MAE (INR) | Test MAE (INR) | Test RMSE (INR) | Test R² |
|---|---:|---:|---:|---:|
| Mean baseline | — | 9,593.34 | 12,465.61 | -0.001 |
| Random Forest | 2,578.88 | 2,413.09 | 4,354.09 | 0.878 |
| Extra Trees | 2,594.63 | 2,369.15 | 4,443.43 | 0.873 |
| Ridge | 4,235.54 | 4,181.76 | 5,796.48 | 0.784 |

The selected model's test MAE is INR 2,413.09.
Its top permutation-importance features by test-set MAE increase are: smoker (6,854.05), age (2,773.69), bmi (1,758.66).
Permutation importance is an exploratory model diagnostic and does not show
causality. See `model_metrics.csv`, `feature_importance.csv`, and the figures
for detailed outputs.

## Caveats

These are observational records, not a representative prospective sample.
Charges may be heavily skewed, some characteristics may have few or no
observations in a category, and incomplete joins reduce the analysis sample.
Model metrics estimate performance only on this held-out split and may not
generalize to new customers. Do not use the model as the sole basis for
underwriting or health-related pricing decisions.
