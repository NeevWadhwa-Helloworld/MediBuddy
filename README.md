# MediBuddy Insurance Cost Analysis

Capstone project exploring policyholder characteristics associated with
insurance charges and comparing regression models to estimate charges in INR.
The analysis uses the supplied price and personal-details spreadsheets.

> **Data note:** Raw spreadsheets are not included in this repository. They
> contain policy-level and health-related information. Put the files in
> `data/raw/` as described in [data/README.md](data/README.md).

## Questions explored

1. How do observed charges differ by gender?
2. What are the mean and median charges per policy in this dataset?
3. How do charges vary across the four regions?
4. How do charges vary with number of children/dependents?
5. How do charges vary across BMI categories?
6. How do charges differ by smoking status, if both statuses are present?
7. How do charges vary across age bands?
8. Do the observed data support BMI-based discounts?
9. How accurately can charges be estimated from the available policyholder
   features?

The analysis is descriptive and predictive, not causal. It does not establish
that a characteristic causes a claim, justify eligibility decisions, or
recommend health-based pricing. In particular, BMI is a screening measure and
should not be treated as a diagnosis or used alone to determine discounts.

## Data and join

The price spreadsheet contains age, sex, BMI, and `charges in INR`; the personal
details spreadsheet contains children, smoker status, and region. They describe
the same policies and must be joined horizontally using the unique `Policy no.`
identifier. Concatenating the tables or joining on charges would be incorrect.
The script checks identifier uniqueness and reports matched and unmatched
policies before analysis.

`index` and `Policy no.` are identifiers and are not model predictors. The
target is `charges in INR`, treated as historical observed policy cost/claim
amount; it is not a guaranteed future amount.

## Run locally

From the repository root, with Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy the two spreadsheets into `data/raw/` and rename them as specified in
`data/README.md`. Then run either the notebook:

```powershell
jupyter lab
```

Open `notebooks/capstone_analysis.ipynb` and run all cells, or run the analysis
without a notebook:

```powershell
python src/analyze.py
```

Custom input/output paths are supported:

```powershell
python src/analyze.py --prices "C:\path\insurance_prices.xlsx" --details "C:\path\personal_details.xlsx" --output reports
```

The analysis writes aggregate findings and model metrics under `reports/`, and
charts under `reports/figures/`. These outputs can be regenerated at any time.

## Method

- Validate required fields, policy-key uniqueness, missing values, and join
  coverage.
- Summarize charges by sex, region, number of children, smoker status, age band,
  and standard adult BMI category; show means, medians, and sample sizes.
- Keep a held-out 20% test set. Within the remaining training set, compare
  Ridge, Random Forest, and Extra Trees using shuffled five-fold
  cross-validation and tune hyperparameters against mean absolute error.
- Report MAE, RMSE, and R² on the untouched test set. Feature permutation
  importance is an exploratory model diagnostic, not a causal explanation.

## Results and limitations

After running the analysis, see `reports/analysis_summary.md` for the joined
sample size, descriptive answers, and held-out model metrics. The report also
calls out missing smoking categories or incomplete joins, which can make some
assignment questions unanswerable from these files.

On the supplied workbooks, all **1,338** policy numbers matched. Mean charges
were **INR 13,270.42** (median INR 9,382.03). The tuned Random Forest was
selected by cross-validation and achieved a held-out **MAE of INR 2,413.09**,
**RMSE of INR 4,354.09**, and **R² of 0.878**. Smoker status is strongly
associated with observed charges in this sample; the regional and BMI
comparisons are descriptive and should not be treated as causal or used alone
to set policy terms. See the report for group-level results and caveats.

The supplied data are observational and may not represent future customers or
actual MediBuddy policy experience. Predictive performance on this dataset
does not guarantee generalization. Avoid using these results as the sole basis
for underwriting, eligibility, or health-related pricing decisions.

## Repository layout

```text
.
├── data/
│   ├── README.md
│   └── raw/                 # Local source workbooks; ignored by Git
├── notebooks/
│   └── capstone_analysis.ipynb
├── reports/                 # Generated summary tables and figures
├── src/
│   └── analyze.py
├── tests/
│   └── test_analyze.py
└── requirements.txt
```
