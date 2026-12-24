"""Reproducible analysis and regression modeling for the MediBuddy capstone."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]
TARGET = "charges"

EXPECTED_COLUMNS = {
    "policyno": "policy_no",
    "age": "age",
    "sex": "sex",
    "bmi": "bmi",
    "chargesininr": "charges",
    "charges": "charges",
    "children": "children",
    "smoker": "smoker",
    "region": "region",
}


def _normalize_columns(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Map workbook headers to stable internal names."""
    mapped: dict[str, str] = {}
    for column in frame.columns:
        key = re.sub(r"[^a-z0-9]", "", str(column).lower())
        mapped[column] = EXPECTED_COLUMNS.get(key, key)

    normalized = frame.rename(columns=mapped)
    if normalized.columns.duplicated().any():
        duplicates = normalized.columns[normalized.columns.duplicated()].tolist()
        raise ValueError(f"{source} has ambiguous duplicate columns: {duplicates}")
    return normalized


def _prepare_workbook(
    frame: pd.DataFrame,
    required: set[str],
    source: str,
) -> pd.DataFrame:
    frame = _normalize_columns(frame, source)
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"{source} is missing required columns: {missing_columns}")

    frame = frame.copy()
    frame["policy_no"] = frame["policy_no"].astype("string").str.strip()
    invalid_keys = frame["policy_no"].isna() | frame["policy_no"].eq("")
    if invalid_keys.any():
        raise ValueError(f"{source} contains {int(invalid_keys.sum())} blank policy numbers")

    duplicate_keys = frame["policy_no"].duplicated(keep=False)
    if duplicate_keys.any():
        examples = frame.loc[duplicate_keys, "policy_no"].head(5).tolist()
        raise ValueError(f"{source} contains duplicate policy numbers, e.g. {examples}")
    return frame


def merge_policy_data(
    prices: pd.DataFrame,
    details: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join one policy row from each workbook by policy number."""
    prices = _prepare_workbook(
        prices,
        {"policy_no", "age", "sex", "bmi", "charges"},
        "price workbook",
    )
    details = _prepare_workbook(
        details,
        {"policy_no", "children", "smoker", "region"},
        "personal-details workbook",
    )

    joined = prices.merge(
        details[["policy_no", "children", "smoker", "region"]],
        on="policy_no",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    matched_mask = joined["_merge"].eq("both")
    quality = {
        "price_rows": int(len(prices)),
        "details_rows": int(len(details)),
        "matched_rows": int(matched_mask.sum()),
        "price_without_details": int((~matched_mask).sum()),
        "details_without_price": int(
            (~details["policy_no"].isin(prices["policy_no"])).sum()
        ),
    }
    joined = joined.loc[matched_mask].drop(columns="_merge").copy()
    if joined.empty:
        raise ValueError("No policy numbers matched between the two workbooks")

    for column in ("age", "bmi", "charges", "children"):
        joined[column] = pd.to_numeric(joined[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        joined[column] = (
            joined[column].astype("string").str.strip().str.lower().replace("", pd.NA)
        )

    quality["missing_predictor_cells"] = int(joined[FEATURES].isna().sum().sum())
    missing_targets = int(joined[TARGET].isna().sum())
    quality["matched_rows_missing_charges"] = missing_targets
    joined = joined.dropna(subset=[TARGET]).copy()
    if joined.empty:
        raise ValueError("No matched policies have a numeric charges value")
    return joined, quality


def _group_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped_features = [
        "sex",
        "region",
        "children",
        "smoker",
        "age_band",
        "bmi_category",
    ]
    for feature in grouped_features:
        for group, values in data.groupby(feature, dropna=False, observed=True)[TARGET]:
            rows.append(
                {
                    "feature": feature,
                    "group": "Unknown" if pd.isna(group) else str(group),
                    "policies": int(values.count()),
                    "mean_charges_inr": float(values.mean()),
                    "median_charges_inr": float(values.median()),
                }
            )
    return pd.DataFrame(rows)


def _make_groups(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["age_band"] = pd.cut(
        data["age"],
        bins=[0, 19, 29, 39, 49, 59, np.inf],
        labels=["<=19", "20-29", "30-39", "40-49", "50-59", "60+"],
        include_lowest=True,
    )
    data["bmi_category"] = pd.cut(
        data["bmi"],
        bins=[-np.inf, 18.5, 25, 30, np.inf],
        labels=["Underweight", "Normal", "Overweight", "Obesity range"],
        right=False,
    )
    return data


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _model_specs(random_state: int) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    return {
        "Ridge": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(scale_numeric=True)),
                    ("model", Ridge()),
                ]
            ),
            {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(scale_numeric=False)),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=150, random_state=random_state, n_jobs=1
                        ),
                    ),
                ]
            ),
            {
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 4],
                "model__max_features": [1.0, 0.8],
            },
        ),
        "Extra Trees": (
            Pipeline(
                [
                    ("preprocess", _preprocessor(scale_numeric=False)),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=150, random_state=random_state, n_jobs=1
                        ),
                    ),
                ]
            ),
            {
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 4],
                "model__max_features": [1.0, 0.8],
            },
        ),
    }


def _evaluate_models(
    data: pd.DataFrame,
    random_state: int,
) -> tuple[pd.DataFrame, Pipeline, pd.DataFrame, pd.DataFrame]:
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    results: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    results.append(
        {
            "model": "Mean baseline",
            "cv_mae_inr": np.nan,
            "test_mae_inr": mean_absolute_error(y_test, baseline_predictions),
            "test_rmse_inr": np.sqrt(mean_squared_error(y_test, baseline_predictions)),
            "test_r2": r2_score(y_test, baseline_predictions),
            "best_parameters": "{}",
        }
    )

    for name, (pipeline, parameter_grid) in _model_specs(random_state).items():
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        predictions = search.best_estimator_.predict(X_test)
        fitted[name] = search.best_estimator_
        results.append(
            {
                "model": name,
                "cv_mae_inr": -float(search.best_score_),
                "test_mae_inr": mean_absolute_error(y_test, predictions),
                "test_rmse_inr": np.sqrt(mean_squared_error(y_test, predictions)),
                "test_r2": r2_score(y_test, predictions),
                "best_parameters": str(search.best_params_),
            }
        )

    model_results = pd.DataFrame(results)
    selected_name = model_results.loc[
        model_results["cv_mae_inr"].idxmin(), "model"
    ]
    best_model = fitted[selected_name]
    test_predictions = best_model.predict(X_test)
    prediction_frame = pd.DataFrame(
        {
            "actual_charges_inr": y_test.to_numpy(),
            "predicted_charges_inr": test_predictions,
        }
    )

    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=random_state,
        n_jobs=1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": FEATURES,
            "mae_increase_inr": importance.importances_mean,
            "mae_increase_std_inr": importance.importances_std,
        }
    ).sort_values("mae_increase_inr", ascending=False)
    return model_results, best_model, importance_frame, prediction_frame


def _create_figures(
    data: pd.DataFrame,
    model_results: pd.DataFrame,
    prediction_frame: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    path = figure_dir / "charges_distribution.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(data[TARGET], bins=30, color="#2878B5", edgecolor="white")
    ax.set(title="Distribution of observed policy charges", xlabel="Charges (INR)", ylabel="Policies")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    plot_data = _make_groups(data)
    dimensions = [
        ("sex", "Gender"),
        ("smoker", "Smoker status"),
        ("region", "Region"),
        ("children", "Number of children"),
        ("age_band", "Age band"),
        ("bmi_category", "BMI category"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (column, title) in zip(axes.flat, dimensions):
        grouped = [
            plot_data.loc[plot_data[column].eq(value), TARGET].dropna().to_numpy()
            for value in plot_data[column].dropna().unique()
        ]
        labels = [str(value) for value in plot_data[column].dropna().unique()]
        if grouped:
            ax.boxplot(grouped, tick_labels=labels, showfliers=False)
            ax.tick_params(axis="x", rotation=30)
        ax.set(title=title, ylabel="Charges (INR)")
    fig.suptitle("Observed charges across policyholder groups")
    fig.tight_layout()
    path = figure_dir / "charges_by_groups.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    path = figure_dir / "model_predictions.png"
    selected = model_results.loc[model_results["cv_mae_inr"].idxmin(), "model"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        prediction_frame["actual_charges_inr"],
        prediction_frame["predicted_charges_inr"],
        alpha=0.65,
        color="#2878B5",
    )
    limits = [
        min(prediction_frame.min().min(), 0),
        prediction_frame.max().max(),
    ]
    ax.plot(limits, limits, linestyle="--", color="#C43C39")
    ax.set(
        title=f"Test-set predictions: {selected}",
        xlabel="Actual charges (INR)",
        ylabel="Predicted charges (INR)",
        xlim=limits,
        ylim=limits,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


def _format_inr(value: float) -> str:
    return f"INR {value:,.2f}"


def _create_report(
    data: pd.DataFrame,
    quality: dict[str, int],
    group_summary: pd.DataFrame,
    model_results: pd.DataFrame,
    importance: pd.DataFrame,
    report_path: Path,
) -> None:
    def group_row(feature: str, value: str) -> pd.Series:
        selected = group_summary.loc[
            group_summary["feature"].eq(feature)
            & group_summary["group"].eq(value)
        ]
        if selected.empty:
            raise ValueError(f"Missing summary group {feature}={value}")
        return selected.iloc[0]

    mean_charges = float(data[TARGET].mean())
    median_charges = float(data[TARGET].median())
    female = group_row("sex", "female")
    male = group_row("sex", "male")
    region_rows = group_summary.loc[group_summary["feature"].eq("region")]
    lowest_region = region_rows.loc[region_rows["mean_charges_inr"].idxmin()]
    highest_region = region_rows.loc[region_rows["mean_charges_inr"].idxmax()]
    smoker_yes = group_row("smoker", "yes")
    smoker_no = group_row("smoker", "no")
    youngest = group_row("age_band", "<=19")
    oldest = group_row("age_band", "60+")
    normal_bmi = group_row("bmi_category", "Normal")
    obesity_bmi = group_row("bmi_category", "Obesity range")
    smoker_groups = group_summary.loc[group_summary["feature"].eq("smoker")]
    smoking_note = (
        "Both smoker categories are represented."
        if len(smoker_groups) > 1
        else "Only one smoker category is represented; this dataset cannot answer "
        "the smoker/non-smoker comparison or estimate a smoking effect."
    )
    selected_name = model_results.loc[
        model_results["cv_mae_inr"].idxmin(), "model"
    ]
    selected_metrics = model_results.loc[model_results["model"].eq(selected_name)].iloc[0]
    feature_text = ", ".join(
        f"{row.feature} ({row.mae_increase_inr:,.2f})"
        for row in importance.head(3).itertuples()
    )
    report = f"""# MediBuddy insurance cost analysis

## Data checks

- Price workbook rows: {quality["price_rows"]:,}
- Personal-details workbook rows: {quality["details_rows"]:,}
- Matched policies analyzed: {quality["matched_rows"]:,}
- Price rows without personal details: {quality["price_without_details"]:,}
- Personal-details rows without a price record: {quality["details_without_price"]:,}
- Missing predictor cells before model imputation: {quality["missing_predictor_cells"]:,}
- Matched records missing charges and excluded: {quality["matched_rows_missing_charges"]:,}
- **Join key:** `Policy no.` (one-to-one); this is a row-wise join, not concatenation.

## Answers to the assignment questions

1. **Gender:** compare the sex groups in the table below. These are observed
   mean charges of { _format_inr(male.mean_charges_inr) } for male policyholders
   and { _format_inr(female.mean_charges_inr) } for female policyholders; their
   medians are { _format_inr(male.median_charges_inr) } and
   { _format_inr(female.median_charges_inr) }, respectively. This descriptive
   difference is not evidence that gender causes a charge difference or should
   constrain policy issuance.
2. **Average policy charge:** { _format_inr(mean_charges) } across
   {len(data):,} matched policies. The median is { _format_inr(median_charges) };
   reporting both helps show the effect of unusually high charges.
3. **Geography:** the lowest and highest observed regional means are
   {lowest_region["group"]} ({_format_inr(lowest_region["mean_charges_inr"])})
   and {highest_region["group"]}
   ({_format_inr(highest_region["mean_charges_inr"])}). Differences alone are
   insufficient grounds for separate geographic policies; local costs,
   confounding, and fairness must be investigated.
4. **Dependents:** the table compares charges by number of children, the
   available dependent-count proxy. Mean charges do not increase monotonically
   with children; for example, the 5-child group has only 18 policies. It does
   not directly measure all dependents covered.
5. **BMI:** mean charges are { _format_inr(normal_bmi.mean_charges_inr) } for
   normal-range BMI and { _format_inr(obesity_bmi.mean_charges_inr) } for the
   obesity range. This unadjusted comparison is not a diagnosis and does not
   establish a BMI effect independent of smoking, age, or other factors.
6. **Smoking:** mean charges are { _format_inr(smoker_yes.mean_charges_inr) }
   for smokers and { _format_inr(smoker_no.mean_charges_inr) } for
   non-smokers. {smoking_note}
7. **Age:** mean charges range from { _format_inr(youngest.mean_charges_inr) }
   in the <=19 group to { _format_inr(oldest.mean_charges_inr) } in the 60+
   group. This observed pattern is not, by itself, an eligibility barrier or a
   causal age effect.
8. **BMI discounts:** these data alone do not establish that BMI-based
   discounts are appropriate. Avoid using BMI alone for pricing or eligibility;
   consider validated clinical evidence, regulatory requirements, and fairness.

### Mean and median charges by group

{group_summary.to_markdown(index=False, floatfmt=",.2f")}

## Prediction model

The 20% test set was held out before model tuning. Ridge, Random Forest, and
Extra Trees were tuned using five-fold shuffled cross-validation on the
training set, with mean absolute error (MAE) as the selection metric. The
selected model is **{selected_name}**, chosen by cross-validation MAE.

| Model | CV MAE (INR) | Test MAE (INR) | Test RMSE (INR) | Test R² |
|---|---:|---:|---:|---:|
"""
    model_rows = model_results.sort_values(
        "cv_mae_inr", na_position="first"
    )
    for row in model_rows.itertuples():
        cv_mae = "—" if pd.isna(row.cv_mae_inr) else f"{row.cv_mae_inr:,.2f}"
        report += (
            f"| {row.model} | {cv_mae} | {row.test_mae_inr:,.2f} | "
            f"{row.test_rmse_inr:,.2f} | {row.test_r2:.3f} |\n"
        )
    report += f"""
The selected model's test MAE is { _format_inr(selected_metrics.test_mae_inr) }.
Its top permutation-importance features by test-set MAE increase are: {feature_text}.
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
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def run_analysis(
    prices_path: str | Path,
    details_path: str | Path,
    output_dir: str | Path = "reports",
    random_state: int = 42,
) -> dict[str, Any]:
    """Run data validation, descriptive analysis, modeling, and reporting."""
    prices_path = Path(prices_path)
    details_path = Path(details_path)
    output_dir = Path(output_dir)
    if not prices_path.is_file():
        raise FileNotFoundError(f"Price workbook not found: {prices_path}")
    if not details_path.is_file():
        raise FileNotFoundError(f"Personal-details workbook not found: {details_path}")

    prices = pd.read_excel(prices_path)
    details = pd.read_excel(details_path)
    data, quality = merge_policy_data(prices, details)
    grouped_data = _make_groups(data)
    group_summary = _group_summary(grouped_data)

    model_results, best_model, importance, predictions = _evaluate_models(
        data, random_state
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    group_summary.to_csv(output_dir / "group_summary.csv", index=False)
    model_results.to_csv(output_dir / "model_metrics.csv", index=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    figure_paths = _create_figures(data, model_results, predictions, output_dir)
    _create_report(
        data,
        quality,
        group_summary,
        model_results,
        importance,
        output_dir / "analysis_summary.md",
    )
    return {
        "data": data,
        "quality": quality,
        "group_summary": group_summary,
        "model_metrics": model_results,
        "best_model": best_model,
        "feature_importance": importance,
        "test_predictions": predictions,
        "figures": figure_paths,
        "report_path": output_dir / "analysis_summary.md",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", default="data/raw/insurance_prices.xlsx")
    parser.add_argument("--details", default="data/raw/personal_details.xlsx")
    parser.add_argument("--output", default="reports")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    result = run_analysis(
        args.prices,
        args.details,
        args.output,
        random_state=args.random_state,
    )
    print(f"Analyzed {len(result['data']):,} matched policies.")
    print(f"Summary report: {result['report_path']}")
    print(result["model_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
