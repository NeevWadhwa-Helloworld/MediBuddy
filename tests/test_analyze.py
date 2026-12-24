import pandas as pd
import pytest

from src.analyze import merge_policy_data


def test_merge_uses_policy_number_and_reports_unmatched_rows():
    prices = pd.DataFrame(
        {
            "Policy no.": ["P-1", "P-2"],
            "age": [30, 40],
            "sex": ["female", "male"],
            "bmi": [25.0, 30.0],
            "charges in INR": [1000.0, 2000.0],
        }
    )
    details = pd.DataFrame(
        {
            "Policy no.": ["P-2", "P-3"],
            "children": [1, 2],
            "smoker": ["no", "yes"],
            "region": ["north", "south"],
        }
    )

    data, quality = merge_policy_data(prices, details)

    assert data["policy_no"].tolist() == ["P-2"]
    assert data["charges"].tolist() == [2000.0]
    assert quality["matched_rows"] == 1
    assert quality["price_without_details"] == 1
    assert quality["details_without_price"] == 1


@pytest.mark.parametrize("duplicate_source", ["price", "details"])
def test_merge_rejects_duplicate_policy_numbers(duplicate_source):
    prices = pd.DataFrame(
        {
            "Policy no.": ["P-1", "P-1"],
            "age": [30, 31],
            "sex": ["female", "male"],
            "bmi": [25.0, 26.0],
            "charges in INR": [1000.0, 1100.0],
        }
    )
    details = pd.DataFrame(
        {
            "Policy no.": ["P-1"],
            "children": [0],
            "smoker": ["no"],
            "region": ["north"],
        }
    )
    if duplicate_source == "details":
        prices = prices.iloc[[0]].copy()
        details = pd.concat([details, details], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate policy numbers"):
        merge_policy_data(prices, details)
