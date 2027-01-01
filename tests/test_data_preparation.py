"""Column roles, user-chosen types, cleaning, data quality and caching."""
import pandas as pd

import analytics as A


def messy() -> pd.DataFrame:
    return pd.DataFrame({"city": ["Pune", "pune", " Pune ", "Pune", "Delhi"] * 4,
                         "amount": ["10", "20", "x", "40", "50"] * 4,
                         "price": [10, 11, 12, 13, 999] * 4})


def test_user_types_convert_values_without_touching_the_original():
    df = pd.DataFrame({"amt": ["₹1,200", "300", "x"], "year": [2024, 2025, 2026]})
    out, notes = A.apply_column_types(df, {"amt": "numeric", "year": "datetime"})
    assert out["amt"].tolist()[:2] == [1200, 300]
    assert out["year"].dt.year.tolist() == [2024, 2025, 2026]
    assert len(notes) == 1  # the "x" is reported
    assert df["amt"].tolist() == ["₹1,200", "300", "x"]


def test_impossible_type_change_is_refused():
    out, notes = A.apply_column_types(pd.DataFrame({"name": ["a", "b"]}), {"name": "numeric"})
    assert "name" not in out.attrs["role_overrides"]
    assert notes


def test_spelling_and_outlier_cleaning():
    out, _ = A.apply_cleaning(messy(), ["strip", "case", "cap_outliers"])
    assert sorted(out["city"].unique()) == ["Delhi", "Pune"]
    assert out["price"].max() < 999


def test_quality_score_rates_messy_data_lower_than_tidy_data():
    tidy = pd.DataFrame({"city": ["Pune", "Delhi"], "qty": [1, 2]})
    assert A.quality_report(tidy)["score"] == 100
    assert A.quality_report(messy())["score"] < 100


def test_cache_notices_changes_and_cannot_be_altered_by_callers():
    df = messy()
    first = A.quality_report(df)
    first["checks"].loc[0, "Score"] = -1
    assert A.quality_report(df)["checks"].loc[0, "Score"] != -1
    changed = df.copy()
    changed.loc[0, "price"] = 10_000
    assert A.fingerprint(changed) != A.fingerprint(df)
