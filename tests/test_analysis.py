"""Period comparison, price-volume-mix, growth, 80/20, segments and what-if."""
import pandas as pd
import pytest

import analytics as A
from summary import build_summary


def two_months(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "item", "units", "revenue"])
    df["date"] = pd.to_datetime(df["date"])
    return df


JAN, FEB = "2026-01-10", "2026-02-10"


def split(rows):
    df = two_months(rows)
    periods = A.list_periods(df, "date", "M")[0]
    return A.price_volume_mix(df, "date", "revenue", "units", "item", "M", periods[0], periods[1])


@pytest.mark.parametrize("rows, expected", [
    ([(JAN, "a", 10, 100), (FEB, "a", 10, 120)], {"price": 20, "volume": 0, "mix": 0}),
    ([(JAN, "a", 10, 100), (FEB, "a", 20, 200)], {"price": 0, "volume": 100, "mix": 0}),
    ([(JAN, "a", 10, 100), (JAN, "b", 10, 50), (FEB, "a", 15, 150), (FEB, "b", 5, 25)],
     {"price": 0, "volume": 0, "mix": 25}),
])
def test_price_volume_mix_puts_the_change_in_the_right_place(rows, expected):
    result = split(rows)
    for effect, value in expected.items():
        assert result[effect] == pytest.approx(value)


def test_period_comparison_adds_up(sales):
    periods = A.list_periods(sales, "order_date", "M")[0]
    result = A.compare_periods(sales, "order_date", "revenue", "M", periods[-2], periods[-1])
    assert result["current"] == pytest.approx(sales.loc[sales.order_date.str.startswith("2025-12"), "revenue"].sum())
    for _, table in result["tables"]:
        assert table["change"].sum() == pytest.approx(result["change"])


def test_partly_covered_months_are_found():
    dates = pd.Series(pd.date_range("2026-01-15", "2026-06-10"))
    assert [str(p) for p in A.incomplete_periods(dates, "MS")] == ["2026-01", "2026-06"]
    full = pd.Series(pd.date_range("2026-01-01", "2026-06-30"))
    assert A.incomplete_periods(full, "MS") == []


def test_growth_percentages():
    series = pd.Series([100.0, 110.0, 99.0])
    assert A.growth_pct(series, 1).tolist()[1:] == pytest.approx([10.0, -10.0])


def test_pareto_classes():
    table, info = A.pareto(pd.DataFrame({"p": ["a", "b", "c"], "v": [80, 15, 5]}), "p", "v")
    assert table["Class"].tolist() == ["A", "B", "C"]
    assert info["top"] == 1


def test_identical_customers_get_identical_scores():
    df = pd.DataFrame({"customer": [f"c{i}" for i in range(12)], "date": "2026-01-01", "amount": 5})
    table, _, _ = A.customer_segments(df, "customer", "date", "amount")
    assert len(table[["R", "F", "M"]].drop_duplicates()) == 1


def test_what_if_effects_and_break_even():
    result = A.what_if(1000, 100, 10, 20)
    assert result["after"] == pytest.approx(1320)
    assert result["change"] == pytest.approx(result["price_effect"] + result["qty_effect"] + result["combined_effect"])
    level = A.what_if(1000, 100, 10, 0)["breakeven_qty_pct"]
    assert A.what_if(1000, 100, 10, level)["after"] == pytest.approx(1000)


def test_summary_works_on_data_without_numbers_or_dates():
    result = build_summary(pd.DataFrame({"a": ["x", "y"]}), {})
    assert result["findings"] and result["actions"]
