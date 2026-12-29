"""Plotly helpers: brand theme and automatic chart choice from a result's shape."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

import analytics as A

TEMPLATE = "terracotta_cream"
_PALETTE = ["#A6533C", "#C77D68", "#D7B98F", "#78866B", "#8F6B55"]


def register_template() -> None:
    if TEMPLATE in pio.templates:
        return
    t = go.layout.Template(pio.templates["plotly_white"])
    t.layout.update(paper_bgcolor="#FBF7F0", plot_bgcolor="#FBF7F0", font={"color": "#382E2A"},
                    colorway=_PALETTE, xaxis={"gridcolor": "#E7DCCE"}, yaxis={"gridcolor": "#E7DCCE"})
    pio.templates[TEMPLATE] = t


def waterfall(labels, changes, start, end, start_label, end_label, max_bars=8):
    """Bridge from one total to another. Keeps the largest movers and groups the rest as 'Other'."""
    register_template()
    steps = [(str(k), float(x)) for k, x in zip(labels, changes)]
    if len(steps) > max_bars:
        keep = set(sorted(range(len(steps)), key=lambda i: -abs(steps[i][1]))[:max_bars])
        rest = sum(x for i, (_, x) in enumerate(steps) if i not in keep)
        steps = [s for i, s in enumerate(steps) if i in keep] + [(f"Other ({len(steps) - max_bars})", rest)]
    x = list(range(len(steps) + 2))  # numeric positions, so equal-looking names are never merged
    fig = go.Figure(go.Waterfall(
        x=x, y=[start, *(s[1] for s in steps), end], measure=["absolute", *["relative"] * len(steps), "total"],
        text=[f"{start:,.6g}", *(f"{s[1]:+,.6g}" for s in steps), f"{end:,.6g}"], textposition="outside",
        hovertext=[start_label, *(s[0] for s in steps), end_label], hovertemplate="%{hovertext}: %{text}<extra></extra>",
        increasing={"marker": {"color": "#78866B"}}, decreasing={"marker": {"color": "#A6533C"}},
        totals={"marker": {"color": "#D7B98F"}}, connector={"line": {"color": "#8F6B55", "width": 1}}))
    fig.update_layout(template=TEMPLATE, showlegend=False, margin={"t": 30})
    fig.update_xaxes(tickvals=x, ticktext=[start_label, *(s[0] for s in steps), end_label])
    return fig


AGGS = {"Total": "sum", "Average": "mean", "Median": "median", "Lowest": "min", "Highest": "max"}
PERIODS = {"Month": "M", "Day": "D", "Week": "W", "Quarter": "Q", "Year": "Y"}


def custom_chart(df: pd.DataFrame, kind: str, x: str, y: str | None = None, agg: str = "Total",
                 split: str | None = None, period: str | None = None):
    """Chart builder. y=None means row count; `period` is set only when x is a date.
    Returns (figure or None, notes to show under it)."""
    register_template()
    notes: list[str] = []
    # internal names, so a column called e.g. "Count" can never collide
    d = pd.DataFrame({"x": A.naive_dates(df, x) if period else df[x]}, index=df.index)
    if y:
        d["y"] = pd.to_numeric(df[y], errors="coerce")
    if split:
        d["s"] = A.clean_labels(df[split])
    d = d.dropna(subset=[c for c in ("x", "y") if c in d and (c == "y" or period or kind in ("Scatter", "Histogram"))])
    if len(d) < len(df):
        notes.append(f"{len(df) - len(d):,} row(s) with a missing value are left out.")
    if d.empty:
        return None, ["There are no values to chart."]
    color = "s" if split else None
    labels = {"x": x, "y": y or "Row count", "s": split or ""}

    if kind in ("Scatter", "Histogram"):
        if kind == "Scatter" and len(d) > 5000:
            d = d.sample(5000, random_state=0)
            notes.append("Showing a random sample of 5,000 points.")
        draw = px.scatter if kind == "Scatter" else px.histogram
        args = {"y": "y"} if kind == "Scatter" else {}
        return draw(d, x="x", color=color, labels=labels, template=TEMPLATE, **args), notes

    if kind == "Box":
        if x == y:  # no grouping chosen: one box for the whole column
            return px.box(d, y="y", color=color, labels=labels, template=TEMPLATE), notes
        d["x"] = A.clean_labels(d["x"])
        top = d["x"].value_counts().head(15)
        if d["x"].nunique() > len(top):
            notes.append("Showing the 15 groups with the most rows.")
        d = d[d["x"].isin(top.index)]
        return px.box(d, x="x", y="y", color=color, labels=labels, template=TEMPLATE), notes

    how = AGGS[agg] if y else "size"
    keys = ["x", "s"] if split else ["x"]
    numeric = pd.api.types.is_numeric_dtype(df[x]) and not pd.api.types.is_bool_dtype(df[x])
    if period:
        code = PERIODS[period]
        d["x"] = d["x"].dt.to_period(code)
    elif numeric:
        d["x"] = d["x"].astype(object).where(d["x"].notna(), "(missing)")
    else:
        d["x"] = A.clean_labels(d["x"])  # before grouping, so " North" and "North" are one group
    grouped = d.groupby(keys)
    out = grouped.size() if not y else grouped["y"].agg(how)
    out = out.rename("y").reset_index()
    label = "Row count" if not y else f"{agg} {y}"
    labels["y"] = label

    if period:
        every = pd.period_range(out["x"].min(), out["x"].max(), freq=code)
        table = out.set_index(keys)["y"]
        table = table.unstack("s") if split else table.to_frame()
        table = table.reindex(every)
        if how in ("sum", "size"):
            table = table.fillna(0)  # a period with no rows is a real zero for totals and counts
        table.index = pd.Index(every.to_timestamp(), name="x")
        out = (table.stack() if split else table["y"]).rename("y").reset_index()
    else:
        if numeric:  # keep number order, with missing values last
            order = sorted(out["x"].unique(), key=lambda v: (isinstance(v, str), 0 if isinstance(v, str) else v))
        else:
            order = list(out.groupby("x")["y"].agg("sum" if how in ("sum", "size") else "mean")
                         .sort_values(ascending=False).index)

    if kind == "Pie":
        if (out["y"] < 0).any():
            return None, ["A pie chart cannot show negative totals. Use a bar chart instead."]
        if not out["y"].sum() > 0:
            return None, ["All totals are zero, so there is nothing to divide into slices."]
        out = out.set_index("x").loc[order].reset_index()
        if len(out) > 8:
            rest = pd.DataFrame({"x": [f"All others ({len(out) - 7})"], "y": [out["y"].iloc[7:].sum()]})
            out = pd.concat([out.head(7), rest], ignore_index=True)
        out["x"] = out["x"].astype(str)
        fig = px.pie(out, names="x", values="y", labels=labels, template=TEMPLATE)
        fig.update_traces(sort=False, textinfo="percent+label")
        return fig, notes

    if not period:
        if kind == "Bar" and len(order) > 20 and not numeric:
            notes.append("Showing the 20 highest groups.")
            order = order[:20]
            out = out[out["x"].isin(order)]
        out = out.set_index("x").loc[order].reset_index()
        out["x"] = out["x"].astype(str)
    if kind == "Bar":
        fig = px.bar(out, x="x", y="y", color=color, barmode="group", labels=labels, template=TEMPLATE)
    else:
        fig = px.line(out, x="x", y="y", color=color, markers=True, labels=labels, template=TEMPLATE)
    if not period:
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=[str(v) for v in order])
    return fig, notes


def auto_chart(df: pd.DataFrame):
    """Pick a sensible chart from the result's shape (no LLM guess). None if not chartable."""
    if not isinstance(df, pd.DataFrame) or df.empty or df.shape[1] < 1:
        return None
    register_template()
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not nums:
        return None
    first = df.columns[0]
    d = df.head(40)
    if first in nums and len(nums) == 1:
        return px.histogram(df, x=first, template=TEMPLATE)
    others = [c for c in nums if c != first]
    if not others:
        return None
    x = first
    if pd.api.types.is_datetime64_any_dtype(df[x]) or "date" in str(x).lower():
        return px.line(df.sort_values(x), x=x, y=others[:3], template=TEMPLATE, markers=True)
    if x in nums:
        return px.scatter(df, x=x, y=others[0], template=TEMPLATE)
    return px.bar(d, x=x, y=others[:3], barmode="group", template=TEMPLATE)
