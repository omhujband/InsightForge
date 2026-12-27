"""Plotly helpers: brand theme and automatic chart choice from a result's shape."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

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
