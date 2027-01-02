"""Executive summary and recommendations for the report, built from computed figures only."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import analytics as A


def _main_metric(df) -> str | None:
    cols = [label.split(" ", 1)[1] for label, _ in A.kpi_candidates(df)]
    return next((c for c in cols if re.search(r"revenue|sales|amount", c, re.I)), cols[0] if cols else None)


def _short(text: str, limit=220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def build_summary(df: pd.DataFrame, items: dict) -> dict:
    """{"findings": [...], "actions": [...]} from the data and the sections chosen for the report."""
    findings, actions = [], []
    quality = A.quality_report(df)
    findings.append(f"The data has {len(df):,} rows and {df.shape[1]} columns. Data quality score: "
                    f"{quality['score']}/100 ({quality['grade']}).")

    metric = _main_metric(df)
    dates = [c for c, r in A.infer_roles(df).items() if r == "datetime"]
    if metric:
        total = A.metric_agg(metric) == "sum"
        values = pd.to_numeric(df[metric], errors="coerce")
        findings.append(f"{'Total' if total else 'Average'} {metric}: {values.sum() if total else values.mean():,.2f}.")
    if metric and dates:
        d = A.naive_dates(df, dates[0])
        if not d.dropna().empty:
            months = pd.period_range(d.min(), d.max(), freq="M")
            s = A.monthly_values(df, d, metric, months).where(~months.isin(list(A.partial_months(d))))
            full = s.dropna()
            if len(full):
                last = full.index[-1]
                mom, yoy = A.growth_pct(s, 1).get(last), A.growth_pct(s, 12).get(last)
                parts = [f"{mom:+.1f}% on the month before"] if pd.notna(mom) else []
                parts += [f"{yoy:+.1f}% on the same month a year earlier"] if pd.notna(yoy) else []
                if parts:
                    findings.append(f"In {last.start_time:%b %Y} (latest complete month), {metric} was "
                                    f"{full.iloc[-1]:,.0f}: {' and '.join(parts)}.")
                if pd.notna(mom) and mom <= -5:
                    actions.append(f"Find out why {metric} fell {abs(mom):.1f}% in {last.start_time:%b %Y}: compare "
                                   "the two months in Root Cause.")

    if metric and A.metric_agg(metric) == "sum":
        names = [c for c in A.item_columns(df) if re.search(r"product|item|sku|categor|customer", c, re.I)]
        if names:
            table, s = A.pareto(df, names[0], metric)
            if table is not None and s["items"] >= 5:
                findings.append(f"{s['top']:,} of {s['items']:,} values of {names[0]} bring in {s['top_share']:.0f}% "
                                f"of {metric}. The largest is {table.iloc[0, 0]} ({table.iloc[0]['Share %']:.0f}%).")
                if s["top_pct"] <= 50:
                    actions.append(f"Protect the leading {names[0]} values, starting with {table.iloc[0, 0]}: "
                                   "a problem with them would hit the total hardest.")

    rc = items.get("root_cause") or {}
    bridge = rc.get("bridge")
    if bridge:
        steps = sorted(zip(bridge["labels"], bridge["changes"]), key=lambda x: x[1])
        text = (f"{bridge['title']}: {bridge['start']:,.0f} ({bridge['start_label']}) to "
                f"{bridge['end']:,.0f} ({bridge['end_label']}).")
        if steps and steps[-1][1] > 0:
            text += f" Largest rise: {steps[-1][0]} ({steps[-1][1]:+,.0f})."
        if steps and steps[0][1] < 0:
            text += f" Largest fall: {steps[0][0]} ({steps[0][1]:+,.0f})."
            actions.append(f"Look into {steps[0][0]}, which fell by {abs(steps[0][1]):,.0f} between "
                           f"{bridge['start_label']} and {bridge['end_label']}.")
        findings.append(text)

    fc = items.get("forecast")
    if fc:
        h = fc["horizon"]
        ahead, recent = float(fc["fdf"]["yhat"].mean()), float(fc["ser"].iloc[-h:].mean())
        change = f" ({(ahead - recent) / abs(recent):+.1%})" if recent and np.isfinite(recent) else ""
        rating = fc["checks"]["rating"]
        findings.append(f"Forecast of {fc['target']}: an average of {ahead:,.0f} per period over the next {h}, "
                        f"against {recent:,.0f} recently{change}. Reliability: {rating}.")
        if rating == "Low":
            actions.append(f"Do not set budgets or stock from the {fc['target']} forecast alone; its reliability is "
                           "Low. More history or a coarser frequency may help.")
        elif recent and (ahead - recent) / abs(recent) <= -0.05:
            actions.append(f"Plan for lower {fc['target']} in the coming periods, and review it as new data arrives.")

    for o in items.get("analyses", [])[-3:]:
        match = re.search(r"\*\*Answer:?\*\*:?\s*(.+)", o.insights or "")
        if match:
            findings.append(f"Asked \"{_short(o.question, 90)}\" (AI reading): {_short(match.group(1))}")

    duplicates = int(df.duplicated().sum())
    if duplicates:
        actions.append(f"Remove the {duplicates:,} duplicate rows in Cleaning before relying on the totals.")
    elif quality["score"] < 90:
        worst = quality["checks"].sort_values("Score").iloc[0]
        actions.append(f"Clean the data before acting on these figures ({worst['Check'].lower()}: {worst['Found']}).")
    if not actions:
        actions.append("No urgent action stands out from these figures. Keep tracking them as new data arrives.")
    return {"findings": findings, "actions": actions[:5]}
