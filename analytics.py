"""Deterministic data logic: loading, profiling, KPIs, cleaning, relationships, forecasting."""
from __future__ import annotations

import copy
import functools
import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

_DATE_RE = re.compile(r"^\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")
_ID_NAME_RE = re.compile(r"(^|[_\s])(id|uuid|guid|key|idx|index|ref)$|^(id|uuid)[_\s]", re.I)
_MEAN_RE = re.compile(r"price|rate|rating|score|age|discount|percent|ratio|margin|temperature", re.I)
_SUM_RE = re.compile(r"revenue|sales|amount|profit|cost|total|quantity|qty|units|spend|income|expense|orders|count", re.I)
_PLACEHOLDERS = {"", "n/a", "na", "null", "none", "nan", "?", "#n/a", "missing"}

TABULAR_EXT = (".csv", ".xlsx", ".xls", ".json")
DOC_EXT = (".pdf", ".txt")


# ----------------------------------------------------------------------------- loading
# ----------------------------------------------------------------------------- caching
def fingerprint(df: pd.DataFrame) -> tuple:
    """Changes whenever any value, column name, type or user-chosen column type changes."""
    try:
        rows = pd.util.hash_pandas_object(df, index=False)
    except TypeError:  # unhashable cells, e.g. nested lists from JSON
        rows = pd.util.hash_pandas_object(df.astype(str), index=False)
    return (tuple(map(str, df.columns)), tuple(map(str, df.dtypes)), repr(df.attrs.get("role_overrides")),
            hashlib.blake2b(rows.to_numpy().tobytes()).digest())


def _remember(fn, size=8):
    """Reuse the result for identical data: every tab reruns on each click, and some checks take seconds."""
    cache, lock = OrderedDict(), threading.Lock()

    @functools.wraps(fn)
    def run(df):
        key = fingerprint(df)
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return copy.deepcopy(cache[key])
        result = fn(df)
        with lock:
            cache[key] = result
            while len(cache) > size:
                cache.popitem(last=False)
        return copy.deepcopy(result)

    return run


def excel_sheets(data: bytes) -> list[str]:
    with pd.ExcelFile(BytesIO(data)) as book:
        return [str(s) for s in book.sheet_names]


def load_file(name: str, data: bytes, sheet: str | None = None) -> pd.DataFrame:
    ext = Path(name).suffix.lower()
    if ext == ".csv":
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(BytesIO(data), encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Could not decode the CSV file.")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(BytesIO(data), sheet_name=0 if sheet is None else sheet)
    elif ext == ".json":
        try:
            df = pd.read_json(BytesIO(data))
        except ValueError:
            df = pd.read_json(BytesIO(data), lines=True)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    if df.empty:
        raise ValueError(f"The {'file' if sheet is None else 'sheet'} contains no rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def is_text(s: pd.Series) -> bool:
    return (pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)) and not pd.api.types.is_bool_dtype(s)


def as_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce", format="mixed")


# ----------------------------------------------------------------------------- user-chosen column types
TYPE_ROLES = {"ID": "id", "Number": "numeric", "Date": "datetime", "Category": "categorical"}


def _to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[,\s$₹€£%]", "", regex=True), errors="coerce")


def _to_date(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):  # only years (2024) or 20240105, never epoch nanoseconds
        s = s.where(s % 1 == 0).astype("Int64").astype(str)
        s = s.where(s.str.len().isin([4, 8]))
    return pd.to_datetime(s, errors="coerce", format="mixed")


def apply_column_types(df: pd.DataFrame, types: dict | None):
    """Apply the user's column types to a copy. Returns (df, warnings); infer_roles honours them."""
    types = {c: r for c, r in (types or {}).items() if c in df.columns}
    if not types:
        return df, []
    out, applied, notes = df.copy(), {}, []
    for c, role in types.items():
        s = out[c]
        if role in ("numeric", "datetime"):
            word = "number" if role == "numeric" else "date"
            if role == "datetime":
                conv = _to_date(s)
            elif pd.api.types.is_bool_dtype(s):
                conv = s.astype(int)
            else:
                conv = s if pd.api.types.is_numeric_dtype(s) else _to_number(s)
            if s.notna().any() and not conv.notna().any():
                notes.append(f"'{c}': no value can be read as a {word}, so its type is unchanged.")
                continue
            lost = int(conv.isna().sum() - s.isna().sum())
            if lost:
                notes.append(f"'{c}': {lost:,} value(s) are not a valid {word} and now count as missing.")
            out[c] = conv
        applied[c] = role
    out.attrs["role_overrides"] = {**df.attrs.get("role_overrides", {}), **applied}
    return out, notes


# ----------------------------------------------------------------------------- profiling
def infer_roles(df: pd.DataFrame) -> dict[str, str]:
    """Classify each column: id | numeric | datetime | categorical | text | boolean."""
    roles: dict[str, str] = {}
    for c in df.columns:
        s, nn = df[c], df[c].dropna()
        if pd.api.types.is_bool_dtype(s):
            roles[c] = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(s):
            roles[c] = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            ratio = nn.nunique() / max(len(nn), 1)
            is_int = pd.api.types.is_integer_dtype(s) or (len(nn) > 0 and bool((nn % 1 == 0).all()))
            if _ID_NAME_RE.search(str(c)) or (is_int and ratio > 0.98 and len(nn) > 20):
                roles[c] = "id"
            else:
                roles[c] = "numeric"
        else:
            sample = nn.astype(str).head(200)
            if len(sample) and sample.str.match(_DATE_RE).mean() >= 0.9:
                roles[c] = "datetime"
            elif _ID_NAME_RE.search(str(c)):
                roles[c] = "id"
            elif nn.nunique() <= max(50, 0.05 * len(nn)):
                roles[c] = "categorical"
            else:
                roles[c] = "text"
    roles.update({c: r for c, r in df.attrs.get("role_overrides", {}).items() if c in roles})
    return roles


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    roles = infer_roles(df)
    rows = []
    for c in df.columns:
        s = df[c]
        ex = s.dropna().iloc[0] if s.notna().any() else ""
        rows.append({"Column": c, "Role": roles[c], "Dtype": str(s.dtype),
                     "Non-null": int(s.notna().sum()), "Missing": int(s.isna().sum()),
                     "Missing %": round(100 * s.isna().mean(), 1), "Unique": int(s.nunique()),
                     "Example": str(ex)[:40]})
    return pd.DataFrame(rows)


def kpi_candidates(df: pd.DataFrame, max_n: int = 4) -> list[tuple[str, float]]:
    """Pick meaningful KPIs: skip identifiers; sum money/volume columns, average rates."""
    nums = [c for c, r in infer_roles(df).items() if r == "numeric"]
    nums.sort(key=lambda c: (0 if _SUM_RE.search(c) and not _MEAN_RE.search(c) else 1))
    out = []
    for c in nums[:max_n]:
        if _SUM_RE.search(c) and not _MEAN_RE.search(c):
            out.append((f"Total {c}", float(df[c].sum())))
        else:
            out.append((f"Avg {c}", float(df[c].mean())))
    return out


def _col_summary(s: pd.Series, role: str) -> str:
    miss = int(s.isna().sum())
    if role in ("numeric", "id") and pd.api.types.is_numeric_dtype(s):
        d = f"min={s.min():.4g}, mean={s.mean():.4g}, max={s.max():.4g}"
    elif role == "datetime":
        dt = pd.to_datetime(s, errors="coerce", format="mixed")
        d = f"range={dt.min()}..{dt.max()}"
    elif role in ("categorical", "boolean"):
        d = "top=" + ", ".join(f"{k}({v})" for k, v in s.astype(str).value_counts().head(5).items())
    else:
        d = f"e.g. {str(s.dropna().iloc[0])[:40]!r}" if s.notna().any() else "empty"
    return f"{d}; missing={miss}"


def dataset_brief(df: pd.DataFrame, max_cols: int = 40, sample_rows: int = 5) -> str:
    """Compact text description of a dataset, used in LLM prompts."""
    roles = infer_roles(df)
    lines = [f"Rows: {len(df)}; Columns: {df.shape[1]}"]
    for c in list(df.columns)[:max_cols]:
        lines.append(f"- {c} [{df[c].dtype}, {roles[c]}]: {_col_summary(df[c], roles[c])}")
    sample = df.iloc[:sample_rows, :15].to_string(max_colwidth=30)
    return "\n".join(lines) + f"\nSample rows:\n{sample}"


# ----------------------------------------------------------------------------- statistics
def outliers_iqr(s: pd.Series, k: float = 1.5):
    s = pd.to_numeric(s, errors="coerce")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return q1, q3, lo, hi, (s < lo) | (s > hi)


# ----------------------------------------------------------------------------- period comparison (root cause)
PERIODS = {"Month": "M", "Quarter": "Q", "Year": "Y", "Week": "W"}


def is_additive(col: str) -> bool:
    """False for prices, rates, ratings etc., where adding up rows means nothing."""
    return not _MEAN_RE.search(col)


def period_label(p: pd.Period, code: str) -> str:
    if code == "Q":
        return f"Q{p.quarter} {p.year}"
    return {"M": f"{p.start_time:%b %Y}", "Y": str(p.year), "W": f"week of {p.start_time:%d %b %Y}"}[code]


def _periods_of(dates: pd.Series, code: str) -> pd.Series:
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    return dates.dt.to_period(code)


def list_periods(df: pd.DataFrame, date_col: str, code: str):
    """(every period from first to last date, the set only partly covered by the data)."""
    dates = as_datetime(df, date_col).dropna()
    if dates.empty:
        return [], set()
    keys = _periods_of(dates, code)
    return list(pd.period_range(keys.min(), keys.max())), set(incomplete_periods(dates, code))


def compare_periods(df, date_col, target, code, previous, current, max_groups=50) -> dict:
    """Split the change in a metric's total between two periods by every category-like column."""
    roles = infer_roles(df)
    dates = as_datetime(df, date_col)
    values = pd.to_numeric(df[target], errors="coerce")
    ok = dates.notna() & values.notna()
    keys, values = _periods_of(dates[ok], code), values[ok]
    before, after = keys == previous, keys == current
    prev_total, cur_total = float(values[before].sum()), float(values[after].sum())
    change = cur_total - prev_total
    found = []
    for dim, role in roles.items():
        if dim == target or role not in ("categorical", "text") or not 2 <= df[dim].nunique() <= max_groups:
            continue
        g = df.loc[ok, dim].astype(object).where(df.loc[ok, dim].notna(), "(missing)").astype(str)
        t = pd.DataFrame({"previous": values[before].groupby(g[before]).sum(),
                          "current": values[after].groupby(g[after]).sum()}).fillna(0.0)
        if t.empty:
            continue
        t["change"] = t["current"] - t["previous"]
        t["change %"] = (t["change"] / t["previous"].abs().where(t["previous"] != 0) * 100).round(1)
        t["share of total change %"] = (t["change"] / change * 100).round(1) if abs(change) > 1e-9 else float("nan")
        # how far the change is from every group moving in proportion to its earlier size
        expected = t["previous"] * change / prev_total if prev_total else 0
        score = float((t["change"] - expected).abs().sum())
        t = t.sort_values("change", ascending=change < 0)  # biggest drivers of the movement first
        found.append((score, dim, t.rename_axis(dim).reset_index()))
    found.sort(key=lambda x: -x[0])
    return {"previous": prev_total, "current": cur_total, "change": change,
            "pct": change / abs(prev_total) * 100 if prev_total else None,
            "rows": (int(before.sum()), int(after.sum())), "skipped": int((~ok).sum()),
            "tables": [(dim, t) for _, dim, t in found]}


def comparison_text(cmp: dict, target: str, prev_label: str, cur_label: str) -> str:
    """Plain-text facts from compare_periods, for the AI prompt and reports."""
    pct = "" if cmp["pct"] is None else f", {cmp['pct']:+.1f}%"
    out = [f"Period comparison, total {target}: {prev_label}={cmp['previous']:.6g} ({cmp['rows'][0]} rows) -> "
           f"{cur_label}={cmp['current']:.6g} ({cmp['rows'][1]} rows), change {cmp['change']:+.6g}{pct}"]
    for dim, t in cmp["tables"][:4]:
        parts = [f"{r[0]} {r[3]:+.6g}" for r in t.head(3).itertuples(index=False, name=None)]
        worst = t.iloc[-1]
        if len(t) > 3 and worst["change"] * cmp["change"] < 0:
            parts.append(f"offset by {worst[dim]} {worst['change']:+.6g}")
        out.append(f"  Change by {dim}: " + ", ".join(parts))
    return "\n".join(out)


# ----------------------------------------------------------------------------- price / volume / mix
_QTY_RE = re.compile(r"qty|quantit|units|volume|pieces|^unit$", re.I)
_ITEM_RES = (re.compile(r"product|item|sku", re.I), re.compile(r"categor", re.I))


def is_quantity(col: str) -> bool:
    return bool(_QTY_RE.search(col)) and is_additive(col)


def item_columns(df: pd.DataFrame, max_items=500) -> list[str]:
    """Columns that can name what was sold, most product-like first."""
    cols = [c for c, r in infer_roles(df).items() if r in ("categorical", "text") and 2 <= df[c].nunique() <= max_items]
    return sorted(cols, key=lambda c: next((i for i, rx in enumerate(_ITEM_RES) if rx.search(c)), len(_ITEM_RES)))


def price_volume_mix(df, date_col, revenue, quantity, item, code, previous, current) -> dict | None:
    """Split a revenue change into price, volume and mix. Price = average revenue per unit of each item.
    The effects add up exactly to the change. None if no item was sold in both periods."""
    dates = as_datetime(df, date_col)
    r, q = (pd.to_numeric(df[c], errors="coerce") for c in (revenue, quantity))
    ok = dates.notna() & r.notna() & q.notna()
    keys = _periods_of(dates[ok], code)
    names = df.loc[ok, item].astype(object).where(df.loc[ok, item].notna(), "(missing)").astype(str)

    def totals(period):
        m = keys == period
        return pd.DataFrame({"r": r[ok][m], "q": q[ok][m]}).groupby(names[m]).sum()

    t = totals(previous).join(totals(current), how="outer", lsuffix="0", rsuffix="1").fillna(0.0)
    both = (t["q0"] > 0) & (t["q1"] > 0)  # only these have a price in both periods
    if not both.any():
        return None
    c = t[both]
    p0, p1 = c["r0"] / c["q0"], c["r1"] / c["q1"]
    s0, s1 = c["q0"] / c["q0"].sum(), c["q1"] / c["q1"].sum()
    Q0, Q1 = c["q0"].sum(), c["q1"].sum()
    out = pd.DataFrame({"units before": t["q0"], "units after": t["q1"],
                        "price before": t["r0"] / t["q0"].where(t["q0"] > 0),
                        "price after": t["r1"] / t["q1"].where(t["q1"] > 0),
                        "volume": s0 * (Q1 - Q0) * p0, "mix": (s1 - s0) * Q1 * p0, "price": c["q1"] * (p1 - p0),
                        "new / dropped": (t["r1"] - t["r0"]).where(~both)}).reindex(t.index)
    effects = ["volume", "mix", "price", "new / dropped"]
    out[effects] = out[effects].fillna(0.0)
    out["total change"] = t["r1"] - t["r0"]
    out = out.sort_values("total change", key=abs, ascending=False)
    return {**{k: float(out[k].sum()) for k in effects}, "change": float(out["total change"].sum()),
            "previous": float(t["r0"].sum()), "skipped": int((~ok).sum()), "table": out.round(2).rename_axis(item).reset_index()}


def pvm_text(p: dict, revenue: str, quantity: str, item: str) -> str:
    extra = f", new/dropped items {p['new / dropped']:+.6g}" if abs(p["new / dropped"]) > 1e-9 else ""
    return (f"Price-volume-mix of the {revenue} change {p['change']:+.6g} (units={quantity}, items={item}; price = "
            f"average {revenue} per unit, so it includes discounts). All effects are amounts of {revenue}, not unit counts: volume {p['volume']:+.6g}, "
            f"mix {p['mix']:+.6g}, price {p['price']:+.6g}{extra}")


def method_notes(evidence: str) -> str:
    """How the numbers in this evidence were calculated (written by code, not by the AI)."""
    notes = [("Period comparison", "Period comparison: metric summed per period and per category; change = later - earlier."),
             ("Price-volume-mix", "Price-volume-mix: per item, price = revenue / units. Volume = change in units at the "
              "old average price; mix = shift between items at old prices; price = change in each item's price x new "
              "units. Items sold in only one period are listed separately."),
             ("correlations", "Correlations: Pearson, between -1 and 1, computed row by row; not proof of cause."),
             ("lowest mean", "Category figures: average per row for each group (n = rows), over all the data."),
             ("complete months", "Trend: monthly sums; partly covered months are left out.")]
    return "\n".join(["Method:"] + [f"  {text}" for key, text in notes if key in evidence])


def build_evidence(df: pd.DataFrame, target: str | None = None) -> str:
    """Computed facts that ground root-cause analysis (no LLM involved)."""
    roles = infer_roles(df)
    nums = [c for c, r in roles.items() if r == "numeric"]
    cats = [c for c, r in roles.items() if r == "categorical" and df[c].nunique() <= 30]
    dates = [c for c, r in roles.items() if r == "datetime"]
    target = target if target in nums else (nums[0] if nums else None)
    out: list[str] = []
    if target:
        t = pd.to_numeric(df[target], errors="coerce")
        out.append(f"Target metric: {target} (n={int(t.notna().sum())}, mean={t.mean():.4g}, "
                   f"median={t.median():.4g}, std={t.std():.4g})")
        corr = df[nums].corr()[target].drop(target, errors="ignore").dropna()
        if len(corr):
            top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(5)
            out.append("Strongest correlations with target: " + ", ".join(f"{k}={v:.2f}" for k, v in top.items()))
        for c in cats[:3]:
            g = t.groupby(df[c]).agg(["mean", "count"]).sort_values("mean")
            if len(g) >= 2:
                lo, hi = g.iloc[0], g.iloc[-1]
                out.append(f"By {c}: lowest mean {g.index[0]}={lo['mean']:.4g} (n={int(lo['count'])}), "
                           f"highest {g.index[-1]}={hi['mean']:.4g} (n={int(hi['count'])})")
        if dates:
            ts = pd.DataFrame({"d": as_datetime(df, dates[0]), "y": t}).dropna().set_index("d")["y"]
            m = ts.resample("MS").sum() if len(ts) else ts
            partial = incomplete_periods(ts.index.to_series(), "MS")
            if partial:
                m = m[[f"{i:%Y-%m}" not in {str(p) for p in partial} for i in m.index]]
                out.append("Incomplete months left out of the trend (not comparable with full months): "
                           + ", ".join(str(p) for p in partial))
            if len(m) >= 2:
                last = m.iloc[-3:]
                out.append(f"Last {len(last)} complete months (monthly sum): "
                           + ", ".join(f"{i:%Y-%m}={v:.4g}" for i, v in last.items()))
    else:
        out.append("No numeric target column available.")
    return "\n".join(out)


# ----------------------------------------------------------------------------- relationships
def find_relationships(dfs: dict[str, pd.DataFrame]) -> list[dict]:
    names, out = list(dfs), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for col in sorted(set(dfs[a].columns) & set(dfs[b].columns)):
                sa, sb = dfs[a][col].dropna().astype(str), dfs[b][col].dropna().astype(str)
                if sa.empty or sb.empty:
                    continue
                ua, ub = set(sa.unique()), set(sb.unique())
                overlap = len(ua & ub) / max(min(len(ua), len(ub)), 1)
                if overlap == 0:
                    continue
                a_unique, b_unique = sa.is_unique, sb.is_unique
                kind = ("one-to-one" if a_unique and b_unique else "one-to-many" if a_unique
                        else "many-to-one" if b_unique else "many-to-many")
                out.append({"left": a, "right": b, "column": col, "value_overlap": round(overlap, 3),
                            "relationship": f"{a} → {b}: {kind}"})
    return out


def join_preview(left: pd.DataFrame, right: pd.DataFrame, key: str, how: str):
    merged = left.merge(right, on=key, how=how, suffixes=("", "_r"))
    return merged, len(left), len(right), len(merged)


# ----------------------------------------------------------------------------- cleaning
@dataclass
class CleaningAction:
    key: str
    title: str
    count: int
    default: bool


def _text_cols(df):
    return [c for c in df.columns if is_text(df[c])]


def _placeholder_mask(s: pd.Series) -> pd.Series:
    return s.notna() & s.astype(str).str.strip().str.lower().isin(_PLACEHOLDERS)


def _numeric_text_cols(df):
    cols = []
    for c in _text_cols(df):
        if _ID_NAME_RE.search(c) or df.attrs.get("role_overrides", {}).get(c) in ("id", "categorical"):
            continue
        nn = df[c].dropna().astype(str)
        if nn.empty:
            continue
        conv = pd.to_numeric(nn.str.replace(r"[,\s$₹€£%]", "", regex=True), errors="coerce")
        if conv.notna().mean() >= 0.95 and conv.notna().any():
            cols.append(c)
    return cols


def _date_text_cols(df):
    return [c for c in _text_cols(df) if df.attrs.get("role_overrides", {}).get(c) not in ("id", "categorical")
            and df[c].dropna().astype(str).head(200).str.match(_DATE_RE).mean() >= 0.9
            and df[c].notna().any()]


def _canonical_spelling(s: pd.Series):
    """(trimmed values, most common spelling of each), treating case and repeated spaces as the same value."""
    text = s[s.notna() & ~_placeholder_mask(s)].astype(str).str.strip()
    keys = text.str.replace(r"\s+", " ", regex=True).str.casefold()
    common = text.groupby(keys).agg(lambda g: g.value_counts().index[0])
    return text, keys.map(common)


def _spelling_cols(df):
    overrides = df.attrs.get("role_overrides", {})
    return [c for c in _text_cols(df) if not _ID_NAME_RE.search(str(c)) and overrides.get(c) != "id"]


def _extreme_bounds(df) -> dict:
    """{column: (low, high, count)} for numeric columns with values more than 3 x IQR outside the middle half."""
    out = {}
    for c, role in infer_roles(df).items():
        if role != "numeric" or not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        s = df[c].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        if q3 > q1:
            lo, hi = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
            n = int(((s < lo) | (s > hi)).sum())
            if n:
                out[c] = (float(lo), float(hi), n)
    return out


_NON_NEGATIVE_RE = re.compile(r"qty|quantity|units|price|^age$|_age$", re.I)


@_remember
def quality_report(df: pd.DataFrame) -> dict:
    """Data quality score out of 100, the five checks behind it, and column-level type and outlier findings."""
    findings = []
    note = lambda col, issue, n, tip: findings.append(  # noqa: E731
        {"Column": str(col), "Issue": issue, "Values": int(n), "What to do": tip})
    missing = sum(int((df[c].isna() | _placeholder_mask(df[c])).sum()) if is_text(df[c]) else int(df[c].isna().sum())
                  for c in df.columns)

    inconsistent, text_cells = 0, 0
    spelling = set(_spelling_cols(df))
    for c in _text_cols(df):
        nn = df[c][df[c].notna() & ~_placeholder_mask(df[c])].astype(str)
        text_cells += len(nn)
        if c in spelling:
            text, common = _canonical_spelling(df[c])
            variants = int((text != common).sum())
            if variants:
                note(c, "Same value spelled differently", variants, "Tick the spelling step below")
        else:
            common = nn.str.strip()
        padded = int((nn != nn.str.strip()).sum())
        inconsistent += int((nn != common).sum())
        if padded:
            note(c, "Extra spaces around text", padded, "Tick the trim step below")

    invalid, typed_cells = 0, 0
    numeric_text, date_text = set(_numeric_text_cols(df)), set(_date_text_cols(df))
    for c in df.columns:
        s = df[c]
        if is_text(s):
            if df.attrs.get("role_overrides", {}).get(c) in ("id", "categorical") or _ID_NAME_RE.search(str(c)):
                continue
            nn = s[s.notna() & ~_placeholder_mask(s)].astype(str).str.strip()
            if nn.empty:
                continue
            numbers, dated = _to_number(nn), nn.str.match(_DATE_RE)
            if dated.mean() >= 0.6:
                kind, bad = "date", int(pd.to_datetime(nn, errors="coerce", format="mixed").isna().sum())
            elif numbers.notna().mean() >= 0.6:
                kind, bad = "number", int(numbers.isna().sum())
            else:
                continue
            typed_cells += len(nn)
            invalid += bad
            if c in numeric_text or c in date_text:
                note(c, f"{kind.title()}s stored as text", len(nn), "Tick the convert step below")
            if bad:
                note(c, f"Values that are not a valid {kind}", bad, "Correct them in the source file")
        else:
            typed_cells += int(s.notna().sum())
            if pd.api.types.is_numeric_dtype(s) and _NON_NEGATIVE_RE.search(str(c)):
                negative = int((s < 0).sum())
                if negative:
                    invalid += negative
                    note(c, "Negative values where none are expected", negative, "Check for returns or entry errors")

    bounds = _extreme_bounds(df)
    for c, (lo, hi, n) in bounds.items():
        note(c, f"Extreme values (outside {lo:,.6g} to {hi:,.6g})", n, "Check they are real before capping")
    numeric_cells = sum(int(df[c].notna().sum()) for c, r in infer_roles(df).items() if r == "numeric")
    extreme = sum(b[2] for b in bounds.values())

    share = lambda bad, total: bad / total if total else 0.0  # noqa: E731
    rows = [("Completeness", 30, share(missing, df.size), f"{missing:,} missing or placeholder cells"),
            ("Consistency", 25, share(inconsistent, text_cells), f"{inconsistent:,} untidy text cells"),
            ("Validity", 20, share(invalid, typed_cells), f"{invalid:,} invalid numbers or dates"),
            ("Uniqueness", 15, share(int(df.duplicated().sum()), len(df)), f"{int(df.duplicated().sum()):,} duplicate rows"),
            ("Outliers", 10, share(extreme, numeric_cells), f"{extreme:,} extreme values")]
    points = [max(0.0, 100 - 400 * s) for _, _, s, _ in rows]  # each 1% affected costs 4 points
    score = int(sum(w * p for (_, w, _, _), p in zip(rows, points)) / 100)
    return {"score": score, "grade": "Good" if score >= 90 else "Fair" if score >= 70 else "Poor",
            "checks": pd.DataFrame([{"Check": name, "Score": round(p), "Weight %": w, "Found": found}
                                    for (name, w, _, found), p in zip(rows, points)]),
            "columns": pd.DataFrame(findings, columns=["Column", "Issue", "Values", "What to do"])}


@_remember
def propose_cleaning(df: pd.DataFrame) -> list[CleaningAction]:
    text = _text_cols(df)
    padded = sum(int((df[c].dropna().astype(str) != df[c].dropna().astype(str).str.strip()).sum()) for c in text)
    placeholders = sum(int(_placeholder_mask(df[c]).sum()) for c in text)
    dups = int(df.duplicated().sum())
    num_missing = sum(int(df[c].isna().sum()) for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
    cat_missing = sum(int(df[c].isna().sum()) for c in text)
    spellings = 0
    for c in _spelling_cols(df):
        values, common = _canonical_spelling(df[c])
        spellings += int((values != common).sum())
    extreme = sum(b[2] for b in _extreme_bounds(df).values())
    actions = [
        CleaningAction("strip", "Trim leading/trailing spaces in text cells", padded, True),
        CleaningAction("placeholders", "Turn placeholders (N/A, null, none, nan, ?, empty) into real missing values", placeholders, True),
        CleaningAction("case", "Use one spelling for values that differ only in capitals or spacing", spellings, False),
        CleaningAction("numeric_text", f"Convert text columns that are really numbers: {', '.join(_numeric_text_cols(df)) or 'none'}", len(_numeric_text_cols(df)), True),
        CleaningAction("dates", f"Convert text columns that are really dates: {', '.join(_date_text_cols(df)) or 'none'}", len(_date_text_cols(df)), True),
        CleaningAction("dups", "Remove exact duplicate rows", dups, True),
        CleaningAction("fill_num", "Fill missing numeric values with the column median (imputation - changes statistics)", num_missing, False),
        CleaningAction("fill_cat", "Fill missing text values with 'Unknown' (keeps missingness visible)", cat_missing, False),
        CleaningAction("cap_outliers", "Cap extreme numbers to the 3 x IQR limits (changes totals - check they are errors first)", extreme, False),
    ]
    return [a for a in actions if a.count > 0]


def apply_cleaning(df: pd.DataFrame, keys: list[str]):
    """Apply selected actions in a safe order. Returns (cleaned_df, audit_log)."""
    out, log = df.copy(), []
    if "strip" in keys:
        n = 0
        for c in _text_cols(out):
            s = out[c].dropna().astype(str)
            n += int((s != s.str.strip()).sum())
            out[c] = out[c].where(out[c].isna(), out[c].astype(str).str.strip())
        log.append(f"Trimmed spaces in {n} cells")
    if "placeholders" in keys:
        n = 0
        for c in _text_cols(out):
            m = _placeholder_mask(out[c])
            n += int(m.sum())
            out.loc[m, c] = np.nan
        log.append(f"Replaced {n} placeholder cells with missing values")
    if "case" in keys:
        n = 0
        for c in _spelling_cols(out):
            values, common = _canonical_spelling(out[c])
            changed = common[values != common]
            out.loc[changed.index, c] = changed
            n += len(changed)
        log.append(f"Unified the spelling of {n} cells")
    if "numeric_text" in keys:
        for c in _numeric_text_cols(out):
            out[c] = _to_number(out[c])
            log.append(f"Converted '{c}' to numeric")
    if "dates" in keys:
        for c in _date_text_cols(out):
            out[c] = pd.to_datetime(out[c], errors="coerce", format="mixed")
            log.append(f"Converted '{c}' to datetime")
    if "dups" in keys:
        n = int(out.duplicated().sum())
        out = out.drop_duplicates().reset_index(drop=True)
        log.append(f"Removed {n} duplicate rows")
    if "cap_outliers" in keys:
        for c, (lo, hi, n) in _extreme_bounds(out).items():
            if pd.api.types.is_integer_dtype(out[c]):
                lo, hi = int(np.ceil(lo)), int(np.floor(hi))
            out[c] = out[c].clip(lo, hi)
            log.append(f"Capped {n} extreme values in '{c}' to {lo:,.6g} .. {hi:,.6g}")
    if "fill_num" in keys:
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]) and out[c].isna().any():
                n = int(out[c].isna().sum())
                out[c] = out[c].fillna(out[c].median())
                log.append(f"Filled {n} missing in '{c}' with median")
    if "fill_cat" in keys:
        for c in _text_cols(out):
            if out[c].isna().any():
                n = int(out[c].isna().sum())
                out[c] = out[c].fillna("Unknown")
                log.append(f"Filled {n} missing in '{c}' with 'Unknown'")
    return out, log


# ----------------------------------------------------------------------------- forecasting
FREQS = {"Daily": ("D", 7), "Weekly": ("W", 52), "Monthly": ("MS", 12)}


def incomplete_periods(dates: pd.Series, freq: str) -> list[pd.Period]:
    """First/last week or month the data only partly covers, judged by the usual gap between dates."""
    idx = pd.DatetimeIndex(dates.dropna())
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    d = pd.Series(idx.normalize().unique()).sort_values()
    if freq == "D" or len(d) < 2:
        return []
    gap = int(d.diff().dt.days.dropna().quantile(0.9, interpolation="higher"))  # tolerates weekends off
    step = pd.DateOffset(months=round(gap / 30.44)) if gap >= 28 else pd.Timedelta(days=gap)
    code = "M" if freq == "MS" else freq
    first, last = d.iloc[0], d.iloc[-1]
    head, tail = first.to_period(code), last.to_period(code)
    out = [head] if first - step >= head.start_time else []
    if last + step <= tail.end_time.normalize() and tail not in out:
        out.append(tail)
    return out


def build_series(df, date_col, target_col, freq, agg="sum", drop_partial=True) -> pd.Series:
    d = pd.DataFrame({"ds": as_datetime(df, date_col),
                      "y": pd.to_numeric(df[target_col], errors="coerce")}).dropna()
    if d.empty:
        raise ValueError("No valid (date, value) rows to forecast from.")
    r = d.set_index("ds")["y"].sort_index().resample(freq)
    ser = r.sum() if agg == "sum" else r.mean().interpolate()
    no_rows = r.count()
    partial = incomplete_periods(d["ds"], freq) if drop_partial else []
    if partial:
        idx = ser.index.tz_localize(None) if ser.index.tz is not None else ser.index
        keep = ~idx.to_period(partial[0].freq).isin(partial)
        if keep.sum() >= 2:
            ser = ser[keep]
            ser.attrs["dropped"] = [f"{p.start_time:%b %Y}" if freq == "MS" else f"week of {p.start_time:%d %b %Y}"
                                    for p in partial]
    ser.attrs["empty"] = int((no_rows.reindex(ser.index) == 0).sum())
    return ser


def _trend_seasonal(y: np.ndarray, h: int, m: int):
    n = len(y)
    if n < 2:
        raise ValueError("Need at least 2 data points.")
    t = np.arange(n)
    slope, icpt = np.polyfit(t, y, 1)
    detr = y - (slope * t + icpt)
    seas = np.zeros(1)
    if m > 1 and n >= 2 * m:
        seas = np.array([detr[i::m].mean() for i in range(m)])
        seas -= seas.mean()
    fitted = slope * t + icpt + seas[t % len(seas)]
    sigma = float(np.std(y - fitted))
    tf = np.arange(n, n + h)
    yhat = slope * tf + icpt + seas[tf % len(seas)]
    return yhat, yhat - 1.96 * sigma, yhat + 1.96 * sigma


def prophet_available() -> bool:
    try:
        import prophet  # noqa: F401
        return True
    except Exception:
        return False


# Candidate models, simplest first: an exact tie goes to the simpler one.
MODELS = {"naive": "Repeat last value", "seasonal_naive": "Repeat last season", "average": "Recent average",
          "builtin": "Trend + seasonality", "smoothing": "Exponential smoothing", "prophet": "Prophet"}


def smoothing_available() -> bool:
    try:
        import statsmodels.tsa.holtwinters  # noqa: F401
        return True
    except Exception:
        return False


def available_models() -> list[str]:
    missing = {"smoothing": not smoothing_available(), "prophet": not prophet_available()}
    return [k for k in MODELS if not missing.get(k)]


def _band(yhat, spread):
    return yhat, yhat - 1.96 * spread, yhat + 1.96 * spread


def _smoothing(y: np.ndarray, h: int, m: int):
    """Exponential smoothing: level, damped trend or seasonal form, whichever has the lowest AIC on this history."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    forms = [{}, {"trend": "add", "damped_trend": True}]
    if m > 1 and len(y) >= 2 * m + 1:
        forms += [{**f, "seasonal": "add", "seasonal_periods": m} for f in forms]
    fits = []
    for form in forms:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(y, initialization_method="estimated", **form).fit()
            if np.isfinite(fit.aic) or np.isneginf(fit.aic):
                fits.append(fit)
        except Exception:
            continue
    if not fits:
        raise ValueError("Exponential smoothing could not be fitted to this series.")
    best = min(fits, key=lambda f: f.aic)
    alpha = float(best.params.get("smoothing_level") or 0.0)
    spread = float(np.std(best.resid)) * np.sqrt(1 + np.arange(h) * alpha ** 2)  # widens with distance
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ahead = np.asarray(best.forecast(h), dtype=float)
    return _band(ahead, spread)


def _predict(ser: pd.Series, h: int, freq: str, m: int, model: str):
    y = ser.to_numpy(dtype=float)
    steps = np.arange(1, h + 1)
    if model == "prophet":
        from prophet import Prophet
        mdl = Prophet()
        mdl.fit(pd.DataFrame({"ds": ser.index, "y": ser.values}))
        f = mdl.predict(mdl.make_future_dataframe(h, freq=freq)).tail(h)
        out = f["yhat"].to_numpy(), f["yhat_lower"].to_numpy(), f["yhat_upper"].to_numpy()
    elif model == "naive":
        out = _band(np.repeat(y[-1], h), np.std(np.diff(y)) * np.sqrt(steps))
    elif model == "seasonal_naive":
        if m <= 1 or len(y) < m + 2:
            raise ValueError("Needs more than one full season of history.")
        out = _band(y[-m:][(steps - 1) % m], np.std(y[m:] - y[:-m]) * np.sqrt((steps - 1) // m + 1))
    elif model == "average":
        k = min(len(y), max(3, min(m, 12)))
        out = _band(np.repeat(y[-k:].mean(), h), np.repeat(np.std(y[-k:]), h))
    elif model == "smoothing":
        out = _smoothing(y, h, m)
    else:
        out = _trend_seasonal(y, h, m)
    if y.min() >= 0:  # sales, counts etc. that were never negative should not be forecast below zero
        out = tuple(np.clip(a, 0, None) for a in out)
    return out


def _backtest_origins(n: int, k: int, windows=5, min_train=6) -> list[int]:
    """Training lengths to test from, newest first. Each is followed by k periods the model has not seen."""
    last = n - k
    if last < min_train:
        return []
    floor = max(min_train, n // 2)  # older tests still train on at least half the history
    step = max(1, min(k, (last - floor) // (windows - 1)))
    return [last - i * step for i in range(windows) if i == 0 or last - i * step >= floor]


def _score_models(ser: pd.Series, k: int, freq: str, m: int):
    """(scores, number of test windows). A model is compared only if it can run on every window."""
    origins = _backtest_origins(len(ser), k)
    if not origins:
        return {}, 0
    tests = [ser.iloc[o:o + k].to_numpy(dtype=float) for o in origins]
    actual = np.concatenate(tests)
    nz, errors = actual != 0, {}
    for key in available_models():
        try:
            preds = [_predict(ser.iloc[:o], k, freq, m, key)[0] for o in origins]
        except Exception:
            continue
        if all(np.isfinite(p).all() for p in preds):
            errors[key] = np.abs(actual - np.concatenate(preds)).reshape(len(origins), k)
    scores = {}
    for key, e in errors.items():
        flat = e.ravel()
        scores[key] = {"mae": float(flat.mean()), "worst_mae": float(e.mean(axis=1).max()),
                       "scale": float(np.abs(actual).mean()),  # size of a normal period, to put errors in context
                       "mape_pct": float(np.mean(flat[nz] / np.abs(actual[nz])) * 100) if nz.any() else None,
                       "beats_naive": int((e.mean(axis=1) < errors["naive"].mean(axis=1) - 1e-9).sum())}
    return scores, len(origins)


def forecast(ser: pd.Series, horizon: int, freq: str, m: int, model: str = "auto"):
    """Returns (forecast_df, backtest_dict_or_None). "auto" uses the model with the lowest backtest error.
    The model actually used is in forecast_df.attrs["model"]."""
    n, k = len(ser), max(3, min(horizon, len(ser) // 4, 24))
    scores, windows = _score_models(ser, k, freq, m)

    wanted = [model] if model != "auto" else sorted(scores, key=lambda s: scores[s]["mae"]) or ["naive"]
    for used in wanted:  # a model that scored well can still fail on the full history: take the next one
        try:
            yhat, lo, hi = _predict(ser, horizon, freq, m, used)
            break
        except Exception:
            if used == wanted[-1]:
                raise
    idx = pd.date_range(ser.index[-1], periods=horizon + 1, freq=freq)[1:]
    fdf = pd.DataFrame({"ds": idx, "yhat": yhat, "yhat_lower": lo, "yhat_upper": hi})
    fdf.attrs["model"] = used

    bt = None
    if used in scores:
        mae, nmae = scores[used]["mae"], scores["naive"]["mae"]
        bt = {"holdout_periods": k, "windows": windows, "scale": scores[used]["scale"],
              "worst_mae": scores[used]["worst_mae"], "mae": mae, "naive_mae": nmae, "mape_pct": scores[used]["mape_pct"],
              "improvement_vs_naive_pct": (1 - mae / nmae) * 100 if nmae > 0 else None, "scores": scores}
    return fdf, bt


def unusual_points(ser: pd.Series, m: int) -> list:
    """Dates far from their neighbours, judged after removing trend and (with two full seasons) the season."""
    n = len(ser)
    if n < 12:  # too few points to know what is normal
        return []
    y = ser.to_numpy(dtype=float)
    t = np.arange(n)
    x = pd.Series(y - np.polyval(np.polyfit(t, y, 1), t))
    if m > 1 and n >= 2 * m:
        x -= x.groupby(t % m).transform("median")
    gap = (x - x.rolling(7, center=True, min_periods=3).median()).abs()
    spread = 1.4826 * x.diff().abs().median() / np.sqrt(2)  # usual noise from one period to the next
    far = (gap > 4.5 * spread) & (gap > 0.15 * np.abs(y).mean())  # unusual and large enough to matter
    return list(ser.index[far.to_numpy()])


def forecast_checks(ser: pd.Series, horizon: int, m: int, bt: dict | None) -> dict:
    """Data warnings and a High / Medium / Low reliability rating with its reasons, in plain language."""
    n, notes, low, medium = len(ser), [], [], []
    empty = ser.attrs.get("empty", 0)
    if m > 1 and n < 2 * m:
        notes.append(f"Short history: {n} periods is less than two full seasons ({2 * m}), so repeating "
                     "patterns cannot be learned reliably.")
    if empty:
        notes.append(f"Gaps: {empty} of {n} periods have no data (counted as zero when summing, "
                     "filled in when averaging).")
    spikes = unusual_points(ser, m)
    if spikes:
        shown = ", ".join(f"{d:%d %b %Y}" for d in spikes[-3:])
        notes.append(f"Unusual values: {len(spikes)} period(s) stand far from their neighbours (latest: {shown}). "
                     "Check whether they are real events or data errors.")

    if horizon > n / 2:
        low.append(f"You are forecasting {horizon} periods from only {n} periods of history.")
    elif horizon > n / 3:
        medium.append(f"{horizon} periods ahead is far compared with {n} periods of history.")
    if empty > 0.2 * n:
        low.append("More than a fifth of the periods have no data.")
    elif empty > 0.05 * n:
        medium.append("Several periods have no data.")
    if spikes:
        medium.append("Unusual values may distort the forecast.")
    if not bt or bt["windows"] < 3:
        low.append("There is not enough history to test the forecast properly.")
    else:
        scale = bt["scale"]
        miss = bt["mae"] / scale if scale else float(bt["mae"] > 0)
        worst = bt["worst_mae"] / scale if scale else float(bt["worst_mae"] > 0)
        text = f"In past tests the forecast was typically off by {miss:.0%} of a normal period."
        (low if miss > 0.25 else medium if miss > 0.10 else notes if worst > 0.20 else []).append(text)
        if worst > 0.20 and miss <= 0.25:
            medium.append(f"In the worst test it was off by {worst:.0%}.")
        imp = bt["improvement_vs_naive_pct"]
        if miss > 0.10 and imp is not None and imp < 5:
            (low if miss > 0.25 else medium).append("It is hardly better than just repeating the last value.")
    rating = "Low" if low else "Medium" if medium else "High"
    reasons = low + medium
    if not reasons:
        reasons = [f"Past tests were close: typically off by {bt['mae'] / bt['scale'] if bt['scale'] else 0:.0%}."]
    return {"rating": rating, "reasons": reasons, "notes": notes}


def group_forecasts(df, date_col, target, group_col, total: pd.Series, horizon, freq, m, agg="sum",
                    model="auto", max_groups=10) -> dict:
    """Forecast each region, product etc. on its own, over the same periods as the total forecast."""
    names = df[group_col].astype(object).where(df[group_col].notna(), "(missing)").astype(str)
    dates, values = as_datetime(df, date_col), pd.to_numeric(df[target], errors="coerce")
    ok = dates.notna() & values.notna()
    ranked = values[ok].abs().groupby(names[ok]).sum().sort_values(ascending=False)
    groups = [(g, names == g) for g in ranked.index[:max_groups]]
    rest = ranked.index[max_groups:]
    if len(rest) and agg == "sum":
        groups.append((f"Other ({len(rest)} groups)", names.isin(rest)))
    last, ahead = f"Last {horizon}", f"Next {horizon}"
    combine = np.sum if agg == "sum" else np.mean
    rows, parts = [], {}
    for label, mask in groups:
        mine = ok & mask
        counts = pd.Series(1, index=pd.DatetimeIndex(dates[mine])).sort_index().resample(freq).count()
        counts = counts.reindex(total.index, fill_value=0)
        row = {group_col: label, last: None, ahead: None, "Change %": None, "Model": "—", "Reliability": "Not enough data"}
        rows.append(row)
        if not counts.sum():
            continue
        ser = build_series(df[mask], date_col, target, freq, agg, drop_partial=False).reindex(total.index)
        ser = ser.fillna(0.0) if agg == "sum" else ser.interpolate().ffill()
        first = counts[counts > 0].index[0]  # periods before a group's first row are not real zeros
        ser = ser.loc[first:]
        ser.attrs = {"empty": int((counts.loc[first:] == 0).sum())}
        if len(ser) >= horizon:
            row[last] = round(float(combine(ser.iloc[-horizon:])), 2)
        if len(ser) < 8:
            continue
        try:
            fdf, bt = forecast(ser, horizon, freq, m, model)
        except Exception:
            row["Reliability"] = "Model could not run"
            continue
        row[ahead] = round(float(combine(fdf["yhat"])), 2)
        if row[last]:
            row["Change %"] = round((row[ahead] - row[last]) / abs(row[last]) * 100, 1)
        row["Model"] = MODELS[fdf.attrs["model"]]
        row["Reliability"] = forecast_checks(ser, horizon, m, bt)["rating"]
        parts[label] = (ser, fdf)
    return {"column": group_col, "table": pd.DataFrame(rows), "series": parts, "agg": agg,
            "left_out": len(rest) if agg != "sum" else 0}


# ----------------------------------------------------------------------------- dashboard filters and growth
def metric_agg(col: str) -> str:
    """Same rule as the KPI cards: amounts and volumes are summed; rates, prices and scores are averaged."""
    return "sum" if _SUM_RE.search(col) and not _MEAN_RE.search(col) else "mean"


def clean_labels(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "(missing)").astype(str).str.strip()


def naive_dates(df: pd.DataFrame, col: str) -> pd.Series:
    d = as_datetime(df, col)
    return d.dt.tz_localize(None) if d.dt.tz is not None else d


def partial_months(dates: pd.Series, start=None, end=None) -> set:
    """Months only partly covered by the data, or cut short by the chosen date range."""
    d = dates.dropna()
    out = set(incomplete_periods(d, "MS"))
    if start is not None and start > d.min().normalize() and start.day != 1:
        out.add(start.to_period("M"))
    if end is not None and end < d.max().normalize() and not end.is_month_end:
        out.add(end.to_period("M"))
    return out


def monthly_values(df: pd.DataFrame, dates: pd.Series, col: str, months: pd.PeriodIndex) -> pd.Series:
    values = pd.to_numeric(df[col], errors="coerce")
    ok = dates.notna() & values.notna()
    agg = metric_agg(col)
    out = values[ok].groupby(dates[ok].dt.to_period("M")).agg(agg).reindex(months)
    return out.fillna(0.0) if agg == "sum" else out


def growth_pct(s: pd.Series, back: int) -> pd.Series:
    """Percentage change against `back` months earlier (1 = month on month, 12 = year on year)."""
    before = s.shift(back)
    return (s - before) / before.abs().where(before != 0) * 100


# ----------------------------------------------------------------------------- plain-language explanations
def explain_correlation(corr: pd.DataFrame) -> str:
    text = ("**What this shows:** correlation measures how closely two number columns move together in a straight "
            "line. **+1** means they rise together, **-1** means one rises as the other falls, **0** means no "
            "straight-line link. A link does not prove that one causes the other.")
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
    if pairs.empty:
        return text
    (a, b), r = pairs.abs().idxmax(), pairs[pairs.abs().idxmax()]
    size = abs(r)
    word = "almost no" if size < 0.1 else "a weak" if size < 0.3 else "a moderate" if size < 0.7 else "a strong"
    way = "" if size < 0.1 else (" As one goes up, the other tends to " + ("go up." if r > 0 else "go down."))
    return text + f"\n\n**In your data:** the closest pair is `{a}` and `{b}` ({r:+.2f}), {word} link.{way}"


def explain_outliers(col: str, q1, q3, lo, hi, count: int, total: int, k: float) -> str:
    return (f"**What this shows:** an outlier is a value unusually far from the rest.\n\n"
            f"1. Sort `{col}`. **Q1** ({q1:,.2f}) is the value a quarter of the way up; **Q3** ({q3:,.2f}) is three "
            f"quarters of the way up.\n"
            f"2. The **IQR** is Q3 - Q1 = {q3 - q1:,.2f}, the spread of the middle half.\n"
            f"3. The bounds are Q1 - {k} x IQR = {lo:,.2f} and Q3 + {k} x IQR = {hi:,.2f}.\n"
            f"4. Values outside them are outliers: **{count:,} of {total:,}**.\n\n"
            "A higher multiplier is stricter, so fewer values are flagged. An outlier is not always a mistake: "
            "check it before removing it.")


SUMMARY_GUIDE = """**How to read this table:** each row describes one column.
- **count**: how many values are filled in. **unique**: how many different values there are.
- **top** and **freq**: the most common value and how often it appears.
- **mean**: the average. **50%**: the middle value (median). A big gap between them means a few very large or small values.
- **std**: how far values typically are from the average.
- **min** and **max**: smallest and largest. **25%** and **75%**: a quarter and three quarters of values are below these.
- **nan** means that measure does not apply to the column."""


# ----------------------------------------------------------------------------- business templates
def _named_rows(df, col) -> pd.Series:
    """Cleaned names of `col`, without rows where the name is missing or a placeholder."""
    keep = df[col].notna() & ~_placeholder_mask(df[col])
    return clean_labels(df.loc[keep, col])


def pareto(df: pd.DataFrame, item: str, value: str | None = None):
    """80/20 ranking of `item` by the total of `value` (row count when None). Returns (table, summary).
    Class A makes up the first 80% of the total, B the next 15%, C the rest."""
    names = _named_rows(df, item)
    amounts = pd.to_numeric(df.loc[names.index, value], errors="coerce") if value else pd.Series(1, index=names.index)
    totals = amounts.groupby(names).sum().sort_values(ascending=False, kind="stable")
    positive = totals[totals > 0]  # shares are meaningless for zero or negative totals
    if positive.empty:
        return None, None
    value_name = f"Total {value}" if value else "Rows"
    share = positive / positive.sum() * 100
    running = share.cumsum()
    before = running - share  # the item that crosses 80% still belongs to class A
    table = pd.DataFrame({item: positive.index, value_name: positive.to_numpy(), "Share %": share.to_numpy().round(2),
                          "Running share %": running.to_numpy().round(2),
                          "Class": np.select([before < 80 - 1e-9, before < 95 - 1e-9], ["A", "B"], "C")})
    top = int((table["Class"] == "A").sum())
    return table, {"items": len(table), "top": top, "top_pct": top / len(table) * 100,
                   "top_share": float(running.iloc[top - 1]), "value_name": value_name,
                   "excluded": len(totals) - len(positive), "unnamed": len(df) - len(names)}


SEGMENT_ACTIONS = {
    "Champions": "Reward them and ask for referrals or reviews.",
    "Loyal": "Offer bundles or upgrades to raise their spending.",
    "New or recent": "Welcome them and encourage a second purchase.",
    "At risk": "Contact them soon with a personal offer: they used to matter.",
    "Inactive": "Try one low-cost win-back message; do not overspend.",
    "Needs attention": "Send reminders or recommendations to re-engage them.",
}


def customer_segments(df: pd.DataFrame, customer: str, date_col: str, value: str, order: str | None = None):
    """RFM segmentation: Recency, Frequency and Money, each scored 1-3 against the other customers.
    Returns (one row per customer, summary per segment, date recency is measured from)."""
    names = _named_rows(df, customer)
    d = pd.DataFrame({"customer": names, "date": naive_dates(df, date_col).loc[names.index].dt.normalize(),
                      "value": pd.to_numeric(df.loc[names.index, value], errors="coerce")})
    if order:
        d["order"] = df.loc[names.index, order]
    d = d.dropna(subset=["date", "value"])
    if d.empty:
        return None, None, None
    as_of = d["date"].max()
    g = d.groupby("customer")
    t = pd.DataFrame({"Last purchase": g["date"].max(),
                      "Orders": g["order"].nunique() if order else g["date"].nunique(),
                      "Total spent": g["value"].sum()})
    t["Days since"] = (as_of - t["Last purchase"]).dt.days
    # equal values always get an equal score
    score = lambda s: np.ceil(s.rank(method="average", pct=True) * 3).clip(1, 3).astype(int)  # noqa: E731
    r, f, m = score(-t["Days since"]), score(t["Orders"]), score(t["Total spent"])
    t["R"], t["F"], t["M"] = r, f, m
    t["Segment"] = np.select(
        [(r == 3) & (f == 3) & (m >= 2), (r >= 2) & (f >= 2), (r == 3), (r == 1) & ((f >= 2) | (m == 3)), (r == 1)],
        ["Champions", "Loyal", "New or recent", "At risk", "Inactive"], "Needs attention")
    s = t.groupby("Segment").agg(Customers=("Segment", "size"), Spent=("Total spent", "sum"),
                                 Days=("Days since", "median"))
    total = s["Spent"].sum()
    s["Share of money %"] = (s["Spent"] / total * 100).round(1) if total > 0 else np.nan
    s = s.rename(columns={"Spent": "Total spent", "Days": "Typical days since"}).sort_values("Total spent", ascending=False)
    s["Suggested action"] = [SEGMENT_ACTIONS[i] for i in s.index]
    t = t.sort_values("Total spent", ascending=False).rename_axis(customer).reset_index()
    t["Last purchase"] = t["Last purchase"].dt.date
    return t, s.reset_index(), as_of


def what_if(revenue: float, units: float, price_pct: float, qty_pct: float, elasticity: float = 0.0,
            other: float = 0.0) -> dict:
    """Revenue after changing price and quantity by a percentage. `revenue` and `units` are the part being changed,
    `other` is revenue that stays as it is. Elasticity is the % change in units caused by a +1% price change."""
    p = price_pct / 100
    reaction = max(-1.0, elasticity * p)  # units cannot fall below zero
    q = (1 + qty_pct / 100) * (1 + reaction) - 1
    new_part = revenue * (1 + p) * (1 + q)
    return {"before": revenue + other, "after": new_part + other, "change": new_part - revenue,
            "price_effect": revenue * p, "qty_effect": revenue * q, "combined_effect": revenue * p * q,
            "units_before": units, "units_after": units * (1 + q), "qty_pct": q * 100,
            "breakeven_qty_pct": (1 / (1 + p) - 1) * 100 if p > -1 else None}
