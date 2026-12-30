"""Charts for the PDF report, drawn with ReportLab itself (no image-export software needed)."""
from __future__ import annotations

import re

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors

import analytics as A

WIDTH, HEIGHT = 450, 190
_LEFT, _BOTTOM, _PLOT_W, _PLOT_H = 55, 45, 385, 118
_COLORS = [colors.HexColor(c) for c in ("#A6533C", "#78866B", "#D7B98F")]
_UP, _DOWN, _TOTAL = colors.HexColor("#78866B"), colors.HexColor("#A6533C"), colors.HexColor("#D7B98F")


def _text(value) -> str:  # the built-in font has Latin characters only
    return str(value).encode("cp1252", "replace").decode("cp1252")


def _num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.3g}"


def _canvas(title: str) -> Drawing:
    d = Drawing(WIDTH, HEIGHT)
    d.add(String(0, HEIGHT - 10, _text(title)[:90], fontName="Helvetica-Bold", fontSize=9))
    return d


def bar_chart(labels, series: list[tuple[str, list]], title: str) -> Drawing:
    """Up to three side-by-side series over the same labels."""
    d = _canvas(title + ("  (" + ", ".join(n for n, _ in series) + ")" if len(series) > 1 else ""))
    data = [[0.0 if pd.isna(v) else float(v) for v in values] for _, values in series]
    low, high = min(0.0, *map(min, data)), max(0.0, *map(max, data))
    c = VerticalBarChart()
    c.x, c.y, c.width, c.height = _LEFT, _BOTTOM, _PLOT_W, _PLOT_H
    c.data = data
    c.valueAxis.valueMin, c.valueAxis.valueMax = low, high if high > low else low + 1
    c.valueAxis.labelTextFormat = _num
    c.valueAxis.labels.fontSize = 7
    c.categoryAxis.categoryNames = [_text(x)[:14] for x in labels]
    c.categoryAxis.labels.fontSize = 7
    c.categoryAxis.labels.angle = 30
    c.categoryAxis.labels.boxAnchor = "ne"
    c.categoryAxis.labelAxisMode = "low"  # keep names at the bottom when there are negative bars
    for i in range(len(data)):
        c.bars[i].fillColor = _COLORS[i]
        c.bars[i].strokeColor = None
    d.add(c)
    return d


def line_chart(labels, series: list[tuple[str, list]], title: str) -> Drawing | None:
    """`series` values line up with `labels`; None or NaN leaves a point out. A legend shows when names differ."""
    lines = [(name, [(i, float(v)) for i, v in enumerate(values) if not pd.isna(v)]) for name, values in series]
    lines = [(name, points) for name, points in lines if points]
    ys = [y for _, points in lines for _, y in points]
    if len({x for _, points in lines for x, _ in points}) < 2:
        return None
    d = _canvas(title)
    c = LinePlot()
    c.x, c.y, c.width, c.height = _LEFT, _BOTTOM, _PLOT_W, _PLOT_H
    c.data = [points for _, points in lines]
    pad = (max(ys) - min(ys)) * 0.08 or abs(max(ys)) * 0.1 or 1
    c.yValueAxis.valueMin, c.yValueAxis.valueMax = min(ys) - pad, max(ys) + pad
    c.yValueAxis.labelTextFormat = _num
    c.yValueAxis.labels.fontSize = 7
    last = len(labels) - 1
    c.xValueAxis.valueMin, c.xValueAxis.valueMax = 0, last
    c.xValueAxis.valueSteps = sorted({round(i * last / 5) for i in range(6)})
    c.xValueAxis.labelTextFormat = lambda i: _text(labels[int(i)])[:12]
    c.xValueAxis.labels.fontSize = 7
    for i, (name, _) in enumerate(lines):
        c.lines[i].strokeColor = _COLORS[min(i, 2)]
        c.lines[i].strokeWidth = 1.2
        if len(lines) > 1 and name:
            x = _LEFT + i * 110
            d.add(Line(x, 12, x + 16, 12, strokeColor=_COLORS[min(i, 2)], strokeWidth=2))
            d.add(String(x + 20, 9, _text(name)[:18], fontSize=7))
    d.add(c)
    return d


def waterfall_chart(labels, changes, start: float, end: float, start_label: str, end_label: str,
                    title: str, max_bars=8) -> Drawing:
    """Bridge from one total to another; green bars go up, terracotta bars go down."""
    steps = [(str(k), float(x)) for k, x in zip(labels, changes)]
    if len(steps) > max_bars:
        keep = set(sorted(range(len(steps)), key=lambda i: -abs(steps[i][1]))[:max_bars])
        rest = sum(x for i, (_, x) in enumerate(steps) if i not in keep)
        steps = [s for i, s in enumerate(steps) if i in keep] + [(f"Other ({len(steps) - max_bars})", rest)]
    bars, level = [(start_label, 0.0, start, _TOTAL, _num(start))], start
    for name, change in steps:
        bars.append((name, level, level + change, _UP if change >= 0 else _DOWN, f"{change:+,.0f}"))
        level += change
    bars.append((end_label, 0.0, end, _TOTAL, _num(end)))
    low = min(0.0, *(min(a, b) for _, a, b, _, _ in bars))
    high = max(0.0, *(max(a, b) for _, a, b, _, _ in bars))
    scale = _PLOT_H / ((high - low) or 1)
    y = lambda v: _BOTTOM + (v - low) * scale  # noqa: E731
    d, slot = _canvas(title), (WIDTH - 10) / len(bars)
    d.add(Line(0, y(0), WIDTH, y(0), strokeColor=colors.grey, strokeWidth=0.5))
    for i, (name, a, b, color, value) in enumerate(bars):
        x = 5 + i * slot
        d.add(Rect(x + slot * 0.15, y(min(a, b)), slot * 0.7, max(abs(b - a) * scale, 0.8), fillColor=color,
                   strokeColor=None))
        d.add(String(x + slot / 2, y(max(a, b)) + 3, value, fontSize=6.5, textAnchor="middle"))
        d.add(String(x + slot / 2, 28 if i % 2 == 0 else 18, _text(name)[:14], fontSize=7, textAnchor="middle"))
    return d


def result_chart(result) -> Drawing | None:
    """Chart for an analysis or SQL result, following the same idea as the on-screen chart. None if unsuitable."""
    if isinstance(result, pd.Series):
        result = result.reset_index()
    if not isinstance(result, pd.DataFrame) or len(result) < 2 or result.shape[1] < 2:
        return None
    x = result.columns[0]
    if result.shape[1] > 4 or re.search(r"(^|_)id$", str(x), re.I):
        return None  # a listing of raw rows, not a summary worth charting
    ys = [c for c in result.columns[1:] if pd.api.types.is_numeric_dtype(result[c])
          and not pd.api.types.is_bool_dtype(result[c])][:3]
    if not ys:
        return None
    dated = pd.api.types.is_datetime64_any_dtype(result[x]) or "date" in str(x).lower()
    if dated:
        r = result.sort_values(x)
        names = r[x].astype(str).str.replace(" 00:00:00", "", regex=False).tolist()
        return line_chart(names, [(str(c), r[c].tolist()) for c in ys], f"{', '.join(map(str, ys))} over {x}")
    if pd.api.types.is_numeric_dtype(result[x]) and len(result) > 20:
        return None  # a long numeric x would be a scatter, which a small page chart cannot show well
    r = result.head(15)
    title = f"{', '.join(map(str, ys))} by {x}" + (f" (first 15 of {len(result)})" if len(result) > 15 else "")
    return bar_chart(r[x].astype(str).tolist(), [(str(c), r[c].tolist()) for c in ys], title)


def trend_chart(df: pd.DataFrame) -> Drawing | None:
    """Monthly figure of the main metric, complete months only."""
    dates = [c for c, r in A.infer_roles(df).items() if r == "datetime"]
    kpis = A.kpi_candidates(df)
    if not dates or not kpis:
        return None
    cols = [label.split(" ", 1)[1] for label, _ in kpis]
    col = next((k for k in cols if re.search(r"revenue|sales|amount", k, re.I)), cols[0])
    d = A.naive_dates(df, dates[0])
    if d.dropna().empty:
        return None
    months = pd.period_range(d.min(), d.max(), freq="M")
    values = A.monthly_values(df, d, col, months)[~months.isin(list(A.partial_months(d)))]
    if len(values) < 3:
        return None
    word = "total" if A.metric_agg(col) == "sum" else "average"
    return line_chart([f"{p.start_time:%b %Y}" for p in values.index], [(col, values.tolist())],
                      f"Monthly {word} of {col} (complete months)")


def forecast_chart(history: pd.Series, fdf: pd.DataFrame, title: str) -> Drawing | None:
    dates = [*history.index, *fdf["ds"]]
    gap, ahead = [None] * len(history), [None] * len(fdf)
    return line_chart([f"{x:%d %b %y}" for x in dates],
                      [("History", [*history.tolist(), *ahead]), ("Forecast", [*gap, *fdf["yhat"]]),
                       ("Likely range", [*gap, *fdf["yhat_upper"]]), ("", [*gap, *fdf["yhat_lower"]])], title)
