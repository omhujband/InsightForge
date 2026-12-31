"""Streamlit tab renderers. Each takes a context (router, df, name, dfs, docs, embedder)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import agent
import analytics as A
import charts
import evaluation as E
import rag
import reports
import summary
import sql_engine
from llm import LLMUnavailable

T = charts.TEMPLATE


def _need_llm(ctx) -> bool:
    if ctx.router.configured:
        return True
    st.info("This feature needs an LLM. Add a free Groq or Gemini key to `.env` and restart the app "
            "(see working.md). Features without the 🤖 icon work without any key.")
    return False


def _fmt(v):
    return f"{v:,.2f}" if isinstance(v, float) else str(v)


# ----------------------------------------------------------------------------- column types
def render_column_types(name, raw, df):
    saved = st.session_state.column_types.get(name, {})
    with st.expander("Column types (fix a wrong guess)"):
        a, b = st.columns(2)
        col = a.selectbox("Column", list(raw.columns), key=f"type_col_{name}")
        options = ["Auto", *A.TYPE_ROLES]
        now = next((label for label, role in A.TYPE_ROLES.items() if role == saved.get(col)), "Auto")
        choice = b.selectbox("Use as", options, index=options.index(now), key=f"type_as_{name}_{col}_{st.session_state.get('type_run', 0)}")
        st.caption(f"`{col}` is currently treated as: **{A.infer_roles(df)[col]}**")
        apply = st.button("Apply type", key="type_apply")
        if saved:
            st.markdown("Your changes: " + ", ".join(f"`{c}` → {r}" for c, r in saved.items()))
        reset = bool(saved) and st.button("Reset all to Auto", key="type_reset")
        new = dict(saved)
        if apply and choice == "Auto":
            new.pop(col, None)
        elif apply:
            trial, notes = A.apply_column_types(raw[[col]], {col: A.TYPE_ROLES[choice]})
            if col not in trial.attrs.get("role_overrides", {}):
                st.error(notes[0])
                return
            new[col] = A.TYPE_ROLES[choice]
        if reset:
            new = {}
        if new != saved:
            st.session_state.column_types[name] = new
            st.session_state.cleaning.pop(name, None)  # the cleaned copy was made with the old types
            if reset:
                _new_widgets("type_run")
            st.rerun()


# ----------------------------------------------------------------------------- chart builder
def _partial_periods(full_dates, start, end, code):
    """Weeks, months, quarters or years only partly covered by the data or cut short by the date filter."""
    out = set(A.incomplete_periods(full_dates, "MS" if code == "M" else code))
    if code != "D":
        if start is not None and start > full_dates.min().normalize() and start > start.to_period(code).start_time:
            out.add(start.to_period(code))
        if end is not None and end < full_dates.max().normalize() and end < end.to_period(code).end_time.normalize():
            out.add(end.to_period(code))
    return out


def _render_chart_builder(full, df, roles, dcol, start, end, name):
    """`df` is the filtered data; `full` is only used to tell which periods are partly covered."""
    st.subheader("Chart builder")
    nums = [c for c, r in roles.items() if r == "numeric"]
    dates = [c for c, r in roles.items() if r == "datetime"]
    cats = [c for c, r in roles.items() if r in ("categorical", "boolean")]
    few = [c for c in nums if df[c].nunique() <= 30]  # e.g. year or star rating: usable as groups too

    kind = st.selectbox("Chart type", ["Bar", "Line", "Pie", "Box", "Scatter", "Histogram"], key=f"cb_kind_{name}")
    a, b, c = st.columns(3)
    key = f"cb_{name}_{kind}"
    y, agg, period, split = None, "Total", None, None

    if kind in ("Bar", "Line", "Pie"):
        groups = {"Bar": cats + dates + few, "Line": dates + few, "Pie": cats + few}[kind]
        if not groups:
            st.info(f"This data has no column suitable for a {kind.lower()} chart.")
            return
        x = a.selectbox("Over" if kind == "Line" else "Group by", groups, key=f"{key}_x")
        values = [v for v in nums if v != x and (kind != "Pie" or A.is_additive(v))]
        value = b.selectbox("Value", ["Row count", *values], index=1 if values else 0, key=f"{key}_y")
        y = None if value == "Row count" else value
        if y and kind != "Pie":
            options = list(charts.AGGS)
            agg = c.selectbox("Summary", options, index=0 if A.metric_agg(y) == "sum" else 1, key=f"{key}_agg_{y}")
        if x in dates:
            period = st.selectbox("Group dates by", list(charts.PERIODS), key=f"{key}_period")
    elif kind == "Box":
        if not nums:
            st.info("A box plot needs a numeric column.")
            return
        y = a.selectbox("Value", nums, key=f"{key}_y")
        group = b.selectbox("Group by", ["(no grouping)", *[v for v in cats + few if v != y]], key=f"{key}_x")
        x = y if group == "(no grouping)" else group
    else:
        if len(nums) < (2 if kind == "Scatter" else 1):
            st.info("A scatter plot needs two numeric columns." if kind == "Scatter"
                    else "A histogram needs a numeric column.")
            return
        x = a.selectbox("X axis" if kind == "Scatter" else "Value", nums, key=f"{key}_x")
        if kind == "Scatter":
            y = b.selectbox("Y axis", [v for v in nums if v != x], key=f"{key}_y")

    if kind != "Pie":
        splits = [v for v in cats if v != x and df[v].nunique() <= 10]
        chosen = st.selectbox("Split by (colour)", ["(none)", *splits], key=f"{key}_split")
        split = None if chosen == "(none)" else chosen

    fig, notes = charts.custom_chart(df, kind, x, y, agg, split, period)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key="cb_chart")
    if period and (y is None or agg == "Total"):
        code = charts.PERIODS[period]
        chosen_dates = A.naive_dates(df, x).dropna()
        limits = (start, end) if x == dcol else (None, None)  # the date filter applies to its own column only
        partial = _partial_periods(A.naive_dates(full, x).dropna(), *limits, code)
        shown = sorted(partial & set(chosen_dates.dt.to_period(code)))
        if shown:
            notes.append("Partly covered, so its total is expected to be lower: "
                         + ", ".join(A.period_label(p, code) for p in shown) + ".")
    for note in notes:
        st.caption(note)


# ----------------------------------------------------------------------------- dashboard
def _dashboard_filters(df, name, roles):
    """Returns (rows matching the category filters, date column, start, end). Dates are not applied here,
    so growth can still look back to months before the chosen range."""
    dates = [c for c, r in roles.items() if r == "datetime"]
    dcol = start = end = None
    mask = pd.Series(True, index=df.index)
    with st.expander("🔎 Filters (this dashboard only)"):
        if dates:
            a, b = st.columns(2)
            dcol = a.selectbox("Date column", dates, key=f"dash_date_{name}")
            d = A.naive_dates(df, dcol).dropna()
            if not d.empty:
                lo, hi = d.min().date(), d.max().date()
                picked = b.date_input("Date range", (lo, hi), min_value=lo, max_value=hi,
                                      key=f"range_{name}_{dcol}_{lo}_{hi}_{st.session_state.get('flt_run', 0)}")
                if len(picked) == 2 and tuple(picked) != (lo, hi):  # one date = still choosing
                    start, end = map(pd.Timestamp, picked)
        cats = A.item_columns(df, max_items=50)[:6]
        if cats:
            for i, col in enumerate(cats):
                if i % 3 == 0:
                    cols = st.columns(3)
                labels = A.clean_labels(df[col])
                chosen = cols[i % 3].multiselect(col, sorted(labels.unique()), key=f"flt_{name}_{col}_{st.session_state.get('flt_run', 0)}",
                                                 placeholder="All")
                if chosen:
                    mask &= labels.isin(chosen)
        st.button("Reset filters", key="dash_reset", on_click=_new_widgets, args=("flt_run",))
    return df[mask], dcol, start, end


def _render_growth(base, view, full_dates, dcol, start, end, nums, name):
    """Month-on-month and year-on-year growth. `base` ignores the date range; `view` respects it."""
    st.subheader("Growth")
    months = pd.period_range(full_dates.min(), full_dates.max(), freq="M")
    dates = A.naive_dates(base, dcol)
    partial = A.partial_months(full_dates, start, end)
    complete = ~months.isin(list(partial))
    shown = (months >= (start or full_dates.min()).to_period("M")) & (months <= (end or full_dates.max()).to_period("M"))
    usable = months[shown & complete]
    series = lambda col: A.monthly_values(base, dates, col, months)  # noqa: E731
    kpis = [label.split(" ", 1) for label, _ in A.kpi_candidates(view)]
    if len(usable) and kpis:
        last = usable[-1]
        rows = []
        for kind, col in kpis:
            s = series(col).where(complete)
            at = lambda x: x.get(last)  # noqa: E731
            rows.append({"Metric": f"{kind} {col}", f"{last.start_time:%b %Y}": at(s), "Previous month": at(s.shift(1)),
                         "MoM %": at(A.growth_pct(s, 1)), "Same month last year": at(s.shift(12)),
                         "YoY %": at(A.growth_pct(s, 12))})
        table = pd.DataFrame(rows).set_index("Metric")
        st.dataframe(table.style.format("{:,.2f}", na_rep="—").format("{:+.1f}%", subset=["MoM %", "YoY %"], na_rep="—"),
                     width="stretch")
        st.caption(f"Latest complete month in the selection: {last.start_time:%b %Y}. A dash means there is no "
                   "complete month to compare with.")
    else:
        st.info("No complete month in the selection, so growth is not calculated.")

    a, b = st.columns(2)
    col = a.selectbox("Metric", nums, key=f"dash_metric_{name}")
    what = b.selectbox("Show", ["Monthly value", "Month-on-month %", "Year-on-year %"], key="dash_show")
    s = series(col)
    word = "total" if A.metric_agg(col) == "sum" else "average"
    x = months.to_timestamp()
    if what == "Monthly value":
        fig = go.Figure(go.Scatter(x=x[shown], y=s.where(complete)[shown], mode="lines+markers", name="Complete month"))
        if (shown & ~complete).any():
            fig.add_trace(go.Scatter(x=x[shown & ~complete], y=s[shown & ~complete], mode="markers",
                                     name="Partly covered month", marker=dict(symbol="circle-open", size=11)))
        fig.update_layout(template=T, title=f"Monthly {word} of {col}")
    else:
        pct = A.growth_pct(s.where(complete), 1 if what == "Month-on-month %" else 12)[shown]
        if pct.isna().all():
            st.info("Not enough complete months to show this growth.")
            return
        fig = go.Figure(go.Bar(x=x[shown], y=pct, marker_color=["#A6533C" if p < 0 else "#78866B" for p in pct]))
        fig.update_layout(template=T, title=f"{what} of monthly {word} {col}")
    st.plotly_chart(fig, width="stretch", key="dash_growth_chart")


def render_dashboard(ctx):
    full, k = ctx.df, ctx.name
    roles = A.infer_roles(full)
    base, dcol, start, end = _dashboard_filters(full, k, roles)
    base = base.copy()
    base.attrs = {**full.attrs, "role_overrides": roles}  # a small selection must not change column types
    df = base
    if start is not None:
        d = A.naive_dates(base, dcol).dt.normalize()
        df = base[(d >= start) & (d <= end)]
    if len(df) == 0:
        st.warning("No rows match these filters.")
        return
    if len(df) < len(full):
        st.info(f"Filtered: showing {len(df):,} of {len(full):,} rows.")

    c = st.columns(4)
    c[0].metric("Rows", f"{len(df):,}")
    c[1].metric("Columns", df.shape[1])
    c[2].metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c[3].metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    kpis = A.kpi_candidates(df)
    if kpis:
        st.subheader("Key metrics")
        cols = st.columns(len(kpis))
        for col, (label, val) in zip(cols, kpis):
            col.metric(label, f"{val:,.2f}")
        st.caption("Identifier columns are excluded. Amounts/volumes are summed; rates, prices and scores are averaged.")

    nums = [c for c, r in roles.items() if r == "numeric"]
    cats = [c for c, r in roles.items() if r == "categorical"]
    left, right = st.columns(2)
    with left:
        if nums:
            col = st.selectbox("Distribution of", nums, key=f"dash_num_{k}")
            st.plotly_chart(px.histogram(df, x=col, template=T, title=f"Distribution: {col}"), width="stretch")
    with right:
        if cats:
            col = st.selectbox("Top categories of", cats, key=f"dash_cat_{k}")
            top = df[col].astype(str).str.strip().value_counts().head(10).reset_index()
            top.columns = [col, "Count"]
            st.plotly_chart(px.bar(top, x=col, y="Count", template=T, title=f"Top {col}"), width="stretch")
    if dcol and nums:
        full_dates = A.naive_dates(full, dcol).dropna()
        if not full_dates.empty:
            _render_growth(base, df, full_dates, dcol, start, end, nums, k)
    _render_chart_builder(full, df, roles, dcol, start, end, k)
    with st.expander("👀 Preview data"):
        st.dataframe(df.head(100), width="stretch")
    with st.expander("📋 Column profile (inferred roles)"):
        st.dataframe(A.column_profile(df), width="stretch")


# ----------------------------------------------------------------------------- AI analyst
def _explain(ctx, code: str, language: str, key: str):
    """In Explain mode, offer an AI explanation of code or SQL. Asked for on click, then remembered."""
    if not st.session_state.get("explain_mode") or not code.strip() or not ctx.router.configured:
        return
    cache = st.session_state.explanations
    if (language, code) not in cache:
        if not st.button(f"🎓 Explain this {language}", key=key):
            return
        try:
            with st.spinner("Writing a simple explanation…"):
                cache[(language, code)] = agent.explain_code(ctx.router, code, language, list(ctx.df.columns))
        except LLMUnavailable as exc:
            st.error(str(exc))
            return
    st.info(_plain(cache[(language, code)]))


def show_outcome(o: agent.AnalysisOutcome, ctx):
    if o.code:
        with st.expander("🔧 Generated code (what was actually executed)"):
            st.code(o.code, language="python")
        _explain(ctx, o.code, "Python code", f"explain_{o.timestamp}")
    if not o.ok:
        st.error(f"Could not produce a reliable answer after {o.attempts} attempt(s).\n\n{o.error}")
        return
    st.caption(f"{o.attempts} attempt(s) · sandbox {o.runtime_s:.2f}s · model: {o.provider}")
    st.subheader("📌 Answer")
    res = o.result
    if isinstance(res, pd.DataFrame):
        st.dataframe(res.head(200), width="stretch")
        if o.truncated:
            st.caption("Result truncated to the first 1,000 rows.")
        st.download_button("⬇ Download result CSV", res.to_csv(index=False), "analysis_result.csv", "text/csv",
                           key=f"csv_{o.timestamp}")
        fig = charts.auto_chart(res)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key=f"fig_{o.timestamp}")
    elif o.kind == "json":
        st.json(res)
    else:
        st.success(_plain(_fmt(res)))
    if o.insights:
        st.subheader("📈 AI interpretation")
        st.markdown(_plain(o.insights))
        if o.traceable and o.traceable[1]:
            hit, tot = o.traceable
            st.caption(f"Number check: {hit} of {tot} numbers quoted above appear in the computed result "
                       "(others may be derived or wrong - verify). The explanation is AI-written; the table is computed.")


def _run(ctx, question: str, context: str = ""):
    with st.status("Analyzing…", expanded=False) as status:
        try:
            o = agent.run_analysis(ctx.router, ctx.df, question, dataset=ctx.name, context=context)
        except LLMUnavailable as exc:
            status.update(label="AI model unavailable", state="error")
            st.error(str(exc))
            return None
        status.update(label="Done" if o.ok else "Failed", state="complete" if o.ok else "error")
    st.session_state.history.append(o)
    return o


def _chat_context(turns, last=3) -> str:
    """What the AI is told about the conversation: the latest successful turns."""
    return "\n\n".join(f"Question: {o.question}\nCode:\n{o.code[:800]}\nResult:\n{agent.result_to_text(o.result, 600)}"
                       for o in [t for t in turns if t.ok][-last:])


def render_ai_analyst(ctx):
    if not _need_llm(ctx):
        return
    turns = [o for o in st.session_state.history if o.dataset == ctx.name]
    sugg = st.session_state.suggestions
    with st.expander("💡 Suggested questions", expanded=not turns):
        if st.button("🔄 Refresh", key="refresh_sugg") or ctx.name not in sugg:
            try:
                sugg[ctx.name] = agent.suggest_questions(ctx.router, ctx.df)
            except LLMUnavailable as exc:
                sugg[ctx.name] = []
                st.warning(f"Could not generate suggestions: {exc}")
        for i, q in enumerate(sugg.get(ctx.name, [])):
            if st.button(q, key=f"sugg_{i}"):
                st.session_state.pending_question = q

    chat = st.container()  # created before the input so new messages appear above it
    typed = st.chat_input("Ask about your data, then follow up", key="ask_chat")
    question = st.session_state.pop("pending_question", None) or (typed or "").strip() or None
    with chat:
        for o in turns[-10:]:
            with st.chat_message("user"):
                st.markdown(_plain(o.question))
            with st.chat_message("assistant"):
                show_outcome(o, ctx)
        if question:
            with st.chat_message("user"):
                st.markdown(_plain(question))
            with st.chat_message("assistant"):
                o = _run(ctx, question, _chat_context(turns))
                if o is not None:
                    show_outcome(o, ctx)


# ----------------------------------------------------------------------------- documents (RAG)
def render_rag(ctx):
    st.caption("Ask questions across uploaded PDF/TXT documents. Answers cite their source passages.")
    if not ctx.docs:
        st.info("Upload a PDF or TXT file in the sidebar (or load the sample data) to use document Q&A.")
        return
    if not _need_llm(ctx):
        return
    sig = rag.signature(ctx.docs)
    if st.session_state.kb_sig != sig:
        with st.spinner("Indexing documents…"):
            kb, notes = rag.KnowledgeBase.build(ctx.docs, ctx.embedder)
        st.session_state.update(kb=kb, kb_sig=sig, kb_notes=notes, rag_history=[])
    kb = st.session_state.kb
    for n in st.session_state.kb_notes:
        st.warning(n)
    st.caption(f"Index: {len(kb.chunks)} passages from {len(ctx.docs)} file(s) · retrieval: {kb.backend}")
    with st.form("rag_form"):
        q = st.text_input("Question", placeholder="What is the discount policy?")
        go_ = st.form_submit_button("🔎 Search documents", type="primary")
    if go_ and q.strip():
        with st.spinner("Searching…"):
            try:
                text, hits = rag.answer(ctx.router, kb, q.strip())
                st.session_state.rag_history.append({"q": q.strip(), "a": text, "hits": hits})
            except LLMUnavailable as exc:
                st.error(str(exc))
    for item in reversed(st.session_state.rag_history):
        st.markdown(f"**❓ {item['q']}**")
        st.markdown(_plain(item["a"]))
        if item["hits"]:
            with st.expander("📌 Retrieved passages"):
                for c, s in item["hits"]:
                    st.markdown(f"**{c.label}** · score {s:.2f}")
                    st.caption(c.text[:500])
        st.divider()


# ----------------------------------------------------------------------------- evaluation
def render_evaluation(ctx):
    st.caption("Measured from real runs. Execution metrics show reliability; the benchmark measures correctness.")
    hist = [o for o in st.session_state.history]
    s = E.summarize_history(hist)
    if s:
        c = st.columns(5)
        c[0].metric("Questions run", s["runs"])
        c[1].metric("Executed successfully", f"{s['execution_success_pct']:.0f}%")
        c[2].metric("Right on first try", f"{s['first_try_pct']:.0f}%")
        c[3].metric("Avg attempts", f"{s['avg_attempts']:.2f}")
        c[4].metric("Numbers traceable", "n/a" if s["traceable_pct"] is None else f"{s['traceable_pct']:.0f}%")
        st.dataframe(pd.DataFrame([{"Time": pd.to_datetime(o.timestamp, unit="s").strftime("%H:%M:%S"),
                                    "Question": o.question, "OK": o.ok, "Attempts": o.attempts,
                                    "Sandbox s": round(o.runtime_s, 2), "Model": o.provider} for o in hist]),
                     width="stretch")
        st.caption("'Executed successfully' means the code ran and returned something - not that the answer is right. "
                   "Use the benchmark below for correctness.")
    else:
        st.info("No questions have been run yet. Ask something in the 🤖 AI Analyst tab.")

    st.subheader("✅ Accuracy benchmark")
    st.caption("Generates questions whose true answers are computed directly with pandas, asks the AI the same "
               "questions, and checks the numbers match.")
    if not _need_llm(ctx):
        return
    if st.button("▶ Run benchmark on this dataset", key="run_bench"):
        rows = []
        bar = st.progress(0.0)
        bench = E.build_benchmark(ctx.df)
        for i, (q, expected, kind) in enumerate(bench):
            try:
                o = agent.run_analysis(ctx.router, ctx.df, q, dataset=ctx.name, with_insights=False)
                correct = o.ok and E.check_answer(o.result, expected, kind)
                got = agent.result_to_text(o.result, 80).replace("\n", " ") if o.ok else o.error[:80]
            except LLMUnavailable as exc:
                st.error(str(exc))
                break
            rows.append({"Question": q, "Expected": str(round(expected, 4) if isinstance(expected, float) else expected),
                         "AI answer": got, "Correct": correct, "Attempts": o.attempts})
            bar.progress((i + 1) / len(bench))
        st.session_state.benchmark = {"dataset": ctx.name, "rows": rows}
    bm = st.session_state.get("benchmark")
    if bm and bm["dataset"] == ctx.name and bm["rows"]:
        rows = bm["rows"]
        acc = 100 * sum(r["Correct"] for r in rows) / len(rows)
        st.metric("Benchmark accuracy", f"{acc:.0f}%", help=f"{len(rows)} questions")
        st.dataframe(pd.DataFrame(rows), width="stretch")


# ----------------------------------------------------------------------------- SQL
def render_sql(ctx):
    alias = Path(ctx.name).stem
    st.caption(f"Query the table **`data`** (or `{alias}`). SQLite is built into Python - nothing to install. "
               "Only read-only SELECT queries can run, enforced by the database itself.")
    with st.expander("Columns you can use"):
        st.code(", ".join(f'"{c}"' for c in ctx.df.columns))
    if "sql_text" not in st.session_state:
        st.session_state.sql_text = "SELECT * FROM data LIMIT 10"
    if ctx.router.configured:
        q = st.text_input("Ask in English", placeholder="Show total revenue by region", key="sql_q")
        if st.button("🤖 Generate & run SQL", key="sql_gen") and q.strip():
            try:
                sql, res, err = sql_engine.generate_and_run(ctx.router, q.strip(), ctx.df, alias)
                st.session_state.sql_text, st.session_state.sql_result, st.session_state.sql_err = sql, res, err
                st.session_state.sql_ds = ctx.name
            except LLMUnavailable as exc:
                st.error(str(exc))
    else:
        st.info("🤖 Natural-language SQL needs an LLM key. You can still write SQL by hand below.")
    sql = st.text_area("SQL (editable)", key="sql_text", height=120)
    _explain(ctx, sql, "SQL query", "explain_sql")
    if st.session_state.get("explain_mode") and not ctx.router.configured:
        st.caption("🎓 Explaining SQL needs an LLM key.")
    if st.button("▶ Run SQL", key="sql_run") and sql.strip():
        try:
            st.session_state.sql_result, st.session_state.sql_err = sql_engine.run_select(ctx.df, sql, alias), ""
            st.session_state.sql_ds = ctx.name
        except ValueError as exc:
            st.session_state.sql_result, st.session_state.sql_err = None, str(exc)
            st.session_state.sql_ds = ctx.name
    current = st.session_state.get("sql_ds") == ctx.name
    if current and st.session_state.get("sql_err"):
        st.error(st.session_state.sql_err)
    res = st.session_state.get("sql_result") if current else None
    if res is not None:
        st.dataframe(res, width="stretch")
        st.download_button("⬇ Download SQL result", res.to_csv(index=False), "sql_result.csv", "text/csv")
        fig = charts.auto_chart(res)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------- cleaning
def render_cleaning(ctx):
    st.caption("Review what would change, choose the steps, then apply. Your original data is never modified.")
    quality = A.quality_report(ctx.df)
    st.subheader("Data quality")
    a, b = st.columns([1, 3])
    a.metric("Quality score", f"{quality['score']} / 100",
             help="Weighted average of the five checks. In each check, every 1% of affected values costs 4 points. "
                  "It is a guide to tidiness, not proof that the values are correct.")
    a.caption(f"Rating: **{quality['grade']}**")
    b.dataframe(quality["checks"], width="stretch", hide_index=True)
    if not quality["columns"].empty:
        with st.expander("Type and outlier checks by column", expanded=True):
            st.dataframe(quality["columns"], width="stretch", hide_index=True)
    st.subheader("Cleaning steps")
    actions = A.propose_cleaning(ctx.df)
    if not actions:
        st.success("Nothing to clean automatically.")
        return
    chosen = [a.key for a in actions
              if st.checkbox(f"{a.title}  — **{a.count:,}** affected", value=a.default, key=f"clean_{ctx.name}_{a.key}")]
    if st.button("🧹 Apply selected steps", key="clean_apply"):
        before = int(ctx.df.isna().sum().sum())
        cleaned, log = A.apply_cleaning(ctx.df, chosen)
        score_after = A.quality_report(cleaned)["score"]
        log.append(f"Data quality score: {quality['score']} before, {score_after} after")
        st.session_state.cleaning[ctx.name] = {"df": cleaned, "log": log, "before": before,
                                               "after": int(cleaned.isna().sum().sum()),
                                               "rows": (len(ctx.df), len(cleaned))}
    res = st.session_state.cleaning.get(ctx.name)
    if res:
        c = st.columns(3)
        c[0].metric("Rows", f"{res['rows'][1]:,}", f"{res['rows'][1] - res['rows'][0]:,}")
        c[1].metric("Missing before", f"{res['before']:,}")
        c[2].metric("Missing after", f"{res['after']:,}")
        st.markdown("**Audit log**\n" + "\n".join(f"- {line}" for line in res["log"]))
        st.dataframe(res["df"].head(100), width="stretch")
        a, b = st.columns(2)
        a.download_button("⬇ Download cleaned CSV", res["df"].to_csv(index=False), "cleaned_data.csv", "text/csv")
        if b.button("✅ Use cleaned data for analysis", key="clean_use"):
            st.session_state.derived[f"{ctx.name} (cleaned)"] = res["df"]
            st.session_state.next_dataset = f"{ctx.name} (cleaned)"
            st.toast("Switched to the cleaned dataset")
            st.rerun()


# ----------------------------------------------------------------------------- forecast
def _forecast_figure(ser, fdf, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ser.index, y=ser.values, mode="lines", name="History"))
    fig.add_trace(go.Scatter(x=fdf["ds"], y=fdf["yhat_upper"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fdf["ds"], y=fdf["yhat_lower"], mode="lines", fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(166,83,60,0.18)", name="Interval"))
    fig.add_trace(go.Scatter(x=fdf["ds"], y=fdf["yhat"], mode="lines+markers", name="Forecast"))
    fig.update_layout(template=T, title=title)
    return fig


def _render_group_forecasts(g):
    st.subheader(f"Forecast by {g['column']}")
    st.dataframe(g["table"], width="stretch", hide_index=True)
    total = "totals" if g["agg"] == "sum" else "averages"
    st.caption(f"'Last' and 'Next' are {total} over that many periods. Each {g['column']} is forecast on its own, "
               "so they will not add up exactly to the overall forecast. Smaller groups are usually less reliable."
               + (f" {g['left_out']} smaller group(s) are not shown." if g["left_out"] else ""))
    if not g["series"]:
        st.info(f"No {g['column']} has enough history to forecast.")
        return
    pick = st.selectbox("Show chart for", list(g["series"]), key="fc_group_pick")
    ser, fdf = g["series"][pick]
    st.plotly_chart(_forecast_figure(ser, fdf, f"Forecast: {pick}"), width="stretch", key="fc_group_chart")
    every = pd.concat([f.assign(**{g["column"]: k}) for k, (_, f) in g["series"].items()], ignore_index=True)
    st.download_button("⬇ Download all group forecasts CSV", every.to_csv(index=False), "group_forecasts.csv",
                       "text/csv", key="fc_group_csv")


def render_forecast(ctx):
    roles = A.infer_roles(ctx.df)
    dates = [c for c, r in roles.items() if r == "datetime"]
    nums = [c for c, r in roles.items() if r == "numeric"]
    if not dates or not nums:
        st.warning("Forecasting needs one date column and one numeric column.")
        return
    c = st.columns(4)
    dcol = c[0].selectbox("Date column", dates, key="fc_date")
    tcol = c[1].selectbox("Target", nums, key="fc_target")
    freq_name = c[2].selectbox("Frequency", list(A.FREQS), index=2, key="fc_freq")
    agg = c[3].selectbox("Aggregate per period", ["sum", "mean"], key="fc_agg")
    d = st.columns(3)
    horizon = d[0].slider("Periods to forecast", 3, 60, 6, key="fc_h")
    model = d[1].selectbox("Model", ["auto", *A.available_models()], key="fc_model",
                           format_func=lambda k: A.MODELS.get(k, "Auto (most accurate on past data)"))
    drop_partial = d[2].checkbox("Drop incomplete first/last periods", value=True, key="fc_drop")
    split = st.selectbox("Also forecast each (optional)", ["None", *A.item_columns(ctx.df, max_items=200)], key="fc_split")
    if st.button("🔮 Generate forecast", key="fc_go"):
        freq, m = A.FREQS[freq_name]
        try:
            ser = A.build_series(ctx.df, dcol, tcol, freq, agg, drop_partial)
            if len(ser) < 8:
                st.error(f"Only {len(ser)} periods of history - too little to forecast. Try a finer frequency.")
            else:
                with st.spinner("Testing the models on past data…"):
                    fdf, bt = A.forecast(ser, horizon, freq, m, model)
                    groups = None if split == "None" else A.group_forecasts(
                        ctx.df, dcol, tcol, split, ser, horizon, freq, m, agg, model)
                used = fdf.attrs["model"]
                label = A.MODELS[used] + (" (chosen automatically)" if model == "auto" else "")
                st.session_state.forecast = {"ser": ser, "fdf": fdf, "bt": bt, "target": tcol, "model": label, "used": used,
                                             "dataset": ctx.name, "freq": freq_name, "horizon": horizon,
                                             "checks": A.forecast_checks(ser, horizon, m, bt), "groups": groups}
        except Exception as exc:
            st.error(f"Forecast failed: {exc}")
    fc = st.session_state.get("forecast")
    if not fc or fc["dataset"] != ctx.name:
        return
    if fc["ser"].attrs.get("dropped"):
        st.caption("Left out because the data only partly covers them: " + ", ".join(fc["ser"].attrs["dropped"]))
    st.markdown(f"**Model used:** {fc['model']}")
    if not A.smoothing_available():
        st.caption("Exponential smoothing is not installed. Run `pip install -r requirements.txt` and restart.")
    checks = fc["checks"]
    box = {"High": st.success, "Medium": st.warning, "Low": st.error}[checks["rating"]]
    box(f"**Reliability: {checks['rating']}**\n\n" + "\n".join(f"- {x}" for x in checks["reasons"]))
    for note in checks["notes"]:
        st.caption("⚠️ " + note)
    bt = fc["bt"]
    if bt:
        m1, m2, m3 = st.columns(3)
        m1.metric("Backtest MAPE", "n/a" if bt["mape_pct"] is None else f"{bt['mape_pct']:.1f}%",
                  help=f"Average over {bt['windows']} test(s): the model is re-fit on earlier data and scored on the next {bt['holdout_periods']} periods.")
        m2.metric("Backtest MAE", f"{bt['mae']:,.1f}")
        imp = bt["improvement_vs_naive_pct"]
        m3.metric("vs. naive 'repeat last value'", "n/a" if imp is None else f"{imp:+.0f}%",
                  help="Positive = more accurate than the simplest possible forecast.")
        if fc["used"] == "naive":
            st.info("The forecast just repeats the last value, shown as a flat line."
                       + (" No other model did better on held-out data." if "chosen" in fc["model"] else ""))
    if bt:
        with st.expander("Model comparison"):
            table = pd.DataFrame([{"Model": A.MODELS[k], "MAE": round(x["mae"], 2),
                                   "MAPE %": None if x["mape_pct"] is None else round(x["mape_pct"], 1),
                                   "Worst test MAE": round(x["worst_mae"], 2),
                                   "Beat repeat-last": "—" if k == "naive" else f"{x['beats_naive']} of {bt['windows']}",
                                   "Used": "✓" if k == fc["used"] else ""} for k, x in bt["scores"].items()])
            st.dataframe(table.sort_values("MAE"), width="stretch", hide_index=True)
            st.caption(f"Lower is better. All models are scored on the same {bt['windows']} past window(s) of "
                       f"{bt['holdout_periods']} periods. Picking the winner on them makes its score somewhat optimistic.")
            if bt["windows"] == 1:
                st.warning("The history only allows one test, so this ranking may be down to chance.")
    ser, fdf = fc["ser"], fc["fdf"]
    st.plotly_chart(_forecast_figure(ser, fdf, f"Forecast: {fc['target']}"), width="stretch", key="fc_chart")
    st.dataframe(fdf, width="stretch")
    st.download_button("⬇ Download forecast CSV", fdf.to_csv(index=False), "forecast.csv", "text/csv")
    if fc["groups"]:
        _render_group_forecasts(fc["groups"])


# ----------------------------------------------------------------------------- root cause
def _render_price_volume_mix(ctx, dcol, target, code, previous, current, labels) -> str:
    """Why a revenue total moved: more units, different products, or different prices."""
    st.markdown("**⚖️ Price, volume and product mix**")
    if A.is_quantity(target):
        st.info("Choose a money metric such as revenue or sales to split its change.")
        return ""
    nums = [c for c, r in A.infer_roles(ctx.df).items() if r == "numeric" and c != target and A.is_additive(c)]
    items = A.item_columns(ctx.df)
    if not nums or not items:
        st.info("This split needs a quantity column and a product-like column.")
        return ""
    a, b = st.columns(2)
    guess = next((c for c in nums if A.is_quantity(c)), None)
    options = ["None", *nums]
    qty = a.selectbox("Quantity column", options, index=options.index(guess) if guess else 0,
                      key=f"pvm_qty_{ctx.name}")
    item = b.selectbox("Product column", items, key=f"pvm_item_{ctx.name}")
    if qty == "None":
        st.info("Choose the column that holds the number of units sold.")
        return ""
    p = A.price_volume_mix(ctx.df, dcol, target, qty, item, code, previous, current)
    if p is None:
        st.info(f"No {item} was sold in both periods, so prices can't be compared.")
        return ""
    effects = [("Volume", "volume"), ("Mix", "mix"), ("Price", "price")]
    if abs(p["new / dropped"]) > 1e-9:
        effects.append(("New / dropped", "new / dropped"))
    for col, (label, k) in zip(st.columns(len(effects)), effects):
        col.metric(label, f"{p[k]:+,.0f}")
    st.plotly_chart(charts.waterfall([e[0] for e in effects], [p[e[1]] for e in effects], p["previous"],
                                     p["previous"] + p["change"], *labels), width="stretch", key="pvm_waterfall")
    st.caption(f"Adds up to {p['change']:+,.0f}. Volume: more or fewer units. Mix: a shift towards dearer or cheaper "
               f"items. Price: change in average {target} per unit of each {item}, discounts included."
               + (f" {p['skipped']:,} row(s) with missing values are not counted." if p["skipped"] else ""))
    with st.expander(f"Effects by {item}"):
        st.dataframe(p["table"], width="stretch", hide_index=True)
    return A.pvm_text(p, target, qty, item)


def _render_period_comparison(ctx, target) -> str:
    """'What changed' section: computed without AI. Returns the same facts as text."""
    st.subheader("📉 What changed between two periods")
    dates = [c for c, r in A.infer_roles(ctx.df).items() if r == "datetime"]
    if not dates or not target:
        st.info("This comparison needs a date column and a numeric metric.")
        return ""
    if not A.is_additive(target):
        st.info(f"`{target}` can't be added up across rows. Choose a total such as sales, revenue or quantity.")
        return ""
    a, b = st.columns(2)
    dcol = a.selectbox("Date column", dates, key=f"cmp_date_{ctx.name}")
    code = A.PERIODS[b.selectbox("Compare by", list(A.PERIODS), key="cmp_by")]
    periods, partial = A.list_periods(ctx.df, dcol, code)
    if len(periods) < 2:
        st.info("The data covers only one such period. Choose a shorter one.")
        return ""
    full = [p for p in periods if p not in partial]
    before, now = full[-2:] if len(full) >= 2 else periods[-2:]
    label = lambda p: A.period_label(p, code) + (" (partial)" if p in partial else "")
    key = f"{ctx.name}_{dcol}_{code}"
    c, d = st.columns(2)
    previous = c.selectbox("From", periods, index=periods.index(before), format_func=label, key=f"cmp_from_{key}")
    current = d.selectbox("To", periods, index=periods.index(now), format_func=label, key=f"cmp_to_{key}")
    if previous == current:
        st.info("Choose two different periods.")
        return ""
    if {previous, current} & partial:
        st.warning("A partial period is selected, so part of the change may be missing data rather than real.")
    cmp = A.compare_periods(ctx.df, dcol, target, code, previous, current)
    m1, m2, m3 = st.columns(3)
    m1.metric(label(previous), f"{cmp['previous']:,.6g}")
    m2.metric(label(current), f"{cmp['current']:,.6g}")
    m3.metric("Change", f"{cmp['change']:+,.6g}", None if cmp["pct"] is None else f"{cmp['pct']:+.1f}%")
    if cmp["skipped"]:
        st.caption(f"{cmp['skipped']:,} row(s) without a date or {target} value are not counted.")
    if not cmp["tables"]:
        st.info("No category column (2 to 50 different values) to break the change down by.")
    if cmp["tables"]:
        tables = dict(cmp["tables"])
        dim = st.selectbox("Waterfall: change by", list(tables), key=f"wf_dim_{ctx.name}")
        st.plotly_chart(charts.waterfall(tables[dim][dim], tables[dim]["change"], cmp["previous"], cmp["current"],
                                         label(previous), label(current)), width="stretch", key="dim_waterfall")
        st.session_state.rc_bridge = {"labels": tables[dim][dim].tolist(), "changes": tables[dim]["change"].tolist(),
                                      "start": cmp["previous"], "end": cmp["current"], "start_label": label(previous),
                                      "end_label": label(current), "title": f"Change in {target} by {dim}"}
    for i, (dim, table) in enumerate(cmp["tables"]):
        with st.expander(f"By {dim}", expanded=i == 0):
            st.dataframe(table, width="stretch", hide_index=True)
    if cmp["tables"]:
        st.caption("Most uneven breakdown first. Each table adds up to the same total change, so don't add tables "
                   "together. A share above 100% means other groups moved the opposite way.")
    split = _render_price_volume_mix(ctx, dcol, target, code, previous, current, (label(previous), label(current)))
    return "\n".join(filter(None, [A.comparison_text(cmp, target, label(previous), label(current)), split]))


def _plain(text) -> str:
    """Streamlit reads $...$ as a maths formula and ~...~ as strikethrough: show both as written."""
    parts = re.split(r"(```.*?```|`[^`]*`)", str(text), flags=re.S)  # odd entries are code: leave them
    parts[::2] = [re.sub(r"(?<!\\)([$~])", r"\\\1", p) for p in parts[::2]]
    return "".join(parts)


def _split_views(answer: str):
    """(business, technical) parts of the AI answer; technical is empty if the model ignored the format."""
    parts = re.split(r"(?im)^[#*\s]*technical view[*:\s]*$", answer, maxsplit=1)
    business = re.sub(r"(?im)^[#*\s]*business view[*:\s]*$", "", parts[0]).strip()
    technical = parts[1].strip() if len(parts) == 2 else ""
    return (business, technical) if business and technical else (answer, "")


def render_root_cause(ctx):
    nums = [c for c, r in A.infer_roles(ctx.df).items() if r == "numeric"]
    issue = st.text_input("Describe the business problem", placeholder="Revenue dropped in recent months", key="rc_issue")
    target = st.selectbox("Metric to investigate", nums or [None], key="rc_target")
    st.session_state.rc_bridge = None  # set again below when a comparison can be drawn
    comparison = _render_period_comparison(ctx, target)
    if _need_llm(ctx) and st.button("🔎 Analyze root cause", key="rc_go") and issue.strip():
        with st.spinner("Computing evidence and analyzing…"):
            try:
                ev, ans = agent.root_cause(ctx.router, ctx.df, issue.strip(), target, comparison)
                st.session_state.root_cause = {"dataset": ctx.name, "issue": issue.strip(), "evidence": ev, "answer": ans,
                                               "bridge": st.session_state.rc_bridge}
            except LLMUnavailable as exc:
                st.error(str(exc))
    rc = st.session_state.get("root_cause")
    if rc and rc["dataset"] == ctx.name:
        business, technical = _split_views(rc["answer"])
        if technical:
            business_tab, technical_tab = st.tabs(["💼 Business view", "🔬 Technical view"])
            business_tab.markdown(_plain(business))
            technical_tab.markdown(_plain(technical))
            with technical_tab.expander("📐 Computed evidence and method", expanded=True):
                st.code(rc["evidence"], language=None, wrap_lines=True)
        else:
            with st.expander("📐 Computed evidence (facts used)", expanded=True):
                st.code(rc["evidence"], language=None, wrap_lines=True)
            st.markdown(_plain(business))
        st.caption("Correlation is not causation: hypotheses need to be tested before acting on them.")


# ----------------------------------------------------------------------------- relationships
def render_relationships(ctx):
    if len(ctx.dfs) < 2:
        st.info("Upload at least two datasets (or load the sample data) to discover relationships.")
        return
    rels = A.find_relationships(ctx.dfs)
    if not rels:
        st.info("No shared columns with overlapping values were found.")
        return
    st.dataframe(pd.DataFrame(rels), width="stretch")
    st.subheader("🔗 Join preview")
    names = list(ctx.dfs)
    c = st.columns(4)
    left = c[0].selectbox("Left", names, key="j_left")
    right = c[1].selectbox("Right", [n for n in names if n != left], key="j_right")
    keys = sorted(set(ctx.dfs[left].columns) & set(ctx.dfs[right].columns))
    if not keys:
        st.warning("These two datasets share no column names.")
    else:
        key = c[2].selectbox("Join key", keys, key="j_key")
        how = c[3].selectbox("Join type", ["left", "inner", "outer"], key="j_how")
        merged, nl, nr, nm = A.join_preview(ctx.dfs[left], ctx.dfs[right], key, how)
        st.caption(f"Left rows: {nl:,} · Right rows: {nr:,} → Result rows: {nm:,}")
        if nm > max(nl, nr) * 1.05 and how != "outer":
            st.warning("Row count grew: the key is not unique on one side, so rows are being duplicated.")
        st.dataframe(merged.head(50), width="stretch")
        if st.button("➕ Use joined data as a new dataset", key="j_use"):
            st.session_state.derived[f"{left} ⋈ {right}"] = merged
            st.session_state.next_dataset = f"{left} ⋈ {right}"
            st.toast("Switched to the joined dataset")
            st.rerun()
    if ctx.router.configured and st.button("🤖 Ask AI for join advice", key="j_ai"):
        try:
            st.markdown(_plain(agent.relationship_advice(ctx.router, ctx.dfs)))
        except LLMUnavailable as exc:
            st.error(str(exc))


# ----------------------------------------------------------------------------- business templates
def _guess(options: list, pattern: str) -> int:
    return next((i for i, c in enumerate(options) if re.search(pattern, str(c), re.I)), 0)


def _render_pareto(ctx, roles):
    name = ctx.name
    groups = [c for c, r in roles.items() if r != "datetime" and ctx.df[c].nunique() >= 2
              and not pd.api.types.is_float_dtype(ctx.df[c])]
    if not groups:
        st.info("This needs a column that names things, such as product, customer or region.")
        return
    values = sorted((c for c, r in roles.items() if r == "numeric" and A.is_additive(c)),
                    key=lambda c: 0 if re.search(r"revenue|sales|amount", c, re.I) else 1)
    a, b = st.columns(2)
    item = a.selectbox("Rank what?", groups, index=_guess(groups, r"product|item|sku") or _guess(groups, r"categor|customer"),
                       key=f"par_item_{name}")
    choice = b.selectbox("By", [*values, "Row count"], key=f"par_value_{name}")
    table, s = A.pareto(ctx.df, item, None if choice == "Row count" else choice)
    if table is None:
        st.info("There are no positive totals to rank.")
        return
    c = st.columns(3)
    c[0].metric("Ranked", f"{s['items']:,}")
    c[1].metric("Make up about 80%", f"{s['top']:,}", help="Class A in the table.")
    c[2].metric("As a share of all", f"{s['top_pct']:.0f}%")
    st.markdown(f"**{s['top']:,}** of {s['items']:,} values of `{item}` ({s['top_pct']:.0f}%) bring in "
                f"**{s['top_share']:.0f}%** of the total. " +
                ("That is a concentrated pattern: protect these first." if s["top_pct"] <= 30 else
                 "The total is fairly spread out, so no small group dominates."))
    top = table.head(30)
    x = list(range(len(top)))
    fig = go.Figure(go.Bar(x=x, y=top[s["value_name"]], name=s["value_name"], hovertext=top[item]))
    fig.add_trace(go.Scatter(x=x, y=top["Running share %"], name="Running share %", yaxis="y2", mode="lines+markers"))
    fig.update_layout(template=T, title="Largest first" + (" (top 30)" if len(table) > 30 else ""),
                      xaxis=dict(tickvals=x, ticktext=top[item].astype(str).str[:18]),
                      yaxis2=dict(overlaying="y", side="right", range=[0, 105], showgrid=False))
    st.plotly_chart(fig, width="stretch", key="par_chart")
    notes = []
    if s["excluded"]:
        notes.append(f"{s['excluded']:,} value(s) with a zero or negative total are left out.")
    if s["unnamed"]:
        notes.append(f"{s['unnamed']:,} row(s) with no {item} are left out.")
    st.caption(" ".join(["A = first 80% of the total, B = next 15%, C = the last 5%.", *notes]))
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("⬇ Download ranking CSV", table.to_csv(index=False), "ranking_80_20.csv", "text/csv",
                       key="par_csv")


def _render_segments(ctx, roles):
    name, cols = ctx.name, list(ctx.df.columns)
    dates = [c for c, r in roles.items() if r == "datetime"]
    values = sorted((c for c, r in roles.items() if r == "numeric" and A.is_additive(c)),
                    key=lambda c: 0 if re.search(r"revenue|sales|amount|spend", c, re.I) else 1)
    people = [c for c, r in roles.items() if r not in ("datetime", "numeric") and ctx.df[c].nunique() >= 2]
    people += [c for c in cols if c not in people and re.search(r"customer|client|buyer|member", c, re.I)]
    if not (dates and values and people):
        st.info("Customer segments need sales-style data: a customer column, a purchase date and an amount, "
                "with one row per purchase.")
        return
    a, b, c, d = st.columns(4)
    customer = a.selectbox("Customer column", people, index=_guess(people, r"customer|client|buyer|member"),
                           key=f"seg_cust_{name}")
    date_col = b.selectbox("Purchase date", dates, key=f"seg_date_{name}")
    value = c.selectbox("Amount", values, key=f"seg_value_{name}")
    orders = ["(one per day)", *[x for x in cols if x not in (customer, date_col, value)]]
    found = next((i for i, x in enumerate(orders) if re.search(r"(order|invoice|bill|transaction|receipt).*(id|no|num)", x, re.I)), 0)
    order = d.selectbox("Order number", orders, index=found, key=f"seg_order_{name}")
    table, summary, as_of = A.customer_segments(ctx.df, customer, date_col, value,
                                                None if order == "(one per day)" else order)
    if table is None or len(table) < 10:
        st.info("At least 10 customers with dates and amounts are needed to compare them.")
        return
    if table["Orders"].max() <= 1:
        st.warning(f"No value of `{customer}` appears in more than one order, so loyalty cannot be judged. "
                   "Check that the right columns are selected.")
    st.plotly_chart(px.bar(summary, x="Segment", y="Customers", template=T, title="Customers in each segment"),
                    width="stretch", key="seg_chart")
    st.dataframe(summary, width="stretch", hide_index=True)
    st.caption(f"Each customer is scored 1 to 3 against the others on recency (R), orders (F) and money (M). "
               f"'Days since' counts back from the latest date in the data, {as_of:%d %b %Y}. "
               "Segments and actions are rules of thumb, not predictions.")
    pick = st.selectbox("List customers in", ["All segments", *summary["Segment"]], key=f"seg_pick_{name}")
    shown = table if pick == "All segments" else table[table["Segment"] == pick]
    st.dataframe(shown, width="stretch", hide_index=True)
    st.download_button("⬇ Download customer list CSV", shown.to_csv(index=False), "customer_segments.csv",
                       "text/csv", key="seg_csv")


def _new_widgets(counter: str):
    """Widgets keyed with this counter are recreated at their defaults. Clearing a stored value
    alone leaves sliders and pickers showing the old position in the browser."""
    st.session_state[counter] = st.session_state.get(counter, 0) + 1


def _render_what_if(ctx, roles):
    name, df = ctx.name, ctx.df
    nums = [c for c, r in roles.items() if r == "numeric" and A.is_additive(c)]
    money = sorted((c for c in nums if not A.is_quantity(c)),
                   key=lambda c: 0 if re.search(r"revenue|sales|amount", c, re.I) else 1)
    qtys = sorted((c for c, r in roles.items() if r == "numeric" and A.is_additive(c)),
                  key=lambda c: 0 if A.is_quantity(c) else 1)
    if not money or len(qtys) < 2:
        st.info("A what-if needs a revenue column and a quantity column.")
        return
    a, b, c = st.columns(3)
    rev = a.selectbox("Revenue column", money, key=f"wi_rev_{name}")
    options = [q for q in qtys if q != rev]
    qty = b.selectbox("Quantity column", options, key=f"wi_units_{name}")
    if not A.is_quantity(qty):
        st.caption(f"Check that `{qty}` really is the number of units sold.")

    rows = pd.Series(True, index=df.index)
    dates = [x for x, r in roles.items() if r == "datetime"]
    basis = {"All data": None}
    if dates:
        dcol = dates[0] if len(dates) == 1 else st.selectbox("Date column", dates, key=f"wi_date_{name}")
        for label, code in (("month", "M"), ("quarter", "Q"), ("year", "Y")):
            periods, partial = A.list_periods(df, dcol, code)
            full = [p for p in periods if p not in partial]
            if full:
                basis[f"Latest complete {label} ({A.period_label(full[-1], code)})"] = (full[-1], code)
    picked = c.selectbox("Starting point", list(basis), key=f"wi_basis_{name}")
    if basis[picked]:
        period, code = basis[picked]
        rows &= A.naive_dates(df, dcol).dt.to_period(code) == period

    d = pd.DataFrame({"rev": pd.to_numeric(df[rev], errors="coerce"), "qty": pd.to_numeric(df[qty], errors="coerce")})
    ok = rows & d["rev"].notna() & d["qty"].notna()
    target = ok
    items = A.item_columns(df, max_items=200)
    if items:
        x, y = st.columns(2)
        item = x.selectbox("Change only one (optional)", ["Everything", *items], key=f"wi_item_{name}")
        if item != "Everything":
            labels = A.clean_labels(df[item])
            one = y.selectbox(f"Which {item}?", sorted(labels[ok].unique()), key=f"wi_one_{name}_{item}")
            target = ok & (labels == one)
    revenue, units = float(d.loc[target, "rev"].sum()), float(d.loc[target, "qty"].sum())
    if revenue <= 0 or units <= 0:
        st.info("This selection has no positive revenue and units to change.")
        return

    s1, s2, s3 = st.columns(3)
    price_pct = s1.slider("Price change %", -50, 50, 0, key=f"wi_price_{name}_{st.session_state.get('wi_run', 0)}")
    qty_pct = s2.slider("Quantity change %", -50, 100, 0, key=f"wi_qty_{name}_{st.session_state.get('wi_run', 0)}")
    elasticity = s3.slider("Customer price sensitivity", -3.0, 0.0, 0.0, 0.1, key=f"wi_elast_{name}_{st.session_state.get('wi_run', 0)}",
                           help="Your assumption. -1.5 means a 10% price rise loses 15% of units. 0 means no reaction.")
    st.button("Reset", key="wi_reset", on_click=_new_widgets, args=("wi_run",))
    other = float(d.loc[ok & ~target, "rev"].sum())
    w = A.what_if(revenue, units, price_pct, qty_pct, elasticity, other)

    m = st.columns(3)
    m[0].metric("Revenue now", f"{w['before']:,.0f}")
    m[1].metric("Revenue after", f"{w['after']:,.0f}",
                f"{w['change']:+,.0f} ({w['change'] / w['before']:+.1%})" if w["before"] and w["change"] else None)
    m[2].metric("Units changed", f"{w['units_after']:,.0f}", f"{w['qty_pct']:+.1f}%" if w["qty_pct"] else None)
    st.markdown(f"Price effect **{w['price_effect']:+,.0f}**, quantity effect **{w['qty_effect']:+,.0f}**, "
                f"both together **{w['combined_effect']:+,.0f}**.")
    if price_pct and w["breakeven_qty_pct"] is not None:
        st.info(f"Break-even: at a {price_pct:+d}% price, revenue stays the same if units change by "
                f"{w['breakeven_qty_pct']:+.1f}%.")

    steps = [-10, -5, 0, 5, 10]
    grid = pd.DataFrame([[A.what_if(revenue, units, p, q, 0.0, other)["after"] for q in steps] for p in steps],
                        index=[f"Price {p:+d}%" for p in steps], columns=[f"Units {q:+d}%" for q in steps])
    st.markdown("**Revenue for common combinations** (price sensitivity not applied)")
    st.dataframe(grid.style.format("{:,.0f}"), width="stretch")
    skipped = int((rows & ~ok).sum())
    st.caption("This is arithmetic on your past sales, not a prediction. Every unit's price changes by the same "
               "percentage, existing discounts are kept, and costs and profit are not included."
               + (f" {skipped:,} row(s) with missing values are left out." if skipped else ""))


def render_templates(ctx):
    st.caption("Ready-made business analyses. They are calculated from your data, without AI.")
    roles = A.infer_roles(ctx.df)
    t1, t2, t3 = st.tabs(["80/20 contributors", "Customer segments", "What-if"])
    with t1:
        _render_pareto(ctx, roles)
    with t2:
        _render_segments(ctx, roles)
    with t3:
        _render_what_if(ctx, roles)


# ----------------------------------------------------------------------------- statistics
def render_statistics(ctx):
    df = ctx.df
    t1, t2, t3 = st.tabs(["Correlation", "Outliers", "Summary"])
    nums = [c for c, r in A.infer_roles(df).items() if r == "numeric"]
    with t1:
        if len(nums) < 2:
            st.info("At least two numeric columns are needed.")
        else:
            if st.session_state.get("explain_mode"):
                st.info(A.explain_correlation(df[nums].corr()))
            st.plotly_chart(px.imshow(df[nums].corr(), text_auto=".2f", aspect="auto", template=T,
                                      color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation matrix"),
                            width="stretch")
    with t2:
        if not nums:
            st.info("No numeric columns.")
        else:
            c1, c2 = st.columns([3, 1])
            col = c1.selectbox("Column", nums, key=f"out_col_{ctx.name}")
            k = c2.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.5, key="out_k")
            q1, q3, lo, hi, mask = A.outliers_iqr(df[col], k)
            m = st.columns(4)
            m[0].metric("Q1", f"{q1:,.2f}")
            m[1].metric("Q3", f"{q3:,.2f}")
            m[2].metric("Bounds", f"{lo:,.1f} – {hi:,.1f}")
            m[3].metric("Outliers", int(mask.sum()))
            if st.session_state.get("explain_mode"):
                filled = int(pd.to_numeric(df[col], errors="coerce").notna().sum())
                st.info(A.explain_outliers(col, q1, q3, lo, hi, int(mask.sum()), filled, k))
            vals = pd.to_numeric(df[col], errors="coerce")
            fig = px.histogram(pd.DataFrame({col: vals, "Type": mask.map({True: "Outlier", False: "Normal"})}),
                               x=col, color="Type", nbins=60, template=T,
                               color_discrete_map={"Normal": "#78866B", "Outlier": "#A6533C"})
            for bound in (lo, hi):
                fig.add_vline(x=bound, line_dash="dash", line_color="#382E2A")
            fig.update_layout(title=f"{col}: values outside the dashed bounds are outliers", barmode="stack")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(df[mask].head(100), width="stretch")
    with t3:
        if st.session_state.get("explain_mode"):
            st.info(A.SUMMARY_GUIDE)
        st.dataframe(df.describe(include="all").transpose().astype(str), width="stretch")


# ----------------------------------------------------------------------------- reports
def _report_items(ctx) -> dict:
    ss, name, items = st.session_state, ctx.name, {}
    an = [o for o in ss.history if o.ok and o.dataset == name]
    if an:
        items["analyses"] = an
    fc = ss.get("forecast")
    if fc and fc.get("dataset") == name:
        items["forecast"] = fc
    if ss.cleaning.get(name):
        items["cleaning"] = ss.cleaning[name]["log"]
    if ss.get("sql_result") is not None and ss.get("sql_ds") == name:
        items["sql"] = (ss.get("sql_text", ""), ss.sql_result)
    rc = ss.get("root_cause")
    if rc and rc.get("dataset") == name:
        items["root_cause"] = rc
    if ss.rag_history:
        items["rag"] = [{"q": x["q"], "a": x["a"]} for x in ss.rag_history]
    return items


def _executive_summary(ctx, items) -> dict:
    """Computed summary; optionally reworded by AI, which is kept only while the facts stay the same."""
    data = summary.build_summary(ctx.df, items)
    facts = (ctx.name, tuple(data["findings"]), tuple(data["actions"]))
    saved = st.session_state.ai_summary
    if ctx.router.configured:
        label = "✍ Rewrite summary with AI" if not (saved and saved["facts"] == facts) else "↩ Use the computed summary"
        if st.button(label, key="ai_summary_btn"):
            if saved and saved["facts"] == facts:
                st.session_state.ai_summary = None
                st.rerun()
            rc = items.get("root_cause")
            try:
                with st.spinner("Writing the summary…"):
                    text = agent.executive_summary(ctx.router, data["findings"], data["actions"],
                                                   _split_views(rc["answer"])[0] if rc else "")
            except LLMUnavailable as exc:
                st.error(str(exc))
            else:
                st.session_state.ai_summary = {"facts": facts, "text": text}
                st.rerun()
    if saved and saved["facts"] == facts:
        data["ai"] = saved["text"]
    return data


def render_reports(ctx):
    avail = {"summary": None, **_report_items(ctx)}  # the summary is filled in from the chosen sections
    ran = len(avail) > 1
    st.caption("The report includes everything you have run on this dataset in this session. "
               "Run more tabs (AI Analyst, Forecast, Cleaning, SQL, Root Cause, Documents) to make it richer.")
    chosen = st.multiselect("Sections to include", list(avail), default=list(avail),
                            format_func=lambda k: reports.LABELS[k],
                            key=f"rep_sections_{ctx.name}_{'-'.join(avail)}")  # new sections => fresh default (all ticked)
    items = {k: v for k, v in avail.items() if k in chosen}
    if "summary" in items:
        items["summary"] = _executive_summary(ctx, items)
    text = reports.build_text_report(ctx.name, ctx.df, items)
    with st.expander("Preview", expanded=not ran):
        st.text(text)
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download text report", text, "executive_report.txt", "text/plain")
    content = text.split("\n", 2)[2] + repr(ctx.df.attrs.get("role_overrides"))  # minus title and time
    if c2.button("📄 Build PDF report", key="pdf_build"):
        st.session_state.pdf = {"content": content, "bytes": reports.build_pdf_report(ctx.name, ctx.df, items)}
    pdf = st.session_state.get("pdf")
    if pdf and pdf["content"] == content:
        c2.download_button("⬇ Download PDF", pdf["bytes"], "AI_Data_Analyst_Report.pdf", "application/pdf")
    if not ran:
        st.info("Nothing from the AI features has been run yet, so the report only has the summary and dataset overview.")
