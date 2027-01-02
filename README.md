# 📊 InsightForge - AI Data Analyst

Upload a dataset, ask questions in plain English and get calculated answers, charts, explanations, forecasts and
reports, without writing code. InsightForge is built with **Python and Streamlit** for small businesses, analysts
and students who are learning data analysis.

**Documents:** [SETUP.md](SETUP.md) (install and run) · [ARCHITECTURE.md](ARCHITECTURE.md) (how it works)

---

## The core idea: compute first, explain second

A language model is good at understanding a question and poor at arithmetic. So the AI writes pandas or SQL, the
code runs against your data in a restricted environment, and the AI then explains the computed result. The code is
always shown so you can check it.

Most of the app needs **no AI key at all**. AI explanations can still be wrong, so check important figures against
the computed tables.

## Who it is for

| User | Typical use |
|---|---|
| Small business owner or manager | See key figures, find out what changed, get suggested actions and a PDF report |
| Data or business analyst | Clean data, query it, forecast, compare periods, test what-if scenarios |
| Student | Turn on Explain mode to understand the code, SQL and statistics behind each answer |

---

## Features

### Data
- Upload CSV, Excel (.xlsx, .xls), JSON, and PDF or TXT documents, several at a time.
- Choose which sheets to load from a multi-sheet Excel file.
- Correct a wrongly detected column type (ID, Number, Date, Category).
- Built-in sample data: sales, retail orders, customers and a company report.

### Dashboard
- Counts, key metrics, distributions, top categories, data preview and column profile.
- Filters by date range and category.
- Month-on-month and year-on-year growth, with partly covered months marked.
- Chart builder: bar, line, pie, box, scatter and histogram.

### AI Analyst
- A multi-turn chat. Every question runs code, then the result is explained with suggested actions.
- Suggested questions, follow-ups, and automatic repair when generated code fails.

### SQL
- Ask in English or write SQLite yourself. Only read queries are allowed.

### Cleaning and data quality
- A quality score out of 100 for completeness, consistency, validity, duplicates and outliers.
- Column-level type, spelling and outlier findings.
- You choose the steps. Filling missing values, unifying spellings and capping outliers are opt-in.
- Audit log, before and after figures, and CSV download. The uploaded file is never changed.

### Forecasting
- Compares repeat-last-value, repeat-last-season, recent average, trend and seasonality, exponential smoothing and
  (if installed) Prophet.
- Picks the most accurate one by testing on up to five past periods.
- Reliability rating (High, Medium, Low), data warnings, and forecasts per region or product.

### Root cause analysis
- Compares two weeks, months, quarters or years and shows which groups caused the change.
- Splits a revenue change into price, volume and product mix, with waterfall charts.
- The AI gives a business view (impact and actions) and a technical view (evidence and method).

### Business templates
- **80/20 contributors:** which products or customers make up most of the total.
- **Customer segments:** grouped by how recently, how often and how much they buy.
- **What-if:** change price or quantity and see the effect on revenue.

### Other tabs
- **Documents:** questions about PDF or TXT files, answered with source citations.
- **Statistics:** correlation, outliers and summary statistics.
- **Relationships:** find shared keys between datasets and preview a join.
- **Evaluation:** success rates and an accuracy benchmark against answers computed with pandas.
- **Reports:** text and PDF reports with an executive summary, recommendations and charts.

### Access and AI providers
- Supabase email login, or a demo mode with a role switcher.
- Groq, Google Gemini, OpenRouter, OpenAI and xAI, with automatic failover.

## Roles

| Role | Tabs |
|---|---|
| Viewer | Dashboard, Statistics |
| Manager | Viewer tabs, AI Analyst, Documents, Business templates, Reports |
| Analyst | Manager tabs, Evaluation, SQL, Cleaning, Forecast, Root Cause |
| Admin | Everything, including Relationships |

## Quick start

```bash
python -m venv venv
venv\Scripts\Activate.ps1        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.12 or newer. [SETUP.md](SETUP.md) has the full steps, including cloning and API keys.

## Technology

Streamlit, pandas, NumPy, Plotly, LangGraph and LangChain, SQLite, statsmodels, scikit-learn, pypdf, ReportLab,
Supabase, pytest.

## Your data and privacy

Calculations run on the machine hosting the app. When AI features are used, the chosen provider receives your
question, column names and types, some example values, computed results and, for Documents, the relevant passages.
With a Google key, document text is also sent to Google to build the search index. Do not upload confidential data
to a provider you do not trust.

## Limitations

- The code sandbox reduces risk but is **not a full security boundary**. For untrusted public users, run the app in
  an isolated container without network access.
- Sessions are kept in memory. Refreshing the page logs you out and clears history.
- Forecasts, segments and what-if results are estimates or rules of thumb, not guarantees.
- The automated tests cover calculations and safety rules, not the screens or the quality of AI answers.
- The default role for a new sign-up is `analyst`. Set `DEFAULT_ROLE=viewer` for anything beyond a demo.
