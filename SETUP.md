# InsightForge - Setup and Run Guide

## 1. What you need

- **Python 3.12 or 3.13.** Version 3.11 and older will not run this code. Check with `python --version`.
- **Git**, to clone the project.
- An internet connection.
- Optional: a free AI key (Groq or Google Gemini).

## 2. Clone the project

Replace the address with your repository's URL (the green **Code** button on GitHub).

```bash
git clone https://github.com/omhujband/InsightForge.git ai-data-analyst
cd ai-data-analyst
```

Run every later command from this folder.

## 3. Create the virtual environment (first time only)

```bash
python -m venv venv
```

## 4. Activate it (every new terminal)

| Terminal | Command |
|---|---|
| Windows PowerShell | `venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `venv\Scripts\activate.bat` |
| macOS or Linux | `source venv/bin/activate` |

You should see `(venv)` at the start of the line. If PowerShell blocks the script, run this first, then activate:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## 5. Install the packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional Prophet forecasting model (a large install): `pip install prophet`

## 6. Add your settings (optional)

| Terminal | Command |
|---|---|
| Windows | `copy .env.example .env` |
| macOS or Linux | `cp .env.example .env` |

Open `.env` and add at least one key to use the AI features:

```
GROQ_API_KEY=your_key_here
GOOGLE_API_KEY=your_other_key_here
```

Get keys at <https://console.groq.com> and <https://aistudio.google.com>. Separate several keys with commas.
**Never commit `.env`**; it is listed in `.gitignore`.

## 7. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501>. Switch on **Use sample data** in the sidebar to try it.

- **Stop:** press `Ctrl+C` in the terminal.
- **Leave the virtual environment:** `deactivate`
- **Restart** after editing `.env` or any `.py` file. Refreshing the browser is not enough.

## 8. Next time

```powershell
cd ai-data-analyst
venv\Scripts\Activate      # macOS/Linux: source venv/bin/activate
streamlit run app.py
```

After `git pull`, run `pip install -r requirements.txt` again in case packages changed.

## 9. Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

Expected result: `29 passed`. The tests need no API key.

## 10. Real login with Supabase (optional)

Without these settings the app runs in **demo mode**: no login, and a role dropdown in the sidebar.

1. Create a project at <https://supabase.com>.
2. Put the **Project URL** and the **anon public** key in `.env` as `SUPABASE_URL` and `SUPABASE_KEY`. Never use the
   `service_role` key.
3. For a quick demo, turn off **Confirm email** in the Email provider settings.
4. Restart the app and sign up.
5. To change a user's role, run this in the Supabase SQL Editor, then log out and in:

```sql
update auth.users
set raw_app_meta_data = coalesce(raw_app_meta_data, '{}'::jsonb) || '{"role":"admin"}'::jsonb
where email = 'you@example.com';
```

Valid roles: `admin`, `manager`, `analyst`, `viewer`.

## 11. Settings reference

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `XAI_API_KEY` | empty | AI keys |
| `GROQ_MODEL`, `GEMINI_MODEL`, `OPENROUTER_MODEL`, `OPENAI_MODEL`, `XAI_MODEL` | see `config.py` | Model names |
| `LLM_PROVIDER_ORDER` | `groq,gemini,openrouter,openai,xai` | Which provider is tried first |
| `SUPABASE_URL`, `SUPABASE_KEY` | empty | Turn on real login |
| `DEFAULT_ROLE` | `analyst` | Role for users with none set |
| `MAX_UPLOAD_MB` | 50 | Per-file upload limit (also set `maxUploadSize` in `.streamlit/config.toml`) |
| `SANDBOX_TIMEOUT_S` | 20 | Time limit for generated code |
| `SANDBOX_MAX_MEMORY_MB` | 2048 | Memory limit (ignored on Windows) |
| `MAX_REPAIR_ATTEMPTS` | 2 | Retries when generated code fails |

To see which models your keys can use: `python list_models.py --probe`

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `SyntaxError: f-string expression part cannot include a backslash` | Your Python is older than 3.12. Install 3.12 and recreate `venv`. |
| `streamlit` is not recognised | Activate the virtual environment, or run `python -m streamlit run app.py`. |
| `ModuleNotFoundError` | Activate the environment, then `pip install -r requirements.txt`. |
| `AttributeError` after updating files | Stop the app with `Ctrl+C` and start it again. |
| No LLM key configured | Check that `.env` is in the project folder, then restart. |
| All AI models failed (429) | Free-tier rate limit. Wait a minute or add a second key. |
| Model not found | Set `GROQ_MODEL` or `GEMINI_MODEL` in `.env`. |
| Port already in use | `streamlit run app.py --server.port 8502` |
