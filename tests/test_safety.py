"""The two places where generated code and SQL run must stay restricted."""
import pandas as pd
import pytest

from sandbox import run_code
from sql_engine import run_select

DF = pd.DataFrame({"product": ["Update Kit", "Desk"], "units": [1, 2]})


def test_sandbox_runs_ordinary_analysis_code():
    assert run_code("result = sorted(df['units'].tolist(), key=lambda x: -x)", DF).ok


@pytest.mark.parametrize("code", [
    "import os",
    "result = pd.read_csv('/etc/passwd')",
    "df.to_csv('out.csv')",
    "result = ().__class__.__bases__",
])
def test_sandbox_blocks_dangerous_code(code):
    assert not run_code(code, DF).ok


def test_sql_reads_data_without_false_positives():
    assert len(run_select(DF, "SELECT * FROM data WHERE product = 'Update Kit'")) == 1


@pytest.mark.parametrize("sql", ["DELETE FROM data", "DROP TABLE data", "WITH x AS (SELECT 1) DELETE FROM data"])
def test_sql_cannot_change_data(sql):
    with pytest.raises(ValueError, match="Only SELECT|not authorized|prohibited"):  # refused, not merely crashed
        run_select(DF, sql)
