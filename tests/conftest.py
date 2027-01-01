import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the app's modules live in the project root


@pytest.fixture
def sales() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "sample_sales.csv")
