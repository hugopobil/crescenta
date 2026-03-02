from pathlib import Path
import pandas as pd
import streamlit as st

from .validators import validate_schema, sanitize_dates, sanitize_types
from .config import CONFIG


@st.cache_data(show_spinner=False)
def list_excel_sheets(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")
    xls = pd.ExcelFile(path)  # uses openpyxl under the hood
    return xls.sheet_names


@st.cache_data(show_spinner=False)
def load_data(path: str | Path, sheet_name: str | None = None) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        df = pd.read_parquet(path)

    elif suffix == ".csv":
        df = pd.read_csv(path)

    elif suffix in [".xlsx", ".xls"]:
        # If no sheet provided, default to first sheet
        if sheet_name is None:
            xls = pd.ExcelFile(path)
            sheet_name = xls.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet_name)

    else:
        raise ValueError("Unsupported file type. Use .xlsx/.xls, .parquet, or .csv")

    validate_schema(df)
    df = sanitize_types(df)
    df = sanitize_dates(df, CONFIG.min_date, CONFIG.max_date)

    df = df.sort_values("fecha").reset_index(drop=True)
    return df

