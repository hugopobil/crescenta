import pandas as pd

REQUIRED_COLS = ["fondo", "cuenta", "comprometido", "fecha"]

def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def sanitize_dates(df: pd.DataFrame, min_date: str, max_date: str) -> pd.DataFrame:
    """
    Prevent Matplotlib/Streamlit crashes due to insane dates.
    Even if your dtype is already datetime64, keep this guard.
    """
    out = df.copy()
    out["fecha"] = pd.to_datetime(out["fecha"], errors="coerce")
    out = out.dropna(subset=["fecha"])
    out = out[(out["fecha"] >= min_date) & (out["fecha"] <= max_date)]
    return out

def sanitize_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["fondo"] = out["fondo"].astype(str).str.strip()
    out["cuenta"] = out["cuenta"].astype(str).str.strip()
    out["comprometido"] = pd.to_numeric(out["comprometido"], errors="coerce")
    out = out.dropna(subset=["comprometido"])
    out["comprometido"] = out["comprometido"].astype("int64")
    return out