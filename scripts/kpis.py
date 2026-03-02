import numpy as np
import pandas as pd

def add_time_bucket(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """
    freq:
      - "D" daily
      - "W" weekly
      - "M" monthly (default, best for exec)
    """
    out = df.copy()

    # Ensure 'fecha' is datetime and strip time component (keep only day/month/year)
    out["fecha"] = pd.to_datetime(out["fecha"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["fecha"])

    if freq.upper().startswith("M"):
        # period at month granularity (normalized to midnight)
        out["period"] = out["fecha"].dt.to_period("M").dt.to_timestamp().dt.normalize()
        out["period_label"] = "Month"
    elif freq.upper().startswith("W"):
        # use period-week start and normalize (no hours/minutes)
        out["period"] = out["fecha"].dt.to_period("W").dt.start_time.dt.normalize()
        out["period_label"] = "Week"
    else:
        # daily (already normalized)
        out["period"] = out["fecha"].dt.floor("D").dt.normalize()
        out["period_label"] = "Day"
    return out

def executive_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    ts = (
        df.groupby("period", as_index=False)["comprometido"]
          .sum()
          .sort_values("period")
    )
    ts["growth_rate"] = ts["comprometido"].pct_change()
    return ts

def active_investors_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("period", as_index=False)["cuenta"]
          .nunique()
          .rename(columns={"cuenta": "active_investors"})
          .sort_values("period")
    )

def avg_ticket_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    inv_period = (
        df.groupby(["period", "cuenta"], as_index=False)["comprometido"]
          .sum()
          .rename(columns={"comprometido": "investor_period_committed"})
    )
    return (
        inv_period.groupby("period", as_index=False)["investor_period_committed"]
                  .mean()
                  .rename(columns={"investor_period_committed": "avg_ticket"})
                  .sort_values("period")
    )

def fund_totals(df: pd.DataFrame) -> pd.Series:
    return (
        df.groupby("fondo")["comprometido"]
          .sum()
          .sort_values(ascending=False)
    )

def fund_mix_pivot(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    totals = fund_totals(df)
    top_funds = totals.head(top_n).index
    pv = (
        df[df["fondo"].isin(top_funds)]
        .pivot_table(index="period", columns="fondo", values="comprometido", aggfunc="sum")
        .fillna(0)
        .sort_index()
    )
    return pv

def investor_totals(df: pd.DataFrame) -> pd.Series:
    return (
        df.groupby("cuenta")["comprometido"]
          .sum()
          .sort_values(ascending=False)
    )

def new_vs_returning(df: pd.DataFrame) -> pd.DataFrame:
    first_period = df.groupby("cuenta")["period"].min().rename("first_period")
    tmp = df.join(first_period, on="cuenta")
    tmp["is_new"] = tmp["period"] == tmp["first_period"]

    lc = (
        tmp.groupby("period")
           .agg(new_investors=("is_new", "sum"),
                active_investors=("cuenta", "nunique"))
           .reset_index()
           .sort_values("period")
    )
    lc["returning_investors"] = lc["active_investors"] - lc["new_investors"]
    return lc

def cohort_retention_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Activity-based retention proxy: % of cohort investors active in each period.
    """
    tmp = df.copy()
    tmp["cohort"] = tmp.groupby("cuenta")["period"].transform("min")

    cohort_size = tmp.groupby("cohort")["cuenta"].nunique().rename("cohort_size")
    activity = tmp.groupby(["cohort", "period"])["cuenta"].nunique().rename("active").reset_index()
    activity = activity.join(cohort_size, on="cohort")
    activity["retention"] = activity["active"] / activity["cohort_size"]

    matrix = activity.pivot_table(index="cohort", columns="period", values="retention", aggfunc="mean").fillna(0)
    matrix = matrix.sort_index()
    return matrix

def funds_per_investor(df: pd.DataFrame) -> pd.Series:
    return df.groupby("cuenta")["fondo"].nunique().sort_values(ascending=False)