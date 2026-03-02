import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

# ----------------------------
# Helpers
# ----------------------------
def find_date_column(df, candidates=None):
    if candidates is None:
        candidates = ["fecha", "date", "timestamp", "created_at", "datetime", "date_time"]

    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def add_time_bucket(df, freq="M", date_col_candidates=None):
    df = df.copy()
    date_col = find_date_column(df, date_col_candidates)
    if not date_col:
        raise ValueError("No date column found (e.g., 'fecha').")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df["period"] = df[date_col].dt.to_period(freq).dt.to_timestamp()
    return df


def make_account_series(df, acct_col, amount_col):
    return df.groupby(["period", acct_col])[amount_col].sum().sort_index()


def get_one_account_ts(s_by_acct, acct_id):
    return s_by_acct.xs(acct_id, level=1, drop_level=True).sort_index()


# ----------------------------
# Models
# ----------------------------
def model_naive_last(y_train):
    return float(y_train[-1]) if len(y_train) else 0.0


def model_moving_avg(y_train, window):
    return float(np.mean(y_train[-max(1, window):])) if len(y_train) else 0.0


def model_linear_trend(y_train):
    n = len(y_train)
    if n == 0:
        return 0.0
    if n == 1:
        return float(y_train[-1])
    x = np.arange(n, dtype=float)
    a, b = np.polyfit(x, y_train.astype(float), 1)
    return float(a * n + b)


def predict_next(y_train, model_name, ma_window):
    models = {
        "Naive (último valor)": model_naive_last,
        "Media móvil": lambda y: model_moving_avg(y, ma_window),
        "Tendencia lineal": model_linear_trend,
    }
    if model_name == "ARIMA (simple)":
        # ARIMA_ORDER set from sidebar sliders (globals)
        try:
            order = ARIMA_ORDER
            # fit ARIMA on the history and forecast 1 step
            m = ARIMA(y_train.astype(float), order=order)
            f = m.fit()
            return float(f.forecast(steps=1)[0])
        except Exception:
            return 0.0
    return models.get(model_name, lambda _: 0.0)(y_train)


def rolling_backtest(ts, model_name, ma_window, min_train):
    y = ts.values.astype(float)
    preds = np.full_like(y, fill_value=np.nan, dtype=float)

    for i in range(max(2, min_train), len(y)):
        preds[i] = predict_next(y[:i], model_name, ma_window)

    return pd.Series(preds, index=ts.index, name="pred_backtest")


def forecast_from_last(ts, model_name, ma_window, horizon, freq):
    y_hist = ts.values.astype(float).tolist()
    last_dt = ts.index.max()

    freq_map = {"M": "MS", "W": "W-MON", "D": "D"}
    future_idx = pd.date_range(last_dt, periods=horizon + 1, freq=freq_map.get(freq, "D"))[1:]

    out = [predict_next(np.array(y_hist, dtype=float), model_name, ma_window) for _ in range(horizon)]
    return pd.Series(out, index=future_idx, name="forecast")


def plot_real_vs_pred(ts, pred_bt, fc, title):
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.plot(ts.index, ts.values, label="Real", linewidth=2.0)
    ax.plot(pred_bt.index, pred_bt.values, label="Pred (backtest)", linewidth=2.0)
    ax.plot(fc.index, fc.values, label="Pred (futuro)", linewidth=2.0)
    ax.axvline(ts.index.max(), linestyle="--", alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Periodo")
    ax.set_ylabel("Comprometido")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    st.pyplot(fig, use_container_width=True)


# ----------------------------
# Streamlit Page
# ----------------------------
st.title("4) Predicción simple de comprometido por cuenta")
st.caption("3 modelos básicos · backtest paralelo · forecast desde el último periodo")

# Load data
df = st.session_state.get("df")
freq_default = st.session_state.get("freq", "M")

if df is None:
    st.warning("No hay datos cargados. Ve a la página principal y carga el Excel primero.")
    st.stop()

# st.markdown("### Qué responde esta página")
# st.markdown("""
# - **¿Cómo evoluciona el comprometido de una cuenta en el tiempo?**
# - **¿Qué predicción básica darían modelos simples (naive, media móvil, tendencia)?**
# - **¿Qué tan bien habría predicho el modelo el pasado (backtest rolling)?**
# """)
st.divider()

# Sidebar
with st.sidebar:
    st.header("Configuración")

    # temporal bucket
    freq = st.selectbox("Bucket temporal", ["M", "W", "D"], index=["M", "W", "D"].index(freq_default),
                        help="Nivel de agregación para las series (M = mensual, W = semanal, D = diario).")

    # check expected columns
    acct_col = "cuenta" if "cuenta" in df.columns else None
    fund_col = "fondo" if "fondo" in df.columns else None
    if not acct_col:
        st.error("Falta columna 'cuenta'.")
    if not fund_col:
        st.error("Falta columna 'fondo'.")
    if not acct_col or not fund_col:
        st.stop()

    # create perioded dataframe early
    dfb = add_time_bucket(df, freq=freq)

    # amount/target column selection
    numeric_cols = dfb.select_dtypes(include=[np.number]).columns.tolist()
    preferred = [c for c in ["comprometido"] if c in numeric_cols]
    amount_col = st.selectbox("Columna objetivo (importe)", options=preferred, index=0,
                              help="Columna numérica que representa importe/comprometido. Se usará para agregar y predecir.")

    # Target selection: importe absoluto (no normalizar) OR número de inversores (count por periodo)
    target = st.selectbox(
        "Target a predecir",
        options=["Comprometido (importe, sin normalizar)", "Número de inversores (count por periodo)"],
        help="Elige si quieres predecir la suma de importes por periodo (manteniendo la escala original) o el número de registros/inversores por periodo (conteo)."
    )

    st.markdown(
        "**Nota**: si eliges 'Número de inversores' el análisis se hace siempre a nivel agregado por periodo (no por cuenta individual)."
    )

    # choose which funds to run (defaults to top by historical total)
    totals_by_fund = dfb.groupby("fondo")[amount_col].sum().sort_values(ascending=False)
    fund_choices = totals_by_fund.index.tolist()
    default_funds = fund_choices[:min(3, len(fund_choices))]
    fund_sel = st.multiselect("Fondos a predecir (selección)", options=fund_choices, default=default_funds,
                              help="Elige uno o varios fondos. Se producirán series y previsiones por cada fondo seleccionado.")

    # option: predict aggregated fund series or each account individually
    # If target is counts, per_account prediction is not applicable (we'll force aggregated behavior)
    per_account = st.checkbox("Predecir por cuenta (cada registro) dentro de cada fondo", value=False,
                              help="Si está activado, ejecuta los modelos para cada cuenta dentro de los fondos seleccionados. "
                                   "Puede aumentar mucho el tiempo de ejecución. Si está desactivado, se predice la serie agregada del fondo.")
    if target == "Número de inversores (count por periodo)":
        if per_account:
            st.info("Desactivando 'Predecir por cuenta' porque el target son conteos agregados por periodo.")
        per_account = False

    # models & simple params kept as before
    st.header("Modelos (3 + ARIMA)")
    run_naive = st.checkbox("1) Naive (último valor)", value=True, help="Predice el siguiente valor igual al último observado.")
    run_ma = st.checkbox("2) Media móvil", value=False, help="Predice usando la media de los últimos N periodos.")
    run_lin = st.checkbox("3) Tendencia lineal", value=False, help="Ajusta una recta a la serie histórica y extrapola.")
    run_arima = st.checkbox("ARIMA (simple)", value=False, help="Modelo ARIMA simple — captura autocorrelación / estacionalidad con configuración mínima.")

    ma_window = st.slider("Ventana media móvil", 1, 24, 3, help="Número de periodos para la media móvil.")
    min_train = st.slider("Mínimo historial para backtest", 2, 24, 6, help="Mínimo de puntos históricos requeridos para backtest.")
    horizon = st.slider("Forecast: nº periodos futuros", 1, 24, 6, help="Cuántos periodos en el futuro pronosticaremos.")

    # Minimal ARIMA config (keeps UI simple)
    if run_arima:
        st.markdown("ARIMA — configuración mínima")
        p_ar = st.slider("p (AR)", 0, 3, 1, help="Orden autoregresivo (pequeño por defecto).")
        d_ar = st.slider("d (dif)", 0, 1, 0, help="Diferenciación (0 o 1).")
        q_ar = st.slider("q (MA)", 0, 2, 0, help="Orden MA (pequeño).")
        # export to global used by predict_next
        ARIMA_ORDER = (p_ar, d_ar, q_ar)

    run = st.button("Ejecutar", help="Ejecuta los modelos para las series seleccionadas (por fondo / por cuenta).")

if not run:
    st.info("Selecciona opciones en la barra lateral y pulsa **Ejecutar**.")
    st.stop()

selected_models = [name for name, selected in {
    "Naive (último valor)": run_naive,
    "Media móvil": run_ma,
    "Tendencia lineal": run_lin,
    "ARIMA (simple)": run_arima,
}.items() if selected]

if not selected_models:
    st.warning("No has seleccionado ningún modelo.")
    st.stop()

# Prepare helper series container(s)
# If predicting per account we will build per-account series on the fly; otherwise aggregate per-fund.
period_index = pd.date_range(dfb["period"].min(), dfb["period"].max(), freq={"M": "MS", "W": "W-MON", "D": "D"}[freq])
funds_to_run = fund_sel
if not funds_to_run:
    st.warning("Selecciona al menos un fondo en la barra lateral.")
    st.stop()

# Treat selecting all funds as "aggregate into single series"
period_index = pd.date_range(dfb["period"].min(), dfb["period"].max(),
                             freq={"M": "MS", "W": "W-MON", "D": "D"}[freq])
fund_choices = sorted(dfb["fondo"].unique().tolist())
if set(fund_sel) == set(fund_choices) and len(fund_choices) > 0:
    # user selected every available fund -> aggregate into one series
    funds_to_run = ["__ALL_FUNDS__"]
else:
    funds_to_run = fund_sel

# iterate funds
overall_progress = st.progress(0)
status = st.empty()
results = []

for i, fund in enumerate(funds_to_run, start=1):
    status.text(f"Procesando {i}/{len(funds_to_run)}: {fund}")

    # Build full series depending on selected target (no normalization of committed)
    if fund == "__ALL_FUNDS__":
        if target.startswith("Comprometido"):
            ts_full = dfb.groupby("period")[amount_col].sum().reindex(period_index).fillna(0.0).sort_index()
        else:
            # count rows per period across all funds
            ts_full = dfb.groupby("period").size().reindex(period_index).fillna(0.0).astype(float).sort_index()
        label = "Todos los fondos (agregado)"
        per_account_local = False
    else:
        label = fund
        per_account_local = per_account
        if target.startswith("Comprometido"):
            ts_full = dfb[dfb["fondo"] == fund].groupby("period")[amount_col].sum().reindex(period_index).fillna(0.0).sort_index()
        else:
            # count rows per period for this fund
            ts_full = dfb[dfb["fondo"] == fund].groupby("period").size().reindex(period_index).fillna(0.0).astype(float).sort_index()

    if per_account_local and fund != "__ALL_FUNDS__":
        # per-account: build per-account aggregated series for this fund
        grp = dfb[dfb["fondo"] == fund].groupby(["period", acct_col])[amount_col].sum().sort_index()
        acct_ids = sorted(grp.index.get_level_values(1).astype(str).unique().tolist())

        for acct in acct_ids:
            try:
                ts = grp.xs(acct, level=1, drop_level=True).reindex(period_index).fillna(0.0)
            except Exception:
                ts = pd.Series(0.0, index=period_index)

            if len(ts.dropna()) < max(3, min_train + 1):
                continue

            # Build single figure per account with all selected models overlaid
            fig, ax = plt.subplots(constrained_layout=True, figsize=(11, 4))
            ax.plot(ts.index, ts.values, label="Real", color="black", linewidth=2.0)

            colors = plt.cm.tab10.colors
            for midx, model_name in enumerate(selected_models):
                try:
                    pred_bt = rolling_backtest(ts, model_name=model_name, ma_window=ma_window, min_train=min_train)
                    fc = forecast_from_last(ts, model_name=model_name, ma_window=ma_window, horizon=horizon, freq=freq)
                except Exception as e:
                    st.warning(f"{model_name} fallo para cuenta {acct}: {e}")
                    continue

                # plot backtest predictions (only non-nan)
                if pred_bt.dropna().any():
                    ax.plot(pred_bt.index, pred_bt.values, label=f"{model_name} (backtest)",
                            color=colors[midx % len(colors)], linestyle="--", linewidth=1.5)
                # plot future forecast
                if len(fc) > 0:
                    ax.plot(fc.index, fc.values, label=f"{model_name} (futuro)",
                            color=colors[midx % len(colors)], linestyle=":", linewidth=1.5)

                results.append({"fund": fund, "acct": acct, "model": model_name})

            ax.axvline(ts.index.max(), linestyle="--", alpha=0.7)
            ax.set_title(f"{label} — Cuenta: {acct}")
            ax.set_xlabel("Periodo")
            ax.set_ylabel("Comprometido")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=9, ncol=2)
            st.pyplot(fig, use_container_width=True)

    else:
        # aggregated series per fund or aggregate-all case
        if fund != "__ALL_FUNDS__":
            ts = dfb[dfb["fondo"] == fund].groupby("period")[amount_col].sum().reindex(period_index).fillna(0.0).sort_index()

        if len(ts.dropna()) < max(3, min_train + 1):
            st.warning(f"{label}: muy pocos datos para backtest. Se omite.")
            overall_progress.progress(int(i / len(funds_to_run) * 100))
            continue

        # Build single figure per fund with all selected models overlaid
        fig, ax = plt.subplots(constrained_layout=True, figsize=(11, 4))
        ax.plot(ts.index, ts.values, label="Real", color="black", linewidth=2.0)

        colors = plt.cm.tab10.colors
        for midx, model_name in enumerate(selected_models):
            try:
                pred_bt = rolling_backtest(ts, model_name=model_name, ma_window=ma_window, min_train=min_train)
                fc = forecast_from_last(ts, model_name=model_name, ma_window=ma_window, horizon=horizon, freq=freq)
            except Exception as e:
                st.warning(f"{model_name} fallo para {label}: {e}")
                continue

            if pred_bt.dropna().any():
                ax.plot(pred_bt.index, pred_bt.values, label=f"{model_name} (backtest)",
                        color=colors[midx % len(colors)], linestyle="--", linewidth=1.5)
            if len(fc) > 0:
                ax.plot(fc.index, fc.values, label=f"{model_name} (futuro)",
                        color=colors[midx % len(colors)], linestyle=":", linewidth=1.5)

            results.append({"fund": fund, "model": model_name})

        ax.axvline(ts.index.max(), linestyle="--", alpha=0.7)
        ax.set_title(f"{label} (serie agregada)")
        ax.set_xlabel("Periodo")
        y_label = "Comprometido (importe)" if target.startswith("Comprometido") else "Número de inversores (count)"
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, ncol=2)
        st.pyplot(fig, use_container_width=True)

    overall_progress.progress(int(i / len(funds_to_run) * 100))

status.text("Procesamiento de fondos completado.")
overall_progress.empty()
st.success("Ejecución finalizada. Revisa los gráficos arriba.")
