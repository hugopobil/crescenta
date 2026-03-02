import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Segmentación 3D de clientes", layout="wide")

st.title("Segmentación 3D de clientes")
st.markdown(
    "Crea una segmentación interactiva (scatter 3D) basada en métricas por cuenta dentro de uno o varios fondos. "
    "Las características por defecto son: total comprometido, ticket medio y diferencia media entre aportaciones (delta)."
)

# Load dataframe (prefer session state)
df = st.session_state.get("df", None)
if df is None:
    st.info("No se detectó dataset en session_state. Puedes subir un archivo (csv/xlsx) para probar.")
    uploaded = st.file_uploader("Sube dataset", type=["csv", "xlsx", "xls"], key="seg_upload")
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
            st.success("Dataset cargado temporalmente.")
        except Exception as e:
            st.error(f"Error leyendo el fichero: {e}")
            st.stop()
    else:
        st.stop()

# --- NEW: detectar y resolver columnas duplicadas para evitar errores (pyarrow / operaciones posteriores) ---
dup_cols = df.columns[df.columns.duplicated()].tolist()
if dup_cols:
    st.warning(f"Se detectaron columnas duplicadas: {sorted(set(dup_cols))}. Puedes elegir renombrar las duplicadas o eliminar repetidos.")
    col_action = st.radio("Acción sobre columnas duplicadas", ("Renombrar duplicadas (mantener todas)", "Eliminar duplicadas (mantener primera)"), index=0)
    if col_action.startswith("Renombrar"):
        counts = {}
        new_cols = []
        for c in df.columns:
            if c in counts:
                counts[c] += 1
                new_cols.append(f"{c}__dup{counts[c]}")
            else:
                counts[c] = 0
                new_cols.append(c)
        df.columns = new_cols
        st.info("Columnas duplicadas renombradas (se añadieron sufijos __dupN). Revisa el listado de columnas si lo deseas.")
    else:
        df = df.loc[:, ~df.columns.duplicated()]
        st.info("Columnas duplicadas eliminadas (se mantuvo la primera aparición).")
# --- END NEW ---

# Basic checks and defaults
if "fondo" not in df.columns:
    st.error("El dataset debe incluir columna 'fondo'.")
    st.stop()
if not any(c in df.columns for c in ["comprometido", "amount", "monto", "valor"]):
    st.error("El dataset debe incluir una columna numérica con importe (ej. 'comprometido').")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Configuración")
    funds = sorted(df["fondo"].astype(str).unique().tolist())
    sel_funds = st.multiselect("Fondos", options=funds, default=funds[:1], help="Selecciona fondo(s) para construir las métricas por cliente.")
    # detect amount column
    preferred = [c for c in ["comprometido", "amount", "monto", "valor"] if c in df.columns]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    amount_options = preferred + [c for c in numeric_cols if c not in preferred]
    amount_col = st.selectbox("Columna importe", amount_options, index=0, help="Columna numérica usada como importe.")
    acct_col = "cuenta" if "cuenta" in df.columns else st.text_input("Nombre columna cuenta", value="cuenta", help="Columna que identifica inversores. Si no existe crea una agrupación por identificador disponible.")
    date_col = st.selectbox("Columna fecha (opcional)", options=[None] + [c for c in df.columns if "fecha" in c or "date" in c], index=1 if any("fecha" in c for c in df.columns) else 0)
    window_periods = st.slider("Periodo de observación (periodos contiguos)", 1, 24, 6, help="Número de periodos (meses/semanas/días, según preprocesado) para calcular diferencias cuando haya columna fecha.")
    n_clusters = st.slider("Número de clusters (k)", 2, 10, 4)
    scale_features = st.checkbox("Estandarizar características", value=True)
    use_pca = st.checkbox("Reducir dimensionalidad por PCA antes de clustering (mejora visual)", value=True)
    run_btn = st.button("Ejecutar segmentación")

if not run_btn:
    st.info("Configura la segmentación a la izquierda y pulsa 'Ejecutar'.")
    st.stop()

# Filter selected funds
df_sel = df[df["fondo"].astype(str).isin(sel_funds)].copy()
if df_sel.empty:
    st.error("No hay datos para los fondos seleccionados.")
    st.stop()

# Prepare per-account features
def build_account_features(df_in, acct_col, amount_col, date_col=None, window_periods=6):
    # group by account (and optionally use temporal ordering)
    df_local = df_in.copy()
    if date_col is not None and date_col in df_local.columns:
        df_local[date_col] = pd.to_datetime(df_local[date_col], errors="coerce")
        df_local = df_local.dropna(subset=[date_col])
        # order by account + date
        df_local = df_local.sort_values([acct_col, date_col])
    else:
        # if no date, preserve natural order
        pass

    # aggregate per account: total, count, mean ticket, std ticket
    agg = df_local.groupby(acct_col)[amount_col].agg(
        total_committed="sum",
        n_contrib="count",
        mean_ticket="mean",
        std_ticket="std",
    ).reset_index()

    # compute mean delta between consecutive contributions per account (if date/order available)
    def mean_delta(group):
        vals = group[amount_col].values
        if len(vals) < 2:
            return 0.0
        diffs = np.abs(np.diff(vals))
        return float(np.nanmean(diffs))

    try:
        deltas = df_local.groupby(acct_col).apply(mean_delta).rename("mean_delta").reset_index()
        agg = agg.merge(deltas, on=acct_col, how="left")
        agg["mean_delta"] = agg["mean_delta"].fillna(0.0)
    except Exception:
        agg["mean_delta"] = 0.0

    # optional recency/frequency proxies if date provided
    if date_col is not None and date_col in df_local.columns:
        last_date = df_local[date_col].max()
        rec = df_local.groupby(acct_col)[date_col].max().reset_index().rename(columns={date_col: "last_date"})
        rec["days_since_last"] = (last_date - rec["last_date"]).dt.days
        agg = agg.merge(rec[[acct_col, "days_since_last"]], on=acct_col, how="left")
    else:
        agg["days_since_last"] = np.nan

    # fill nan std
    agg["std_ticket"] = agg["std_ticket"].fillna(0.0)
    return agg

acct_col_real = acct_col if acct_col in df_sel.columns else df_sel.columns[0]
features_df = build_account_features(df_sel, acct_col_real, amount_col, date_col=date_col, window_periods=window_periods)
if features_df.empty:
    st.error("No se pudieron construir características por cuenta.")
    st.stop()

st.markdown("### Muestra de características por cuenta")
st.dataframe(features_df.head(10), use_container_width=True)

# Feature selection for clustering: let user choose 3 (for direct 3D) or >3 (will PCA to 3)
default_feats = ["total_committed", "mean_ticket", "mean_delta"]
all_feats = [c for c in features_df.columns if c not in [acct_col_real]]
selected_feats = st.multiselect("Características para segmentación (elige 3 preferiblemente)", options=all_feats, default=default_feats)

if len(selected_feats) < 2:
    st.error("Selecciona al menos 2 características.")
    st.stop()

X = features_df[selected_feats].fillna(0.0).astype(float).values

# Scaling
if scale_features:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.copy()

# Optional PCA for visualization / reduction
if use_pca and X_scaled.shape[1] > 3:
    pca = PCA(n_components=3, random_state=0)
    X_vis = pca.fit_transform(X_scaled)
    pca_note = f"PCA applied -> explained variance: {np.round(pca.explained_variance_ratio_.sum(), 3)}"
else:
    # if ≤3 features, pad/truncate to 3 dims for 3D plotting
    if X_scaled.shape[1] >= 3:
        X_vis = X_scaled[:, :3]
    else:
        # pad with zeros
        X_vis = np.hstack([X_scaled, np.zeros((X_scaled.shape[0], 3 - X_scaled.shape[1]))])
    pca_note = "PCA not applied (≤3 features)."

# Clustering
kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
labels = kmeans.fit_predict(X_scaled)
features_df["cluster"] = labels

# Silhouette (if possible)
sil_score = None
if len(np.unique(labels)) > 1 and X_scaled.shape[0] > n_clusters:
    try:
        sil_score = silhouette_score(X_scaled, labels)
    except Exception:
        sil_score = None

# Prepare 3D dataframe for plotting
plot_df = pd.DataFrame({
    "x": X_vis[:, 0],
    "y": X_vis[:, 1],
    "z": X_vis[:, 2],
    acct_col_real: features_df[acct_col_real].astype(str),
    "cluster": labels
})
# add tooltip columns (original features)
for col in selected_feats:
    plot_df[col] = features_df[col].values

# 3D scatter with plotly
st.markdown("### Scatter 3D de segmentación")
st.caption(pca_note)
fig = px.scatter_3d(
    plot_df, x="x", y="y", z="z",
    color=plot_df["cluster"].astype(str),
    hover_data=[acct_col_real] + selected_feats,
    size_max=6,
    title="Segmentación 3D (clusters coloreados)"
)
fig.update_traces(marker=dict(size=4, opacity=0.8), selector=dict(mode="markers"))
st.plotly_chart(fig, use_container_width=True)

# --- ADDED: explicaciones automáticas por cluster (texto para no técnicos) ---
st.markdown("### Explicación de clusters (resumen ejecutiva por cluster)")

# build simple summary stats per cluster
cluster_stats = features_df.groupby("cluster").agg(
    n_clients=("cluster", "size"),
    total_mean=("total_committed", "mean"),
    total_median=("total_committed", "median"),
    mean_ticket=("mean_ticket", "mean"),
    mean_delta=("mean_delta", "mean"),
    avg_contribs=("n_contrib", "mean"),
    days_since_last_mean=("days_since_last", "mean")
).reset_index()

def fmt_money(x):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "N/A"
        return f"€{x:,.0f}"
    except Exception:
        return str(x)

# order clusters by average committed to assign sensible labels (alto/medio/bajo)
order = cluster_stats.sort_values("total_mean", ascending=False)["cluster"].tolist()
median_total = cluster_stats["total_mean"].median()
median_contribs = cluster_stats["avg_contribs"].median()

# --- CHANGED: show the generic explanation once (for non-technical audience) BEFORE the per-cluster loop --
st.markdown("**Interpretación general (arquetipos) — lee esto antes de revisar cada cluster:**")
st.markdown(
    "- *Alta aportación / Alta frecuencia:* clientes de alto valor y actividad. Priorizar retención y ofertas personalizadas.\n"
    "- *Valor medio / Intermitentes:* aportaciones moderadas y comportamiento irregular. Trabajar reactivación y aumentar frecuencia.\n"
    "- *Bajo valor / Baja frecuencia:* aportaciones pequeñas y espaciadas. Enfocar en adquisición coste-eficiente o automatización de re-engagement.\n\n"
)
# --- END CHANGED ---

for _, r in cluster_stats.sort_values("cluster").iterrows():
    cid = int(r["cluster"])
    n = int(r["n_clients"])
    tmean = fmt_money(r["total_mean"])
    tmed = fmt_money(r["total_median"])
    mt = f"€{r['mean_ticket']:,.1f}" if not np.isnan(r["mean_ticket"]) else "N/A"
    md = f"{r['mean_delta']:,.1f}" if not np.isnan(r["mean_delta"]) else "N/A"
    nc = f"{r['avg_contribs']:.1f}" if not np.isnan(r["avg_contribs"]) else "N/A"
    days = f"{int(r['days_since_last_mean'])} días" if not np.isnan(r["days_since_last_mean"]) else "N/A"

    # determine descriptive archetype based on ordering
    if cid == order[0]:
        archetype = "Alta aportación / Alta frecuencia"
        suggestion = "*Acción sugerida:* priorizar retención y upsell (programas VIP, comunicaciones personalizadas)."
    elif len(order) > 1 and cid == order[1]:
        archetype = "Valor medio / Intermitentes"
        suggestion = "*Acción sugerida:* campañas de reactivación y test A/B de mensajes."
    else:
        archetype = "Bajo valor / Baja frecuencia"
        suggestion = "*Acción sugerida:* filtrar para adquisición económica o automatizar re-engagement."

    st.info(f"**Cluster {cid} — {n} clientes — _{archetype}_**")
    st.markdown(
        f"- *Comprometido medio por cliente:* **{tmean}** (mediana **{tmed}**)\n"
        f"- *Ticket medio:* **{mt}**\n"
        f"- *Diferencia media entre aportaciones (delta):* *{md}*\n"
        f"- *Promedio de aportaciones por cliente:* *{nc}*\n"
        f"- *Recencia media:* *{days}*\n\n"
        f"{suggestion}"
    )