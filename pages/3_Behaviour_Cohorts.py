import streamlit as st
import numpy as np

from scripts.kpis import add_time_bucket, new_vs_returning, cohort_retention_matrix, funds_per_investor
from scripts.charts import line_time_series, heatmap_matrix
from scripts.utils import fmt_compact

st.title("3) Comportamiento de Inversores y Cohortes")
st.caption("Adquisición vs retención, retención de actividad por cohorte, y diversificación entre fondos.")

df = st.session_state.get("df")
freq = st.session_state.get("freq", "M")

if df is None:
    st.warning("No data loaded. Go to the main page first.")
    st.stop()

dfb = add_time_bucket(df, freq=freq)
period_label = dfb["period_label"].iloc[0]

# st.markdown("### Preguntas objetivo (para responder)")
# st.markdown("""
# - **¿Cómo describirías el negocio de Crescenta basándote en el conjunto de datos?**
# - **¿Qué te llama más la atención del rendimiento general? ¿Por qué?**
# - **¿Qué métricas crees que son core para este negocio?**
# """)

# --- ADDED: respuestas automáticas a las preguntas objetivo (explicadas para público no técnico) ---
# intentamos usar columnas sensatas si existen (comprometido / cuenta / fondo)
numeric_cols = dfb.select_dtypes(include=[np.number]).columns.tolist()
amount_col = "comprometido" if "comprometido" in dfb.columns else (numeric_cols[0] if numeric_cols else None)

# básicos
n_funds = int(dfb["fondo"].nunique())
n_investors = int(dfb["cuenta"].nunique()) if "cuenta" in dfb.columns else None
total_committed = float(dfb[amount_col].sum()) if amount_col else None

# tendencia reciente (último periodo vs media de los 3 previos)
period_sums = dfb.groupby("period")[amount_col].sum() if amount_col else None
recent_note = ""
try:
    if period_sums is not None and len(period_sums) >= 4:
        last = period_sums.iloc[-1]
        prev_mean = period_sums.iloc[-4:-1].mean()
        change_pct = (last - prev_mean) / prev_mean if prev_mean != 0 else float("nan")
        recent_note = f"En el último periodo el total comprometido es {fmt_compact(last)} " \
                      f"({change_pct:+.0%} vs media de los 3 periodos previos)."
    else:
        recent_note = "No hay suficiente historial para comparar la tendencia reciente."
except Exception:
    recent_note = "No se pudo calcular la tendencia reciente."

# retención media proxy (si la matriz de cohortes está disponible)
try:
    matrix = cohort_retention_matrix(dfb)
    # ignorar la primera columna (cohorte 0->0) y promediar el resto
    retention_avg = matrix.iloc[:, 1:].stack().mean()
    retention_note = f"Tasa de retención media (proxy de actividad) ≈ {retention_avg:.1%}"
except Exception:
    retention_note = "No se pudo calcular la retención media."

# concentración por fondo (participación del top1)
top_share_note = ""
if amount_col:
    by_fund = dfb.groupby("fondo")[amount_col].sum().sort_values(ascending=False)
    if not by_fund.empty:
        top1 = by_fund.iloc[0]
        share = top1 / by_fund.sum() if by_fund.sum() > 0 else 0
        top_share_note = f"El fondo con más volumen concentra ~{share:.1%} del total histórico."

# Diversificación: fondos por inversor
try:
    fpi = funds_per_investor(dfb)
    avg_funds_per_investor = fpi.mean()
    diversification_note = f"Fondos medios por inversor ≈ {avg_funds_per_investor:.2f}"
except Exception:
    diversification_note = "No se pudo calcular diversificación."

# Render respuestas en lenguaje claro
st.markdown("### Inversores nuevos vs recurrentes")
st.info("Picos de nuevos inversores indican exito de adquisición. Los inversores recurrentes indican confianza y retención.")
lc = new_vs_returning(dfb)

colA, colB = st.columns(2)
with colA:
    figA = line_time_series(
        lc["period"], lc["new_investors"],
        title="New investors over time",
        xlabel=period_label, ylabel="# Nuevos inversores"
    )
    st.pyplot(figA, use_container_width=True)

with colB:
    figB = line_time_series(
        lc["period"], lc["returning_investors"],
        title="Recurrencia Temporal",
        xlabel=period_label, ylabel="# Inversor recurrente"
    )
    st.pyplot(figB, use_container_width=True)

st.divider()

st.markdown("### Retención de cohortes (proxy de actividad)")
st.info("Los cohortes se forman por el periodo de la primera actividad. " \
"La matriz muestra qué % de cada cohorte sigue activa en periodos posteriores (ej: sigue comprometiendo)."
"Los datos muestran que las camapañas mas efectivas en el úlitmo trimestre atraen inversores de mayor calidad. \n\n"
"**La matriz se aplica únicamente sobre aportaciones de capital.**"
)

matrix = cohort_retention_matrix(dfb)
figC = heatmap_matrix(matrix, title="Mapa de calor matriz de cohorte (activity proxy)", xlabel=period_label, ylabel="Cohort (first period)")
st.pyplot(figC, use_container_width=True)

st.divider()

st.markdown("### Diversificación — número de fondos por inversor")
st.info("Cuantos más fondos por inversor, mejor: indica confianza y cross-sell. \n\n " \
    "Si la mayoría de los inversores solo tiene un fondo, hay potencial de upsell.")

fpi = funds_per_investor(dfb)
c1, c2 = st.columns(2)
c1.metric("Fondos medios por inversor", f"{fpi.mean():.2f}")
c2.metric("Inversores con más de 2 fondos", f"{(fpi >= 2).mean():.1%}")

# Simple table for exec-friendly view
st.markdown("#### Top investors by diversification (funds count)")
st.dataframe(
    fpi.head(20).rename("n_funds").reset_index().rename(columns={"index": "cuenta"}),
    use_container_width=True
)

# st.markdown("## Respuestas")
# st.write(
#     "A partir de los gráficos y métricas presentadas podemos responder las preguntas iniciales de forma práctica:\n\n"
#     "- **¿Cómo describirías el negocio de Crescenta basándote en el dataset?**\n\n"
#     "   Los datos muestran picos altos de nuevos inversores, reflejando el trabajo de marketing y ROI altos."
#     "   Una recurrencia elevada y estable indica un modelo de negocio que genera confianza."
#     "   La poca diversificación y porcentage bajo de inversores en más de dos fondos indica poca confianza del inversor en los fondos o la limitación para aportar capital adicional. \n\n"
#     "- **¿Qué te llama más la atención del rendimiento general? ¿Por qué?**\n\n"
#     "  El mapa de calor es dificil de interpretar ya que la recurrencia en aportación de capital tiene una frecuencia anual. \n\n"
#     "- **¿Qué métricas crees que son core para este negocio?**\n\n"
#     "   1) Tener cohortes que sean recurrentes en los compromisos de capital. \n\n"
#     "   2) Una recurrencia mensual puede significar tipo de inversor periódico a partir de salario. \n\n"
#     "   3) La curva de Pareto indica que buena parte del capital se atribuye a los mejores inversores. Esto puede representar un problema. \n\n"
# )