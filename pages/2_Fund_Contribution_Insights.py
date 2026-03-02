import streamlit as st

from scripts.kpis import add_time_bucket, fund_totals, fund_mix_pivot, investor_totals
from scripts.charts import barh_series, stacked_area, pareto_curve
from scripts.utils import fmt_compact

st.title("2) Contribuciones por Fondo y Concentraciones")
st.caption("Que fondos empujan más capital, qué tan diversificada está la mezcla, y si existe riesgo de concentración.")

df = st.session_state.get("df")
freq = st.session_state.get("freq", "M")
top_n_funds = st.session_state.get("top_n_funds", 8)
top_n_investors = st.session_state.get("top_n_investors", 20)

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

totals = fund_totals(dfb)
total_all = totals.sum()
top_share = totals.head(top_n_funds).sum() / total_all if total_all else 0.0

c1, c2, c3 = st.columns(3)
c1.metric("Total committed", fmt_compact(total_all))
c2.metric(f"Top {top_n_funds} funds share", f"{top_share:.1%}")
c3.metric("Funds", f"{len(totals)}")

st.divider()
c1, c2 = st.columns(2)

with c1:
    st.markdown("### Top fondos por capital comprometido")
    st.info("Los fondos con las contribuciones más grandes son los motores del negocio de Crescenta. \n" \
    "Se observa el posible riesgo de dependencia (demasiada participación en pocos fondos).")
    fig1 = barh_series(totals.head(15), title="Top funds by total committed", xlabel="Committed")
    fig1.set_size_inches(4, 2)
    st.pyplot(fig1, use_container_width=False)

with c2:
    st.markdown(f"### Mix temporal fondos (Top {top_n_funds})")
    st.info("El crecimiento diversificado es más saludable. El dominio de un solo color indica dependencia de un solo producto.")
    mix = fund_mix_pivot(dfb, top_n=top_n_funds)
    fig2 = stacked_area(mix, title=f"Mix de comprometido temporal (Top {top_n_funds} fondos)", xlabel=period_label, ylabel="Comprometido")
    fig2.set_size_inches(4, 2)
    fig2.legend().set_visible(False)  # Remove the legend
    # fig2.set_xlabel("Meses")  # Set x-axis label to "Meses" (Months)
    st.pyplot(fig2, use_container_width=False)

st.divider()

st.markdown("### Concentración de inversores (Pareto)")
st.info("Si pocos inversores representan todo el capital, Crescenta tendría concentración y riesgo de volatilidad (ej: si un gran inversor se retira).")
inv_totals = investor_totals(dfb)
fig3, n80 = pareto_curve(inv_totals, title="Pareto of investor concentration")
fig3.set_size_inches(4, 2)
st.pyplot(fig3, use_container_width=False)
st.warning(f"**80% del capital comprometido es aportado por aproximadamente los {n80} principales inversores (cuentas).**")

# st.markdown("## Respuestas")
# st.write(
#     "A partir de los gráficos y métricas presentadas podemos responder las preguntas iniciales de forma práctica:\n\n"
#     "- **¿Cómo describirías el negocio de Crescenta basándote en el dataset?**\n\n"
#     "  Crescenta parece ser un negocio donde una parte significativa del capital comprometido proviene de un número reducido de fondos principales, "
#     "lo que sugiere una dependencia en estos fondos clave. Además, el mix temporal muestra que el crecimiento diversificado es más saludable, "
#     "pero podría haber riesgos si un solo fondo domina.\n\n"
#     "- **¿Qué te llama más la atención del rendimiento general? ¿Por qué?**\n\n"
#     "  La alta concentración de capital en pocos inversores (según el análisis de Pareto) es notable, ya que aproximadamente el 80% del capital "
#     "proviene de un pequeño grupo de inversores. Esto podría representar un riesgo significativo si alguno de estos inversores decide retirarse.\n\n"
#     "- **¿Qué métricas crees que son core para este negocio?**\n\n"
#     "   1) La participación de los fondos principales (top funds share). \n\n"
#     "   2) El número de fondos activos. \n\n"
#     "   3) Concentración de inversores (análisis de Pareto). \n\n"
# )