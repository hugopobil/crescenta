import streamlit as st
import numpy as np
from scripts.kpis import add_time_bucket, executive_timeseries, active_investors_timeseries, avg_ticket_timeseries
from scripts.charts import line_time_series, bar_time_series
from scripts.utils import fmt_compact
import matplotlib.pyplot as plt

# --- New: common figure size for all plots (width, height in inches)
FIGSIZE = (8, 3)

st.title("1) Visión Ejecutiva")
st.caption("Crecimiento y momento: cómo evoluciona el compromiso y cuáles son sus impulsores.")

df = st.session_state.get("df")
freq = st.session_state.get("freq", "M")

if df is None:
    st.warning("No hay datos cargados. Ve a la página principal primero.")
    st.stop()

dfb = add_time_bucket(df, freq=freq)
period_label = dfb["period_label"].iloc[0]

# Preguntas objetivo (para responder con el análisis)
# st.markdown("### Preguntas objetivo (para responder)")
# st.markdown("""
# - **¿Cómo describirías el negocio de Crescenta basándote en el conjunto de datos?**
# - **¿Qué te llama más la atención del rendimiento general? ¿Por qué?**
# - **¿Qué métricas crees que son core para este negocio?**
# """)

# KPIs row
total_committed = dfb["comprometido"].sum()
n_funds = dfb["fondo"].nunique()
n_investors = dfb["cuenta"].nunique()

c1, c2, c3 = st.columns(3)
c1.metric("Total comprometido (suma de registros)", fmt_compact(total_committed))
c2.metric("Fondos", f"{n_funds}")
c3.metric("Inversores (cuenta)", f"{n_investors}")

st.divider()

# Time series: total committed + Growth rate side-by-side
ts = executive_timeseries(dfb)

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Comprometido a lo largo del tiempo")
    st.info("Dinero comprometido con los fondos a lo largo del tiempo. Métrica clave de crecimiento. Busca puntos de inflexión que puedan estar ligados a campañas, lanzamientos o aperturas de fondos.")
    fig1 = line_time_series(
        ts["period"], ts["comprometido"],
        title="Total comprometido (serie temporal)",
        xlabel=period_label, ylabel="Comprometido",
        y_compact=True
    )
    fig1.set_size_inches(*FIGSIZE)
    st.pyplot(fig1, use_container_width=True)

with col2:
    st.markdown("### Momentum (tasa de crecimiento)")
    st.info("Aceleración vs desaceleración, relacionado con la estacionalidad y el impacto de iniciativas. Busca tendencias sostenidas (positivo o negativo) que indiquen cambios en el negocio.")  
    gr = ts.dropna(subset=["growth_rate"])
    fig2 = bar_time_series(
        gr["period"], gr["growth_rate"],
        title="Tasa de crecimiento (periodo a periodo)",
        xlabel=period_label, ylabel="Crecimiento",
        y_pct=True
    )
    fig2.set_size_inches(*FIGSIZE)
    st.pyplot(fig2, use_container_width=True)

st.divider()

# Drivers: active investors + avg ticket
st.markdown("### Impulsores del crecimiento: inversores activos vs ticket promedio")
# st.info("Lectura ejecutiva: si inversores ↑ pero ticket estable → crecimiento por adquisición. Si ticket ↑ pero inversores estables → crecimiento por wallet-share (más aporte por inversor).")
st.info("El pico de inversores puede ser el resultado de las campañas de retail, el pico de ticket medio representa el conjunto de inversores más sofisticados. Representa mas confianza. "
        "Negocio de inversores retail con capacidad de adquisición del negocio tradicional y recurrencia de inversores con confianza y volumen de capital."
        )

ai = active_investors_timeseries(dfb)
at = avg_ticket_timeseries(dfb)

colA, colB = st.columns(2)
with colA:
    figA = line_time_series(
        ai["period"], ai["active_investors"],
        title="Inversores activos a lo largo del tiempo",
        xlabel=period_label, ylabel="# Inversores",
        y_compact=False
    )
    figA.set_size_inches(*FIGSIZE)
    st.pyplot(figA, use_container_width=True)

with colB:
    figB = line_time_series(
        at["period"], at["avg_ticket"],
        title="Ticket promedio por inversor (por periodo)",
        xlabel=period_label, ylabel="Ticket promedio",
        y_compact=True
    )
    figB.set_size_inches(*FIGSIZE)
    st.pyplot(figB, use_container_width=True)




# --- ADDED: recurrencia de inversores (gráfico y explicación para público no técnico) ---
st.markdown("### Recurrencia de inversores")
st.info(
    "Este gráfico muestra cuántos inversores son 'nuevos' en un periodo versus cuántos son 'recurrentes' "
    "(ya habían invertido en el periodo anterior). Nos dice si el crecimiento viene de captar nuevos clientes "
    "o de hacer que los existentes aporten de nuevo."
)

# Construir conjuntos por periodo y calcular new vs returning
periods = sorted(dfb["period"].unique())
period_labels = [p.strftime("%Y-%m") if hasattr(p, "strftime") else str(p) for p in periods]

new_counts = []
returning_counts = []
retention_rate = []

prev_accounts = set()
for i, p in enumerate(periods):
    accounts = set(dfb.loc[dfb["period"] == p, "cuenta"].dropna().astype(str).unique())
    if i == 0:
        new = len(accounts)
        ret = 0
        rate = float("nan")
    else:
        new = len(accounts - prev_accounts)
        ret = len(accounts & prev_accounts)
        rate = ret / len(prev_accounts) if len(prev_accounts) > 0 else float("nan")
    new_counts.append(new)
    returning_counts.append(ret)
    retention_rate.append(rate)
    prev_accounts = accounts

# Mostrar gráficos en dos columnas
col1, col2 = st.columns(2)

with col1:
    # Gráfico apilado: nuevos vs recurrentes
    fig_rec, ax_rec = plt.subplots(constrained_layout=True, figsize=FIGSIZE)
    x = np.arange(len(periods))
    ax_rec.fill_between(x, 0, returning_counts, label="Recurrentes", color="#1f77b4", alpha=0.8)
    ax_rec.fill_between(x, returning_counts, np.array(returning_counts) + np.array(new_counts), label="Nuevos", color="#ff7f0e", alpha=0.8)
    ax_rec.set_xticks(x[:: max(1, int(len(x)/6))])
    ax_rec.set_xticklabels([period_labels[j] for j in x[:: max(1, int(len(x)/6))]], rotation=30, fontsize=8)
    ax_rec.set_ylabel("Número de inversores")
    ax_rec.set_title("Nuevos vs Recurrentes por periodo")
    ax_rec.legend(fontsize=9)
    ax_rec.grid(alpha=0.15)
    fig_rec.set_size_inches(*FIGSIZE)
    st.pyplot(fig_rec, use_container_width=True)

with col2:
    # Gráfico adicional: tasa de retención para cualquier periodo anterior
    fig_ret, ax_ret = plt.subplots(constrained_layout=True, figsize=FIGSIZE)
    retention_rates = []
    for lag in range(1, 4):  # Retención para 1, 2 y 3 periodos anteriores
        lag_retention = [
            len(set(dfb.loc[dfb["period"] == p, "cuenta"].dropna().astype(str).unique()) &
                set(dfb.loc[dfb["period"] == periods[i - lag], "cuenta"].dropna().astype(str).unique())) /
            len(set(dfb.loc[dfb["period"] == periods[i - lag], "cuenta"].dropna().astype(str).unique()))
            if i >= lag else None
            for i, p in enumerate(periods)
        ]
        retention_rates.append(lag_retention)
        ax_ret.plot(x, lag_retention, marker="o", label=f"Retención vs {lag} periodo(s) atrás")

    ax_ret.set_xticks(x[:: max(1, int(len(x)/6))])
    ax_ret.set_xticklabels([period_labels[j] for j in x[:: max(1, int(len(x)/6))]], rotation=30, fontsize=8)
    ax_ret.set_ylabel("Tasa de retención")
    ax_ret.set_title("Retención en múltiples periodos")
    ax_ret.set_ylim(0, 1)
    ax_ret.legend(fontsize=9)
    ax_ret.grid(alpha=0.15)
    fig_ret.set_size_inches(*FIGSIZE)
    st.pyplot(fig_ret, use_container_width=True)

# Explicación interpretativa para perfiles no técnicos
st.markdown("##### ¿Cómo interpretar estos gráficos?")
st.write(
    "- El crecimiento proviene de adquisición de nuevos inversores (marketing / distribución).\n"
    "- La tasa de retención muestra la fracción de inversores previos que vuelven en el siguiente periodo; valores bajos indican baja recurrencia.\n"
)

# # --- ADDED: respuestas explícitas a las preguntas objetivo basadas en los análisis mostrados ---
# st.markdown("## Respuestas")
# st.write(
#     "A partir de los gráficos y métricas presentadas podemos responder las preguntas iniciales de forma práctica:\n\n"
#     "- **¿Cómo describirías el negocio de Crescenta basándote en el dataset?**\n\n"
#     "   Crescenta parece ser una plataforma que combina adquisición de nuevos inversores con capacidad de retención (difícil de determinar por muestra); "
#     "   los picos de ticket indican además la presencia de inversores sofisticados que aportan grandes tickets al lanzarse fondos.\n\n"
#     "   *Asumo que el fondo se lanza al principio del dataset, cuando los inversores sofisticados entran primero y posteriormente se lanza la campaña de marketing.* \n\n"
#     "- **¿Qué te llama más la atención del rendimiento general? ¿Por qué?**\n\n"
#     "   Observamos picos en ticket promedio y periodos con aumento de inversores; esto sugiere campañas o lanzamientos exitosos. "
#     "   La continuidad en la retención indica que no todo el crecimiento es solo 'un solo aporte' sino que hay recurrencia.\n\n"
#     "   *Los inversores retail tienen mayor probabilidad de recurrencia, en el gráfico se observa que esa recurrencia coincide con el aumento de inversores.*\n\n"
#     "   *Es difícil determinar la recurrencia, los compromisos de los inversores con los fondos son anuales, habría que buscar recurrencia con 12 periodos **(insuficientes datos)***\n\n"
#     "- **¿Qué métricas crees que son core para este negocio?**\n\n"
#     "   1) **Total comprometido (escala del negocio):** *Esta métrica nos muestra el tamaño total del capital comprometido en los fondos, lo que refleja la magnitud del negocio y su capacidad para atraer inversiones.*\n\n"
#     "   2) **Número de inversores activos (adquisición):** *Nos ayuda a entender cuántos inversores están participando activamente en cada periodo, lo que indica la efectividad de las estrategias de adquisición y el alcance del negocio.*\n\n"
#     "   3) **Ticket promedio (calidad del aporte):** *El ticket promedio por inversor nos da una idea de la calidad de las inversiones. Un ticket promedio alto puede indicar la presencia de inversores sofisticados con mayor capacidad de aporte.*\n\n"
#     "   4) **Retención / recurrencia (salud del producto):** *La capacidad de retener inversores y lograr que vuelvan a invertir en periodos posteriores es un indicador clave de la confianza en el producto y la sostenibilidad del negocio.*\n\n"
#     "   5) **Impacto por campaña (evaluar eficiencia de inversión):** *Analizar los picos en las métricas clave durante periodos específicos nos permite evaluar la efectividad de las campañas de marketing o lanzamientos de nuevos fondos.*"
# )