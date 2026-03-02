import streamlit as st
from pathlib import Path

from scripts.config import CONFIG
from scripts.io import load_data, list_excel_sheets

st.set_page_config(page_title=CONFIG.app_title, layout="wide")
st.title(CONFIG.app_title)
# st.caption("Executive-grade analytics for commitments across funds & investors.")
st.caption("Analítica de datos sobre información de volumen de capital comprometido (fondos e inversores)")

with st.sidebar:
    st.header("Fuente de información")

    # default path priority: xlsx > parquet > csv
    if CONFIG.default_xlsx.exists():
        default_path = str(CONFIG.default_xlsx)
    elif CONFIG.default_parquet.exists():
        default_path = str(CONFIG.default_parquet)
    elif CONFIG.default_csv.exists():
        default_path = str(CONFIG.default_csv)
    else:
        default_path = str(CONFIG.default_xlsx)

    data_path = st.text_input("Ruta a la información", value=default_path)

    sheet_name = None
    if data_path.lower().endswith((".xlsx", ".xls")):
        try:
            sheets = list_excel_sheets(data_path)
            sheet_name = st.selectbox("Excel sheet", sheets, index=0)
        except Exception as e:
            st.warning(f"Cannot read sheets yet: {e}")

    st.header("Time granularity")
    freq = st.selectbox("Bucket", ["M", "W", "D"], index=0, help="Monthly recommended for executive reviews.")

    st.header("Controles")
    top_n_funds = st.slider("Top fondos (mix)", 1, 10, 4)
    top_n_investors = st.slider("Top inversores (Pareto)", 5, 100, 10)

try:
    df = load_data(data_path, sheet_name=sheet_name)

    st.success(
        f"Datos cargados {len(df):,} registros  |  Fondos: {df['fondo'].nunique()}  |  Inversores: {df['cuenta'].nunique()}"
    )

    st.session_state["df"] = df
    st.session_state["freq"] = freq
    st.session_state["top_n_funds"] = top_n_funds
    st.session_state["top_n_investors"] = top_n_investors

    # st.info("Navigate pages using Streamlit’s left menu. Use sidebar controls to adjust granularity and cutoffs.")
    st.info("Las páginas se navegan usando el menu a la izqueirda. Utilizar la barra de controles para ajustar granularidad de la información y filtros.")
except Exception as e:
    st.error(f"Error cargando información: {e}")
    st.stop()