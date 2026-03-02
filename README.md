# PE Analytics (Streamlit)

## Run
pip install -r requirements.txt
streamlit run app.py

## Data
Put your dataset at:
- data/commitments.parquet  (recommended)
or
- data/commitments.csv

Expected schema:
fondo (str), cuenta (str), comprometido (int), fecha (datetime)