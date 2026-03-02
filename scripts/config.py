from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class AppConfig:
    app_title: str = "Crescenta — Análisis de Capital Comprometido"
    data_dir: Path = Path("data")

    default_xlsx: Path = Path("data/data.xlsx")
    default_parquet: Path = Path("data/data.parquet")
    default_csv: Path = Path("data/data.csv")

    min_date: str = "2000-01-01"
    max_date: str = "2100-01-01"

CONFIG = AppConfig()

