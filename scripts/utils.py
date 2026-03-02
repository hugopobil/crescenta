from colorama import Fore, Style

def executive_note(text: str) -> str:
    # Streamlit supports markdown; we’ll just return strings for consistency
    return f"{text}"

def kpi_label(label: str) -> str:
    return f"{Style.BRIGHT}{label}{Style.RESET_ALL}"

def fmt_compact(n: float) -> str:
    n = float(n)
    a = abs(n)
    if a >= 1e9: return f"{n/1e9:.1f}B"
    if a >= 1e6: return f"{n/1e6:.1f}M"
    if a >= 1e3: return f"{n/1e3:.1f}K"
    return f"{n:.0f}"