"""Centrale instellingen voor het prototype. Pas dingen hier aan, niet verspreid in de scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "beurs.duckdb"

# Periode van de koersdata (END_DATE = None betekent: tot vandaag).
START_DATE = "2021-01-01"
END_DATE = None

# Benchmark waartegen het relatieve rendement wordt gemeten.
BENCHMARK = "SPY"

# Voorspelhorizon in handelsdagen.
HORIZON = 5

# Features zijn bekend na de slotkoers van dag t. We nemen aan dat je pas op de
# slotkoers van dag t+1 instapt (conservatief), en meten het rendement vanaf daar.
ENTRY_LAG = 1

# Universum: grote US-aandelen. Let op survivorship bias: dit zijn bedrijven die NU
# groot zijn, terwijl bedrijven die onderweg zijn gekrompen of verdwenen ontbreken.
# Voor een prototype is dat acceptabel, voor serieuze conclusies niet.
TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "BRK-B", "JPM",
    "LLY", "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "ABBV",
    "WMT", "NFLX", "BAC", "CRM", "ORCL", "CVX", "KO", "MRK", "AMD", "PEP",
    "TMO", "ADBE", "LIN", "MCD", "CSCO", "ABT", "ACN", "WFC", "DIS", "GE",
    "IBM", "QCOM", "TXN", "VZ", "INTU", "CAT", "AMGN", "PFE", "NKE", "HON",
]
