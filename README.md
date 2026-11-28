# beurs-llm: prototype stap 1 en 2

Baseline zonder nieuws: LightGBM op alleen koersfeatures, met walk-forward validatie.
Dit is het referentiepunt waartegen je later FinBERT- en LLM-features vergelijkt.

## Starten (Mac, vanuit de projectmap)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q          # tests op synthetische data, geen internet nodig
python -m src.ingest_prices  # haalt koersen op via yfinance, schrijft data/beurs.duckdb
python -m src.train          # baseline met walk-forward, print de resultaten
```

In PyCharm: kies `.venv` als interpreter (Settings → Project → Python Interpreter).

## Wat er gebeurt

- `config.py`: tickers, periode, horizon (5 handelsdagen), benchmark (SPY).
- `src/ingest_prices.py`: dagkoersen (gecorrigeerd voor splits en dividend) naar DuckDB.
- `src/features.py`: momentum, volatiliteit, volume, afstand tot 50-daags gemiddelde, marktcontext.
  Target = relatief rendement vs. SPY over 5 dagen, met instap op de slotkoers van de dag erna.
- `src/train.py`: expanding-window walk-forward met een gat (gap) tussen train en test, zodat
  overlappende targets niet lekken. Meet de dagelijkse rank-IC en het verschil tussen de beste
  en slechtste 20% voorspellingen.
- `tests/test_pipeline.py`: controleert o.a. dat features niets van toekomstige koersen gebruiken.

## Hoe lees je het resultaat

- Rank-IC rond 0,00 tot 0,02 is bij alleen koersfeatures normaal. Dat is geen fout.
- Een verdacht hoge IC (bijv. > 0,1) wijst bijna altijd op lekkage, niet op een goed model.
- Alles is vóór transactiekosten.
- Het universum bestaat uit bedrijven die nu groot zijn (survivorship bias).

## Volgende stappen

1. Nieuwsbron kiezen met echte historische tijdstempels, en `news`-tabel in DuckDB.
2. Labeling van 500 koppen (FinBERT en LLM), handmatig 50 tot 100 controleren.
3. Sentimentkolommen per ticker per handelsdag aan de featuretabel toevoegen en
   `run_walk_forward` opnieuw draaien met de uitgebreide kolomlijst.
