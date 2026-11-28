"""Haal dagkoersen op via yfinance en sla ze op in DuckDB (tabel `prices`).

Gebruik (vanuit de projectmap):
    python -m src.ingest_prices
"""
import duckdb
import pandas as pd
import yfinance as yf

import config

COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume"]


def download(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    """Download gecorrigeerde dagkoersen (splits en dividend verwerkt) in long-formaat."""
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    frames = []
    available = set(raw.columns.get_level_values(0))
    for t in tickers:
        if t not in available:
            print(f"WAARSCHUWING: geen data voor {t}, overgeslagen")
            continue
        df = raw[t].dropna(how="all").reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        df = df.rename(columns={"index": "date"})
        df["ticker"] = t
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        frames.append(df[COLUMNS])
    if not frames:
        raise RuntimeError("Geen enkele ticker kon worden opgehaald.")
    return pd.concat(frames, ignore_index=True)


def validate(df: pd.DataFrame) -> None:
    """Simpele kwaliteitscontroles: print problemen, stop niet."""
    dupes = df.duplicated(["ticker", "date"]).sum()
    if dupes:
        print(f"WAARSCHUWING: {dupes} dubbele (ticker, datum)-rijen")
    bad = (df["close"] <= 0) | df["close"].isna()
    if bad.any():
        print(f"WAARSCHUWING: {bad.sum()} rijen met ontbrekende of niet-positieve koers")
    per_ticker = df.groupby("ticker")["date"].agg(["min", "max", "count"])
    print(per_ticker.to_string())


def save(df: pd.DataFrame) -> None:
    config.DATA_DIR.mkdir(exist_ok=True)
    con = duckdb.connect(str(config.DB_PATH))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            ticker VARCHAR, date DATE,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
            PRIMARY KEY (ticker, date)
        )
        """
    )
    con.register("new_prices", df)
    con.execute("INSERT OR REPLACE INTO prices SELECT * FROM new_prices")
    n = con.execute("SELECT count(*) FROM prices").fetchone()[0]
    print(f"Opgeslagen. Totaal in database: {n} rijen")
    con.close()


def main() -> None:
    tickers = sorted(set(config.TICKERS + [config.BENCHMARK]))
    df = download(tickers, config.START_DATE, config.END_DATE)
    validate(df)
    save(df)


if __name__ == "__main__":
    main()
