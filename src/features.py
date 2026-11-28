"""Koersfeatures en target. Alleen pandas/numpy, zodat dit los te testen is.

Tijdsregel: een feature op rij (ticker, datum t) mag alleen informatie tot en met de
slotkoers van t gebruiken. De target kijkt vooruit, maar wordt nooit als feature gebruikt.
"""
import numpy as np
import pandas as pd

PRICE_FEATURES = [
    "mom_1d", "mom_5d", "mom_20d", "mom_60d",
    "vol_20d", "volume_ratio", "dist_ma50",
    "rel_mom_20d",
    "mkt_mom_5d", "mkt_mom_20d", "mkt_vol_20d",
]


def _single(px: pd.DataFrame, horizon: int, lag: int) -> pd.DataFrame:
    """Features en voorwaarts rendement voor één ticker (rijen = handelsdagen)."""
    px = px.sort_values("date").reset_index(drop=True)
    c, v = px["close"], px["volume"]
    ret1 = c / c.shift(1) - 1

    out = pd.DataFrame({"date": px["date"]})
    for n in (1, 5, 20, 60):
        out[f"mom_{n}d"] = c / c.shift(n) - 1
    out["vol_20d"] = ret1.rolling(20).std()
    out["volume_ratio"] = v / v.rolling(20).mean()
    out["dist_ma50"] = c / c.rolling(50).mean() - 1
    # Voorwaarts rendement: instap op slotkoers t+lag, uitstap `horizon` dagen later.
    out["fwd_ret"] = c.shift(-(lag + horizon)) / c.shift(-lag) - 1
    return out.replace([np.inf, -np.inf], np.nan)


def build_features(
    prices: pd.DataFrame, benchmark: str, horizon: int = 5, lag: int = 1
) -> pd.DataFrame:
    """Eén rij per (ticker, datum) met PRICE_FEATURES en `target`.

    `target` = relatief rendement (aandeel min benchmark) over `horizon` dagen, na `lag`.
    De laatste `horizon + lag` dagen per ticker hebben target = NaN (nog niet bekend).
    """
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    bench_px = prices[prices["ticker"] == benchmark]
    if bench_px.empty:
        raise ValueError(f"Benchmark {benchmark} ontbreekt in de koersdata")
    bench = _single(bench_px, horizon, lag)
    market = bench[["date", "mom_5d", "mom_20d", "vol_20d", "fwd_ret"]].rename(
        columns={
            "mom_5d": "mkt_mom_5d",
            "mom_20d": "mkt_mom_20d",
            "vol_20d": "mkt_vol_20d",
            "fwd_ret": "mkt_fwd_ret",
        }
    )

    frames = []
    for ticker, px in prices[prices["ticker"] != benchmark].groupby("ticker"):
        f = _single(px, horizon, lag)
        f.insert(0, "ticker", ticker)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True).merge(market, on="date", how="left")

    df["rel_mom_20d"] = df["mom_20d"] - df["mkt_mom_20d"]
    df["target"] = df["fwd_ret"] - df["mkt_fwd_ret"]
    df = df.drop(columns=["fwd_ret", "mkt_fwd_ret"])
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)
