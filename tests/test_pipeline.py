"""Tests op synthetische koersen: geen internet of database nodig.

Draai vanuit de projectmap:  python -m pytest -q
"""
import numpy as np
import pandas as pd

from src.features import PRICE_FEATURES, build_features
from src.train import daily_rank_ic, run_walk_forward, walk_forward_splits

HORIZON, LAG = 5, 1
GAP = HORIZON + LAG


def make_prices(n_days=700, n_tickers=15, seed=0):
    """Willekeurige koersen (random walks) voor n_tickers + benchmark SPY."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    rows = []
    for t in [f"T{i:02d}" for i in range(n_tickers)] + ["SPY"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n_days)))
        volume = rng.integers(1_000_000, 5_000_000, n_days).astype(float)
        rows.append(pd.DataFrame({"ticker": t, "date": dates, "close": close, "volume": volume}))
    return pd.concat(rows, ignore_index=True)


def _features(prices):
    return build_features(prices, "SPY", HORIZON, LAG)


def test_features_do_not_use_future_prices():
    """Verander alle koersen/volumes ná een stopdatum: features t/m die datum mogen niet bewegen."""
    prices = make_prices()
    cutoff = np.sort(prices["date"].unique())[400]

    altered = prices.copy()
    future = altered["date"] > cutoff
    rng = np.random.default_rng(1)
    altered.loc[future, "close"] *= rng.uniform(0.5, 2.0, future.sum())
    altered.loc[future, "volume"] *= rng.uniform(0.1, 10.0, future.sum())

    a = _features(prices)
    b = _features(altered)
    a = a[a["date"] <= cutoff].reset_index(drop=True)
    b = b[b["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["ticker", "date"] + PRICE_FEATURES],
                                  b[["ticker", "date"] + PRICE_FEATURES])


def test_target_does_see_the_future():
    """Controle dat de test hierboven tanden heeft: de target moet wél reageren op toekomstige koersen."""
    prices = make_prices()
    cutoff = np.sort(prices["date"].unique())[400]
    altered = prices.copy()
    altered.loc[altered["date"] > cutoff, "close"] *= 1.5 + np.arange(
        (altered["date"] > cutoff).sum()) * 0.001

    a = _features(prices)
    b = _features(altered)
    last_day = a[a["date"] <= cutoff]["date"].max()
    ta = a[a["date"] == last_day]["target"].to_numpy()
    tb = b[b["date"] == last_day]["target"].to_numpy()
    assert not np.allclose(ta, tb)


def test_target_matches_manual_calculation():
    prices = make_prices(n_days=200, n_tickers=3)
    df = _features(prices)
    px = prices[prices["ticker"] == "T00"].sort_values("date").reset_index(drop=True)
    bx = prices[prices["ticker"] == "SPY"].sort_values("date").reset_index(drop=True)
    i = 100
    stock = px["close"][i + LAG + HORIZON] / px["close"][i + LAG] - 1
    bench = bx["close"][i + LAG + HORIZON] / bx["close"][i + LAG] - 1
    got = df[(df["ticker"] == "T00") & (df["date"] == px["date"][i])]["target"].iloc[0]
    assert np.isclose(got, stock - bench)


def test_last_days_have_no_target():
    df = _features(make_prices(n_days=200, n_tickers=3))
    last = df[df["ticker"] == "T00"].sort_values("date").tail(GAP)
    assert last["target"].isna().all()


def test_walk_forward_has_no_overlap_and_respects_gap():
    dates = pd.bdate_range("2021-01-04", periods=700)
    u = np.sort(dates.values)
    for train, test in walk_forward_splits(dates, n_folds=5, gap=GAP):
        assert train.max() < test.min()
        last_train_idx = np.searchsorted(u, train.max())
        first_test_idx = np.searchsorted(u, test.min())
        # De target van de laatste trainingsdag mag niet voorbij het begin van de test lopen.
        assert last_train_idx + GAP < first_test_idx + 1


def test_random_walk_has_no_edge():
    """Op pure ruis moet de IC rond nul liggen (anders lekt er iets)."""
    df = _features(make_prices())
    oos, _ = run_walk_forward(df, PRICE_FEATURES, gap=GAP)
    ic = daily_rank_ic(oos).mean()
    assert abs(ic) < 0.08


def test_metric_detects_planted_signal():
    """Controle dat de evaluatie echt een verband oppikt als dat er is."""
    df = _features(make_prices())
    rng = np.random.default_rng(2)
    df["planted"] = df["target"] + rng.normal(0, df["target"].std(), len(df))
    oos, _ = run_walk_forward(df, PRICE_FEATURES + ["planted"], gap=GAP)
    assert daily_rank_ic(oos).mean() > 0.3
