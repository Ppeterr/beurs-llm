"""Baseline: LightGBM op alleen koersfeatures, met walk-forward validatie.

Gebruik (vanuit de projectmap):
    python -m src.train

Later voeg je LLM-/FinBERT-kolommen toe aan de feature-lijst en vergelijk je dezelfde
splits (model A zonder, model B/C met nieuwsfeatures).
"""
import numpy as np
import pandas as pd

import config
from src.features import PRICE_FEATURES, build_features


def make_model():
    """LightGBM als het geïnstalleerd is; anders een sklearn-equivalent (alleen voor testen)."""
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.03, num_leaves=15,
            min_child_samples=200, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
        )
        return model, "lightgbm"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=5.0, random_state=0,
        )
        return model, "sklearn-fallback (LightGBM niet geïnstalleerd)"


def walk_forward_splits(dates, n_folds: int = 5, min_train_frac: float = 0.5, gap: int = 6):
    """Expanding window. Levert (train_dates, test_dates) per fold.

    `gap` (>= horizon + lag) haalt de laatste trainingsdagen weg, omdat hun target nog
    in de testperiode doorloopt. Zonder gap lekt informatie van test naar train.
    """
    u = np.sort(pd.unique(pd.Series(dates)))
    n = len(u)
    start = int(n * min_train_frac)
    fold = (n - start) // n_folds
    if fold < 1 or start - gap < 1:
        raise ValueError("Te weinig dagen voor deze instellingen")
    for k in range(n_folds):
        lo = start + k * fold
        hi = n if k == n_folds - 1 else lo + fold
        yield u[: lo - gap], u[lo:hi]


def daily_rank_ic(df: pd.DataFrame, min_names: int = 10) -> pd.Series:
    """Spearman-correlatie tussen voorspelling en target, per dag over alle aandelen."""
    ics = {}
    for date, g in df.groupby("date"):
        if len(g) >= min_names:
            ics[date] = g["pred"].rank().corr(g["target"].rank())
    return pd.Series(ics).dropna()


def run_walk_forward(df, feature_cols, n_folds=5, min_train_frac=0.5, gap=6):
    """Train per fold op het verleden, voorspel de volgende periode. Geeft out-of-sample voorspellingen."""
    data = df.dropna(subset=["target"]).copy()
    oos = []
    backend = None
    for train_dates, test_dates in walk_forward_splits(
        data["date"], n_folds, min_train_frac, gap
    ):
        tr = data[data["date"].isin(train_dates)]
        te = data[data["date"].isin(test_dates)].copy()
        model, backend = make_model()
        model.fit(tr[feature_cols], tr["target"])
        te["pred"] = model.predict(te[feature_cols])
        oos.append(te[["date", "ticker", "pred", "target"]])
    return pd.concat(oos, ignore_index=True), backend


def summarize(oos: pd.DataFrame) -> dict:
    ic = daily_rank_ic(oos)
    q = oos.copy()
    q["bucket"] = q.groupby("date")["pred"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)
    )
    top = q[q["bucket"] == 4]["target"].mean()
    bottom = q[q["bucket"] == 0]["target"].mean()
    return {
        "dagen": int(ic.size),
        "gemiddelde_rank_IC": float(ic.mean()),
        "IC_std": float(ic.std()),
        "ICIR": float(ic.mean() / ic.std()) if ic.std() > 0 else float("nan"),
        "aandeel_dagen_IC>0": float((ic > 0).mean()),
        "top20%_minus_bottom20%_target": float(top - bottom),
    }


def load_prices() -> pd.DataFrame:
    import duckdb

    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM prices").df()
    con.close()
    return df


def main() -> None:
    prices = load_prices()
    df = build_features(prices, config.BENCHMARK, config.HORIZON, config.ENTRY_LAG)
    gap = config.HORIZON + config.ENTRY_LAG
    oos, backend = run_walk_forward(df, PRICE_FEATURES, gap=gap)
    print(f"Model: {backend}")
    print(f"Out-of-sample rijen: {len(oos)}")
    for k, v in summarize(oos).items():
        print(f"{k:>34}: {v:.4f}" if isinstance(v, float) else f"{k:>34}: {v}")
    print(
        "\nLet op: dit is vóór transactiekosten. Dagelijkse ICs overlappen (5-daagse targets), "
        "dus ICIR overschat de zekerheid. Een IC rond 0,00 tot 0,02 is bij alleen koersfeatures normaal."
    )


if __name__ == "__main__":
    main()
