"""Look-ahead and leakage tests: the most important tests in the project."""

import numpy as np
import pandas as pd
import pytest

from hybrid_trader.config import FeatureConfig, SplitConfig
from hybrid_trader.features import (
    FeatureScaler,
    build_feature_table,
    compute_features,
    expanding_folds,
    make_labels,
    make_splits,
)


def test_features_do_not_look_ahead(prices):
    """Changing prices after row t must not change any feature at rows <= t."""
    cfg = FeatureConfig()
    cut = 400
    base = compute_features(prices, cfg)
    shocked = prices.copy()
    shocked.iloc[cut + 1 :, :4] *= 1.5  # big future shock to OHLC
    shocked.iloc[cut + 1 :, 4] *= 3.0  # and volume
    after = compute_features(shocked, cfg)
    pd.testing.assert_frame_equal(base.iloc[: cut + 1], after.iloc[: cut + 1])
    assert not base.iloc[cut + 1 :].equals(after.iloc[cut + 1 :])  # sanity: shock is visible


def test_labels_use_future_and_are_nan_at_tail(prices):
    y = make_labels(prices["close"], horizon=5)
    assert y.iloc[-5:].isna().all() and y.iloc[:-5].notna().all()
    expected = float(prices["close"].iloc[15] > prices["close"].iloc[10])
    assert y.iloc[10] == expected


def test_feature_table_has_no_nans(prices):
    table = build_feature_table(prices, FeatureConfig(), horizon=5)
    assert not table.features.isna().any().any()
    assert table.prices.index.equals(table.features.index)
    assert len(table.features) == len(prices) - (FeatureConfig().sma_slow - 1)


def test_splits_are_chronological_with_embargo():
    idx = pd.bdate_range("2015-01-01", periods=1000)
    s = make_splits(idx, SplitConfig(train_frac=0.6, val_frac=0.2, embargo_days=5), horizon=5)
    assert s.train == (0, 600) and s.val == (605, 800) and s.test == (805, 1000)
    assert s.ml_rows("train")[-1] == 594  # last 5 labels purged (they peek into val)


def test_date_splits():
    idx = pd.bdate_range("2015-01-01", "2020-12-31")
    cfg = SplitConfig(train_end="2018-12-31", val_end="2019-12-31", embargo_days=0)
    s = make_splits(idx, cfg, horizon=1)
    assert idx[s.train[1] - 1] <= pd.Timestamp("2018-12-31") < idx[s.val[0]]
    assert idx[s.val[1] - 1] <= pd.Timestamp("2019-12-31") < idx[s.test[0]]


def test_expanding_folds_never_train_on_future():
    rows = np.arange(100)
    for fit, pred in expanding_folds(rows, n_folds=4, purge=3):
        assert fit.max() + 3 < pred.min()


def test_scaler_uses_train_statistics_only(prices):
    feats = build_feature_table(prices, FeatureConfig(), horizon=5).features
    train, rest = feats.iloc[:200], feats.iloc[200:] * 10 + 3
    scaler = FeatureScaler(clip=1e9).fit(train)
    z_train = scaler.transform(train)
    np.testing.assert_allclose(z_train.mean().to_numpy(), 0, atol=1e-9)
    scaler2 = FeatureScaler(clip=1e9).fit(train)
    pd.testing.assert_frame_equal(scaler.transform(rest), scaler2.transform(rest))
    with pytest.raises(ValueError):
        scaler.transform(feats[feats.columns[::-1]])
