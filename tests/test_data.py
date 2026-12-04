import numpy as np
import pytest

from hybrid_trader.data import (
    DataValidationError,
    load_prices,
    make_synthetic_prices,
    validate_prices,
)


def test_synthetic_is_seeded_and_valid():
    a, b = make_synthetic_prices(400, seed=1), make_synthetic_prices(400, seed=1)
    assert a.equals(b)
    assert not a.equals(make_synthetic_prices(400, seed=2))
    validate_prices(a)
    assert (a["high"] >= a[["open", "close"]].max(axis=1)).all()


def test_validation_catches_bad_data(prices):
    bad = prices.copy()
    bad.iloc[10, bad.columns.get_loc("close")] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        validate_prices(bad)
    with pytest.raises(DataValidationError, match="sorted"):
        validate_prices(prices.iloc[::-1])
    with pytest.raises(DataValidationError, match="rows"):
        validate_prices(prices.iloc[:10], min_rows=50)
    neg = prices.copy()
    neg.iloc[5, neg.columns.get_loc("low")] = -1
    with pytest.raises(DataValidationError, match="non-positive"):
        validate_prices(neg)


def test_load_prices_synthetic(smoke_cfg):
    df = load_prices(smoke_cfg)
    assert len(df) == smoke_cfg.data.synthetic.n_days
