import numpy as np
import pandas as pd
import pytest

from flashrisk.measures import (
    imbalance,
    market_orders,
    order_flow_imbalance,
    quote_bars,
    sweep_cost_bp,
    trade_bars,
    trade_costs,
)  # fmt: skip

QUOTES = pd.DataFrame(
    {"ms": [500, 1500, 1600, 3700], "bid": [99.0, 99, 98, 98], "bid_qty": [1.0, 2, 3, 3],
     "ask": [101.0, 101, 101, 100], "ask_qty": [1.0, 1, 1, 1]}
)  # fmt: skip


def test_imbalance():
    assert imbalance(3, 1) == 0.5 and imbalance(0, 1) == -1


def test_quote_bars_weight_by_time():
    b = quote_bars(QUOTES)
    assert len(b) == 4
    # 0.6 s at 2 wide on 100, then 0.4 s at 3 wide on 99.5
    assert b.spread_bp.iloc[1] == pytest.approx(0.6 * 200 + 0.4 * 3 / 99.5 * 1e4)
    assert b.obi.iloc[1] == pytest.approx(0.1 / 3 + 0.4 * 0.5)
    assert b.mid.tolist() == [100, 99.5, 99.5, 99]
    assert b.spread_bp.iloc[2] == pytest.approx(3 / 99.5 * 1e4)  # quote carried over


def test_order_flow_imbalance_signs():
    # bid grows by 1; bid level of 2 disappears; ask improves to 100 with size 1
    ofi = order_flow_imbalance(QUOTES.bid, QUOTES.bid_qty, QUOTES.ask, QUOTES.ask_qty)
    assert ofi.tolist() == [0, 1, -2, -1]


def test_trade_costs_add_up_and_use_the_earlier_quote():
    trades = pd.DataFrame(
        {"ms": [1500, 1700], "price": [101.0, 98.0], "qty": [1.0, 1], "side": [1, -1]}
    )
    c = trade_costs(trades, QUOTES, horizon_ms=1000)
    assert c.effective.iloc[0] == pytest.approx(200)  # mid 100 from the 500 ms quote
    np.testing.assert_allclose(c.effective, c.realised + c.impact)
    assert c.impact.iloc[0] == pytest.approx(-100)  # bought, then mid fell to 99.5


def test_sweep_cost():
    cost = sweep_cost_bp(np.array([50.0, 100, 150, 1000]), 100.0, 200.0, 500.0)
    np.testing.assert_allclose(cost[:3], [25, 50, (100 * 50 + 50 * 125) / 150])
    assert np.isnan(cost[3])


def test_trade_bars_bounce_and_gaps():
    trades = pd.DataFrame(
        {
            "ms": [100, 200, 2100],
            "price": [101.0, 99.0, 100.0],
            "qty": [1.0, 2, 1],
            "side": [1, -1, 1],
        }
    )
    b = trade_bars(trades)
    assert b.signed.tolist() == [101 - 198, 0, 100]
    assert b.price.tolist() == [99, 99, 100]
    assert b.bounce_bp.iloc[0] == pytest.approx(2 / 99 * 1e4)


def test_market_orders_merge_fills_of_one_order():
    trades = pd.DataFrame({"ms": [5, 5, 5, 9], "side": [1, 1, -1, -1]})
    t, d = market_orders(trades)
    assert len(t) == 3 and np.all(np.diff(t) > 0)
    assert np.floor(t * 1000).tolist() == [5, 5, 9] and sorted(d.tolist()) == [0, 0, 1]
