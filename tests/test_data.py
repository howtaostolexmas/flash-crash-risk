import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from flashrisk.data import depth_panel, flag_bad_depth, load_candles, load_depth_day, load_trades
from flashrisk.download import months


def write_zip(path, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", text)
    return path


def candle(minute, close, buy=6.0, quote=10.0):
    return f"{minute * 60000},100,101,99,{close},1,{minute * 60000 + 59999},{quote},5,1,{buy},0\n"


def depth_rows(time, mid, bid_price=None):
    """Liquidity of 10 coins per band, resting in the middle of each band by default."""
    rows = []
    for pct in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
        base = 10 * abs(pct)
        price = bid_price if bid_price and pct < 0 else mid * (1 + pct / 200)
        rows.append(f"{time},{pct},{base},{base * price}\n")
    return "".join(rows)


def test_candles_are_labelled_by_the_end_of_the_minute(tmp_path):
    f = write_zip(tmp_path / "a.zip", candle(0, 100) + candle(1, 101) + candle(3, 102))
    c = load_candles([f])
    assert list(c.index) == list(pd.date_range("1970-01-01 00:01", periods=4, freq="1min"))
    assert c.close.iloc[0] == 100 and np.isnan(c.close.iloc[2])
    assert c.flow.iloc[0] == pytest.approx(2.0)  # 6 bought, 4 sold


@pytest.mark.parametrize("header", ["", "open_time,o,h,l,c,v,ct,q,n,tb,tq,i\n"])
def test_header_is_optional(tmp_path, header):
    f = write_zip(tmp_path / "a.zip", header + candle(0, 100))
    assert len(load_candles([f])) == 1


def test_trade_side_is_the_aggressor(tmp_path):
    text = "1,100,1,1,1,1000,true\n2,100,1,2,2,1001,false\n"
    assert load_trades(write_zip(tmp_path / "t.zip", text)).side.tolist() == [-1, 1]


def test_depth_with_a_dead_order_above_the_market_is_flagged(tmp_path):
    text = "timestamp,percentage,depth,notional\n"
    text += depth_rows("2025-10-10 00:00:10", 100)
    text += depth_rows("2025-10-10 00:00:40", 100, bid_price=106)
    d = load_depth_day(write_zip(tmp_path / "d.zip", text))
    bad = flag_bad_depth(d, np.array([99.9, 99.9]), np.array([100.1, 100.1]))
    assert bad.tolist() == [False, True]


def test_depth_panel_never_looks_ahead_and_expires(tmp_path):
    text = "timestamp,percentage,depth,notional\n" + depth_rows("2025-10-10 00:01:30", 100)
    d = load_depth_day(write_zip(tmp_path / "d.zip", text))
    index = pd.date_range("2025-10-10 00:01", periods=6, freq="1min", unit="ns")
    candles = pd.DataFrame({"low": 99.9, "high": 100.1}, index)
    got = depth_panel(d, candles).b1.notna().tolist()
    assert got == [False, True, True, True, False, False]


def test_months():
    assert months(date(2022, 11, 5), date(2023, 2, 1)) == [
        "2022-11",
        "2022-12",
        "2023-01",
        "2023-02",
    ]
