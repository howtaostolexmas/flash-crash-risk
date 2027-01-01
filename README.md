# Intraday Liquidity & Flash Crash Risk

**Can the order book warn you before a flash crash?**
I tested this on four years of Binance futures data for bitcoin and ether. Each coin has 4 million order book snapshots and 2 million one-minute candles. I also used every bitcoin trade around two crashes.

![The order book during the crash of 17 August 2023](results/crash_2023.png)

It could not. The book tells you **how far** the price will fall if heavy selling arrives. It does not tell you **whether** the selling is coming.

## Results

| Question | Answer |
|---|---|
| Does the order book improve a forecast of a 1% drop in the next 10 minutes? | **No.** Skill changes by +0.17 points on bitcoin (-0.12 to 0.50) and +0.17 on ether (-0.03 to 0.40) |
| Can such drops be forecast at all? | **Partly.** Recent volatility and volume cut the error by 26% on bitcoin and 23% on ether. Still, only 24% of bitcoin drops got any warning |
| Does depth matter once selling starts? | **Yes.** In the busiest 1% of minutes, half the usual depth means a move about 1.7 times as large |
| Did selling alone cause the crashes? | **No.** At normal depth it explains about a third of the fall, both in 2023 and in 2025 |
| Do jumps trigger more jumps? | **Hardly**, once volatility is accounted for. About 3% of jumps set off another within minutes |

Brackets show 95% intervals. Models were trained on 2023 and 2024 and tested once on 2025 and 2026, following a [plan](ANALYSIS_PLAN.md) written beforehand.

## The data was wrong on the day it mattered most

On 10 October 2025 bitcoin fell 12% in under an hour. Binance's depth file for that evening says only **$2 million** of buy orders stood within 1% of the price, down from $263 million the day before. That would be a 99% collapse.

It is not real. The file kept a dead 17.65 BTC order at about $121,000 while bitcoin traded near $114,000. The average price of the "nearby" orders gives it away: it lies far above the market.

I check every snapshot this way. It removes 3% of bitcoin snapshots and 5% of ether snapshots, including 41 and 76 nearly complete days. The depth figures for August 2023 pass the check, so that collapse, from $232 million to $16 million in six minutes, is genuine.

## Forecasting drops

![Forecast skill with and without the order book](results/forecast.png)

The first three rows simulate thousands of price paths for every minute. They share one volatility forecast and differ only in how jumps arrive. Allowing jumps helps clearly. Letting jumps trigger each other (Hawkes) adds almost nothing on bitcoin and a little on ether.

The next rows are regressions. Adding depth, imbalance and order flow to price and volume changes nothing, and boosted trees find nothing the regressions missed.

As an alarm, the full model is weak. Tuned to sound in 1% of training minutes, it sounded before or during only 24% of the 442 bitcoin episodes in the test years, and 13% of its alarms were followed by a drop.

![Tail of one-minute falls against three models](results/tails.png)

The classic jump-diffusion models, Merton and Kou, fit ordinary jumps well but underestimate the extreme ones. Falls of 12 times normal volatility happen about 200 times as often as Kou expects. The simulations therefore draw jumps from real ones.

## What the order book is good for

![Price impact in normal times and in two crashes](results/impact.png)

Net selling divided by depth, raised to the power 0.75, explains 43% of one-minute bitcoin price moves in years the rule had not seen. Applied to the crashes, the same rule expects falls of 3% and 4%. The price fell 10% and 12%. The rest is the book thinning out, along with anything else this simple rule leaves out.

Trading costs in the 2023 crash, against the same half hour on the three days before:

| | Normal | Crash |
|---|---:|---:|
| Quoted spread, time-weighted | 0.03 bp | 0.42 bp |
| Spread actually paid, dollar-weighted | 0.33 bp | 13.3 bp |
| Typical size at the best price | $569,000 | $77,000 |

The quoted spread misses most of the damage, because orders had to go far past the best price.

## A famous crash indicator that fails its placebo

![Hawkes branching ratio against a placebo](results/hawkes.png)

A Hawkes model estimates the share of orders triggered by earlier orders. During a crash it approaches 1, which is often read as a market feeding on itself.

I ran it on a placebo: the same number of orders in every 10 seconds, but at random times within them. It scored **just as high**. The estimate mostly reflects trading speeding up.

After removing the changing pace, the placebo drops to zero and a real effect remains. In October 2025 the share rose from a typical 0.32 to 0.81, above anything in the three days before. In August 2023 it rose from 0.11 to 0.59, but calmer days had also reached that level at times.

## Stress test

![Simulated forced sales at three depth levels](results/stress.png)

The simulator lets a sale move the price, and lets depth, volatility and order flow react. Selling $360 million in five minutes costs about 1.7% at normal depth and 4.5% at 30% of normal depth, with a 1-in-100 case of 11%.

Started from real market conditions in 2025 and 2026, it is too pessimistic: it produces 1% drops 1.9 times as often as bitcoin really had them, and 1.4 times as often for ether. Treat the results as cautious estimates.

## Limitations

- **One exchange, two coins, perpetual futures only.** Stocks have circuit breakers and market-maker duties, so results may differ.
- **Depth arrives every 30 seconds and in 1% steps.** A faster or finer book could hold a signal that these files cannot show.
- **Broken snapshots cluster in stress.** The quality check costs 3% of the bitcoin drop minutes and 16% of the ether ones.
- **Two crashes are two stories, not a sample.** The crash studies were exploratory and not part of the plan. Quote data ends in early 2024, so spreads exist only for 2023.
- **The Hawkes fits are imperfect.** They describe order timing much better than a constant rate, but still miss some of it.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run flashrisk live            # spread, depth, selling cost and crash risk right now
uv run pytest
```

`flashrisk live` uses Binance's public API and needs no account. Example:

```
BTCUSDT  2027-01-01 19:59 UTC  mid 49,084.45
  spread              0.020 bp
  book within  25 bp   $21.8M bid, $25.2M ask (imbalance -0.07)
  sell $1M at once    0.79 bp
  sell $5M at once    3.67 bp
  sell $10M at once    6.74 bp
  chance of a 1% drop within 10 minutes: 0.031%
  chance of a 2% drop within 10 minutes: 0.001%
```

To rebuild everything:

```sh
uv run python scripts/download.py          # about 2.5 GB, checked against Binance's checksums
uv run python scripts/build.py             # clean minute tables and the data quality report
uv run python scripts/study_forecast.py    # the planned forecast study, the slowest step
uv run python scripts/study_crashes.py     # two crashes, second by second
uv run python scripts/study_stress.py      # price impact and the stress test
uv run python scripts/figures.py
```

| Module | What it does |
|---|---|
| [`data.py`](src/flashrisk/data.py) | Reads the raw files and rejects broken snapshots |
| [`measures.py`](src/flashrisk/measures.py) | Spreads, imbalance, order flow, cost of selling through the book |
| [`hawkes.py`](src/flashrisk/hawkes.py) | Hawkes process: fitting, simulation, residual checks |
| [`jumps.py`](src/flashrisk/jumps.py) | Volatility forecast, jump detection, Merton and Kou models |
| [`crash.py`](src/flashrisk/crash.py) | Chance of a drop, by simulating every minute |
| [`stress.py`](src/flashrisk/stress.py) | Price impact rule and the forced-sale simulator |
| [`forecast.py`](src/flashrisk/forecast.py) | Model inputs, scores and intervals |

Data: [Binance public archive](https://data.binance.vision). Raw files are not included. This is a research project, not investment advice.
