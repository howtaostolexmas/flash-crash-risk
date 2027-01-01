# Analysis plan

Written on 2 January 2027, before any model was scored on the test years. What I had
already seen when writing this: the number of sharp drops per year, and the price path
and raw depth file of 10 October 2025. Anything changed later is listed at the bottom.

## Question

Does the state of the order book tell you anything about the risk of a sharp drop in the
next few minutes that recent volatility does not already tell you?

## Data

- BTCUSDT perpetual futures on Binance, 1 January 2023 to 30 November 2026.
- One-minute candles, and depth snapshots roughly every 30 seconds.
- ETHUSDT is the replication. The same code runs on it with no changes, and its results are
  reported whatever they are.
- Tick data for 14 to 18 August 2023 (quotes and trades) and 6 to 11 October 2025 (trades).

## Target

At the end of each minute: does the price trade **1% or more below the current close
within the next 10 minutes**? Also reported for 2%.

## Split

Train on 2023 and 2024. Test on 2025 and 2026. Every fitted number, including seasonal
patterns, volatility weights, jump sizes and scaling, comes from the training years only.
The models are fitted once and not refitted.

## Models

Simulation models, which share the same volatility and differ only in their shocks:

1. **Gaussian**: no jumps.
2. **Poisson jumps**: jumps arrive at a constant rate (Merton's idea).
3. **Hawkes jumps**: each jump raises the chance of more.

Logistic regressions, each adding a group of inputs to the one before:

- A. price and volume history: volatility over 5 minutes to 1 day, time of day, recent
  high-low ranges, recent returns, traded volume
- B. A + jump intensity from the Hawkes model, down and up
- C. B + order book: depth within 1% and 5% relative to its own past week, imbalance,
  change in depth over 10 minutes, order flow and volume relative to depth

Volume and returns sit in A on purpose, to make the order book beat a strong opponent.

Gradient boosting on the inputs of A and C checks whether a straight-line model is hiding
something.

## Scores

- **Main score:** log loss, as a skill score against always forecasting the training base
  rate.
- Also average precision, ROC AUC and a calibration table.
- **Main comparison:** C against B on log loss. Sharp drops cluster, so 95% intervals come
  from resampling whole weeks 2,000 times.

## Quality rules, fixed in advance

- A depth snapshot is dropped when the average price of the liquidity "within 1%" falls
  outside that band, given the prices traded in that minute.
- A minute is scored only if a good snapshot from the last 3 minutes exists. All models are
  scored on the same minutes. The share of sharp drops lost to this rule is reported,
  because books break most often during crashes.

## Rehearsal

The code was debugged by training on 2023 and scoring 2024, both inside the training
years. In that rehearsal the order book inputs did not help: C scored worse than B, and no
single order book input beat A on its own by a clear margin. I kept the inputs as planned
instead of picking the ones that looked best.

## Changes after this was written

- The forecast study ran once on the test years, exactly as planned.
- The two crash studies, the price impact rule and the stress simulator were not part of
  this plan. They describe what happened and were adjusted while I looked at the data. Two
  adjustments matter. Buy and sell orders were pooled in the order-level Hawkes model,
  because with two separate streams the placebo did not go to zero. Depth was split into
  its usual level and the gap to it, to see which of the two drives price impact.
