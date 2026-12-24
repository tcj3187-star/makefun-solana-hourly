# Hourly Solana Trading Bot

Paper-trading strategy for hourly SOL/USDT bars (long / cash only, no real
funds). `main.py` (Python 3, standard library only) reads
`/input/bars.json` — an array of bars with `t/o/h/l/c/v` fields — and writes
`/output/trades.json` as `{"trades": [{"bar", "side", "fraction"}, ...]}`,
where `fraction` is the target long position size (0–1). At most 200 trades,
in ascending bar order. Local fallbacks (`input/bars.json`,
`output/trades.json`, or explicit argv paths) are used only when the primary
paths are absent.

## Strategy

A smooth trend/momentum system designed to be robust rather than fitted:

- **Multi-horizon momentum** — 1d / 3d / 1w log returns, sqrt-time
  normalised and volatility-scaled, blended with a 24h/96h EMA trend filter.
  No single lookback or threshold decides anything; scores pass through
  `tanh`, so small data perturbations move the output only slightly.
- **Chop filter** — an efficiency ratio (|net move| / path length over 3d)
  shrinks exposure in directionless markets where trend following only pays
  fees.
- **Volatility-aware sizing** — exposure scales down when realised hourly
  volatility exceeds ~1.0%, targeting roughly constant risk.
- **Drawdown protection** — an 8% fall from the trailing 3-day high while
  long forces an exit plus a 24-bar re-entry cooldown.
- **Low turnover** — targets are rounded to a quarter grid with entry/exit
  hysteresis (enter only at ≥0.5 size with the EMA trend up; adjust only on
  ≥0.5 changes), and trades are at least 12 bars apart, keeping fee and
  slippage drag small.

Signals at bar *i* use only bars up to and including *i*. Edge cases (empty
or short input, missing/invalid fields) produce an empty trade list rather
than an error; invalid closes mid-series carry the last good value forward,
and invalid leading bars are backfilled with the first valid close so they
cannot poison the EMA/momentum signal.

## Run

```sh
python3 main.py            # /input/bars.json -> /output/trades.json
python3 main.py in.json out.json   # explicit paths, for local testing
```

Original work, MIT licensed (see `LICENSE`).
