# RTS IV Surface Forecast

ML pipeline for one-day-ahead forecasts of the RTS index implied volatility surface.

## Target

For each observed option contract (matched by SECID - fixed strike, type, and
expiry) on date `t`, predict the *forward* one-day change
`Δ ln IV_{t→t+1} = ln IV_{t+1}(K, expiry) − ln IV_t(K, expiry)`.
SECID matching keeps the target free of surface-interpolation noise, while a
yesterday-surface interpolant `ln IV_{t-1}^{interp}(m, τ)` enters as a
*feature* (Track B in the design notes).

## Data

- **MOEX ISS** (public, no token): option chain + futures OHLC for the RTS underlying (RI futures).
- **ALGOPACK** (Bearer token): super-candle / order-flow predictors for the futures.
- IV is computed locally via Black-76 from option mid prices and futures settlement price.

## Layout

```
config.py        @dataclass Config - paths, grid, features, monotonicity, CV
data_loader.py   ISS + ALGOPACK clients, parquet cache
black76.py       Black-76 pricing and IV inversion
surface.py       Per-day surface interpolation (used for lag feature)
features.py      RV, lagged-IV, calendar, term-structure features
model.py         CatBoost + TimeSeriesSplit + monotone constraints
pipeline.py      End-to-end fit/transform/predict
evaluate.py      Bucketed RMSE, baselines, no-arb diagnostics
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env # then paste ALGOPACK_TOKEN
```

## Branch policy

All work lands on `feature/rts-iv-forecast`. Create sub-branches off it for review.