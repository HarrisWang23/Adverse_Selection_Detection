# Toxic flow detection

Can the latest trade direction and order book predict a price move larger than half the spread over the next three snapshots?

This study adapts [Rudra2122/Toxic-flow-Detector](https://github.com/Rudra2122/Toxic-flow-Detector/tree/79a73e064bb5cd260247b59499b9b19dda140d59). It covers classification only. The upstream tree contains no license file. Check permission before republishing the adapted source or reference artifacts.

## Run locally

Use Python 3.11 or 3.12, Make and a C++17 compiler. From the repository root run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make collect
make
```

Skip collection if you have a compatible data/orderbook.csv. The upstream repository omits the raw snapshots. Collection subscribes to ten Binance spot symbols at 100 ms depth updates plus trade messages. It appends until one million rows and can be stopped with Ctrl-C. Use enough history for both classes in each test asset. Move the old CSV aside before starting a separate session.

## What counts as a positive?

Each depth update carries the most recently received trade for that symbol. Several snapshots may reuse one trade. Set d to +1 for an aggressive buy and -1 for a sell. A row is positive when

    d * (mid[t+3] - mid[t]) > spread[t] / 2

The horizon counts updates for one symbol. The collector uses local receipt time and does not match exchange timestamps. Gaps can stretch the horizon. This measures directional risk after observing a trade. It cannot establish that the next trader is informed or that a quote could have been withdrawn in time.

## Experiments

- `make dataset` compiles the C++ extractor and runs src/build_dataset.py. C++ adds relative spread, depth ratio, queue pressure and log trade size. Python creates lags, rolling features and labels.
- `make train` also fits the pooled XGBoost baseline. Rows are sorted by time across symbols, with the last 30% held out. The last three training rows per symbol are excluded to protect the label boundary.
- `make` also runs the experiments and draws the figures. See results/ for predictions, model, metrics and plots.

Both cross-asset studies train on BTC, ETH, SOL and BNB and evaluate AVAX, LINK and LTC against USDT. cross_asset.py uses all available periods. cross_asset_chrono.py and ablation.py use the first 70% of each training symbol and final 30% of each evaluation symbol. These are per-symbol splits and may overlap in calendar time.

The five ablations use a fixed score cutoff of 0.60 for precision, recall and F1. ROC AUC uses continuous scores. The ROC plot uses baseline predictions. The ablation chart uses the separate cross-asset experiment.

## Reproduction notes

The original charts and serialized model are in reference/ for comparison. They were produced upstream under different settings. The scripts never load that pickle. Avoid deserializing untrusted files. Local runs write only to data/, results/ and the compiler output path.

This version removes trading simulation and threshold selection by trading performance, retains timestamps, excludes rows with no known trade direction and writes C++ doubles at 17-digit precision to preserve small price moves. These changes and fresh data can change the scores.
