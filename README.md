# Adverse Selection Detection in Limited Order Books

This project studies whether order book snapshots and recent trades can help identify short-term adverse selection risk on Binance spot markets. We train an XGBoost classifier and test how well it generalizes to assets excluded from training.

The main question is how much information the best bid and ask add beyond the spread and aggregate order book imbalance. To investigate this, we compare five feature sets, starting with the spread alone and gradually adding depth, trade and price signals.

## Data and labeling

Each observation represents a depth update paired with the most recent trade received for that symbol. The model uses the trade direction already available at the time of the snapshot. Several snapshots may share the same trade.

We label a snapshot as positive when the midpoint moves in the direction of the latest aggressive trade by more than half the current spread over the next three updates.

```python
# side = +1 for an aggressive buy, -1 for an aggressive sell
move = side * (future_mid - mid)
toxic = int(move > spread / 2)
```

For example, with a bid of $99.99 and an ask of $100.01, the midpoint is $100.00. After an aggressive buy, the midpoint must exceed $100.01 three updates later for the label to be positive. A move to exactly $100.01 falls short of that condition.

The horizon is measured in updates for the same symbol, so elapsed time can vary. This label is a proxy for adverse price movement from a liquidity provider's perspective. It does not establish whether the trader had private information.

## Research workflow

1. [Collect snapshots](src/collect_data.py). The collector subscribes to Binance's top 20 levels at 100 ms and a separate trade stream. Each depth update gets a local UTC timestamp and the last trade received for that symbol.
2. [Extract four features](cpp/feature_extractor.cpp). C++ reads the CSV and adds relative spread, the five-level depth ratio, the best-queue size ratio and log trade size.
3. [Build the dataset](src/build_dataset.py). Python groups snapshots by symbol, calculates the label, and adds lagged and rolling features.
4. [Train the baseline](src/train_baseline.py). XGBoost trains on the earlier 70% of the pooled timeline. The last three training rows per symbol are excluded so their labels don't reach into the holdout.

## Cross-asset evaluation

The collector tracks ten pairs. The cross-asset experiments use seven of them, all quoted in USDT.

| Training | Held out |
| --- | --- |
| BTC, ETH, SOL, BNB | AVAX, LINK, LTC |

- [Cross-asset test](experiments/cross_asset.py) uses all available dates for each group.
- [Chronological cross-asset test](experiments/cross_asset_chrono.py) uses the first 70% of each training symbol and the final 30% of each held-out symbol. These dates can overlap if the recordings cover different periods.
- [Feature ablation](experiments/ablation.py) uses the same split rule and compares five feature sets. Precision, recall and F1 use a fixed score cutoff of 0.60. ROC AUC uses the full range of scores.

## Results

The scores and figures below come from the [original study](https://github.com/Rudra2122/Toxic-flow-Detector/tree/79a73e064bb5cd260247b59499b9b19dda140d59). The original recordings were unavailable, so these results have not been independently reproduced.

### Feature ablation

| Model | Inputs | Features | ROC AUC |
| --- | --- | ---: | ---: |
| A | Spread | 1 | 0.500 |
| B | A + five-level imbalance | 2 | 0.530 |
| C | B + microprice deviation | 3 | 0.835 |
| D | C + depth, trade data, lags and rolling statistics | 24 | 0.885 |
| E | D + changes in spread and imbalance, queue pressure and rolling volatility | 28 | 0.887 |

![ROC AUC for five feature sets](reference/ablation_auc.png)

Adding microprice deviation raised ROC AUC from 0.530 to 0.835, the largest gain in the comparison. One possible explanation is that the two measures capture pressure at different depths. Imbalance aggregates the first five levels, while microprice weights the best quotes by the quantities available at those quotes.

The last four features raised ROC AUC by just 0.002. Repeating the comparison across trading days would help determine whether that small gain persists.

### ROC curve and feature importance

The original study reported **0.809 ROC AUC on 50,781 held-out observations** in a separate evaluation. The table above provides the relevant comparison across feature sets.

![ROC curve for the separate evaluation](reference/roc_curve.png)

![XGBoost feature importance](reference/feature_importance.png)

Spread ranked first in feature importance, yet the spread-only model achieved an AUC of 0.500. The label definition helps explain why these results can coexist. Spread determines how far the midpoint must move to trigger a positive label, even if it provides little information about the direction of that move.

## Run it locally

The project requires Python 3.11 or 3.12, Make and a C++17 compiler. From the project root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make collect
make
```

Skip `make collect` if you already have a compatible `data/orderbook.csv`. The collector appends until it reaches one million rows. Keep separate sessions in separate files to avoid calculating labels across long gaps.

| Command | What it runs |
| --- | --- |
| `make collect` | Live collection only |
| `make dataset` | Compile the extractor if needed, then build the dataset |
| `make train` | Build the dataset and fit the baseline |
| `make` | Run the full offline workflow, including the two cross-asset tests, ablations and plots |

Start with `results/ablation_study.csv` for the five-model comparison. For a closer look at individual predictions, open `results/predictions.csv`. The [plotting script](experiments/plot.py) draws the local ROC curve from those baseline predictions.

## Source and implementation notes

Adapted from [Rudra2122/Toxic-flow-Detector](https://github.com/Rudra2122/Toxic-flow-Detector). This version retains timestamps, records C++ output at higher precision, excludes snapshots with unknown trade direction and fixes the classification cutoff for the ablation study.

The original figures and model are stored in `reference/`. Local runs write to `results/` and train a new model.
