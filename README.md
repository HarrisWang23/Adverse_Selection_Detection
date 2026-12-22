# Adverse Selection Detection in Limit Order Books

Someone just bought at the ask. If you were the one selling, how worried should you be about the price moving up over the next few book updates?(That is a question about adverse selection)

That's the question behind this project. It uses Binance spot data and XGBoost to flag snapshots where the next price move could wipe out more than half the spread. The interesting part is how much you can learn from just three features.

## What counts as toxic?

Say the best bid is $99.99 and the best ask is $100.01. The midpoint is $100.00, and half the spread is one cent. The latest trade was an aggressive buy.

| Midpoint three updates later | Label | Why |
| --- | --- | --- |
| $100.005 | 0 | The move is only half a cent. |
| $100.010 | 0 | The move exactly matches half the spread. |
| $100.020 | 1 | The move exceeds half the spread. |

For an aggressive sell, flip the direction. In code, the rule is

```python
# side = +1 for an aggressive buy, -1 for an aggressive sell
move = side * (future_mid - mid)
toxic = int(move > spread / 2)
```

Here, `future_mid` is the midpoint three snapshots ahead for the same symbol. The elapsed time varies.

One detail matters a lot. **The latest trade is already visible when the model scores a snapshot.** Several snapshots can share that trade. The label measures short-term adverse price movement and tells us nothing conclusive about what the trader knew.

## What did the model pick up?

The figures and scores below come from the [original Toxic Flow Detector study](https://github.com/Rudra2122/Toxic-flow-Detector/tree/79a73e064bb5cd260247b59499b9b19dda140d59). The raw recordings weren't published, so these are reference results. Your own runs write to `results/` and leave `reference/` untouched.

### How much does each feature group add?

| Model | Inputs | Features | ROC AUC |
| --- | --- | ---: | ---: |
| A | Spread | 1 | 0.500 |
| B | A + five-level imbalance | 2 | 0.530 |
| C | B + microprice deviation | 3 | 0.835 |
| D | C + depth, trade data, lags and rolling statistics | 24 | 0.885 |
| E | D + changes in spread and imbalance, queue pressure and rolling volatility | 28 | 0.887 |

![ROC AUC for five feature sets](reference/ablation_auc.png)

The biggest jump comes from adding microprice deviation. Why would that help if the model already sees imbalance? The two features look at different parts of the book. Imbalance pools the first five levels. Microprice uses just the best bid and ask, so it can pick up pressure right where the next trade might happen.

Going from 24 to 28 features adds only 0.002 AUC. I'd want to repeat that comparison across several days before drawing much from it.

### ROC curve and feature importance

The original study also reports **0.809 ROC AUC on 50,781 held-out rows**. That score comes from a separate evaluation. Compare A through E within the table above.

![Reference ROC curve with AUC of 0.809](reference/roc_curve.png)

![Reference XGBoost feature importance](reference/feature_importance.png)

Spread ranks high in the fitted model, yet it scores 0.500 on its own. There's a useful clue in the label itself. Spread sets the threshold a price move has to clear, so it can help interpret other signals even when it says little about direction by itself.

## From market data to model inputs

1. [Collect snapshots](src/collect_data.py). The collector subscribes to Binance's top 20 levels at 100 ms and a separate trade stream. Each depth update gets a local UTC timestamp and the last trade received for that symbol.
2. [Extract four features](cpp/feature_extractor.cpp). C++ reads the CSV and adds relative spread, the five-level depth ratio, the best-queue size ratio and log trade size.
3. [Build the dataset](src/build_dataset.py). Python groups snapshots by symbol, calculates the label, and adds lagged and rolling features.
4. [Train the baseline](src/train_baseline.py). XGBoost trains on the earlier 70% of the pooled timeline. The last three training rows per symbol are excluded so their labels don't reach into the holdout.

## How well does it travel across assets?

The collector tracks ten pairs. The cross-asset experiments use seven of them, all quoted in USDT.

| Training | Held out |
| --- | --- |
| BTC, ETH, SOL, BNB | AVAX, LINK, LTC |

- [Cross-asset test](experiments/cross_asset.py) uses all available dates for each group.
- [Chronological cross-asset test](experiments/cross_asset_chrono.py) uses the first 70% of each training symbol and the final 30% of each held-out symbol. These dates can overlap if the recordings cover different periods.
- [Feature ablation](experiments/ablation.py) uses the same split rule and compares five feature sets. Precision, recall and F1 use a fixed score cutoff of 0.60. ROC AUC uses the full range of scores.

## Run it locally

You'll need Python 3.11 or 3.12, Make and a C++17 compiler. From the project root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make collect
make
```

Already have a compatible `data/orderbook.csv`? Skip `make collect`. The collector appends until it reaches one million rows. Keep separate sessions in separate files to avoid calculating labels across long gaps.

| Command | What it runs |
| --- | --- |
| `make collect` | Live collection only |
| `make dataset` | Compile the extractor if needed, then build the dataset |
| `make train` | Build the dataset and fit the baseline |
| `make` | Run the full offline workflow, including the two cross-asset tests, ablations and plots |

Start with `results/ablation_study.csv` for the five-model comparison. For a closer look at individual predictions, open `results/predictions.csv`. The [plotting script](experiments/plot.py) draws the local ROC curve from those baseline predictions.

## About this version

Adapted from [Rudra2122/Toxic-flow-Detector](https://github.com/Rudra2122/Toxic-flow-Detector). This version keeps the focus on classification. It retains timestamps in the dataset and increases numeric precision in the C++ output, skips snapshots with unknown trade direction and uses a fixed classification cutoff in the ablation study. The original saved model is included for reference only. None of the scripts load it.
