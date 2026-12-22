PYTHON ?= python3
export MPLBACKEND = Agg
.PHONY: collect dataset train evaluate all
all: evaluate
collect:
	$(PYTHON) src/collect_data.py
cpp/feature_extractor: cpp/feature_extractor.cpp
	$(CXX) -O2 -std=c++17 $< -o $@
dataset: cpp/feature_extractor
	mkdir -p results
	./cpp/feature_extractor
	$(PYTHON) src/build_dataset.py
train: dataset
	$(PYTHON) src/train_baseline.py
evaluate: train
	$(PYTHON) experiments/cross_asset.py
	$(PYTHON) experiments/cross_asset_chrono.py
	$(PYTHON) experiments/ablation.py
	$(PYTHON) experiments/plot.py
