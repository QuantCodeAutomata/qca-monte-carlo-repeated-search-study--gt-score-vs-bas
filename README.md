# GT-Score vs Baseline Objectives: Monte Carlo & Walk-Forward Study

This repository implements a comprehensive empirical study comparing the GT-Score (Golden-Ticket Score) optimization objective against baseline objectives (Sharpe, Sortino, Simple) for trading strategy parameter optimization.

## Overview

The study reproduces two key experiments:
1. **Monte Carlo Repeated-Search (Exp_1)**: 9,000 optimization trials across 50 S&P 500 stocks, 3 strategies, 4 objectives, and 15 random seeds
2. **Walk-Forward Validation (Exp_2)**: 9 sequential time-based splits to assess generalization across market regimes

### Key Research Questions

- Does GT-Score reduce overfitting compared to traditional objectives?
- What is the trade-off between generalization and raw out-of-sample returns?
- Is GT-Score's advantage stable across different market regimes?

## Repository Structure

```
├── data/
│   ├── ticker_list.py          # Top 50 S&P 500 tickers
│   ├── data_loader.py           # yFinance data download & caching
│   └── cache/                   # Cached OHLCV data (auto-created)
├── strategies/
│   ├── rsi_strategy.py          # RSI with optimizable thresholds
│   ├── macd_strategy.py         # MACD with optimizable periods
│   └── bollinger_strategy.py    # Bollinger Bands
├── src/
│   ├── objective_functions.py   # GT-Score, Sharpe, Sortino, Simple
│   ├── backtester.py            # Trading simulator
│   ├── optimizer.py             # Random search optimization
│   └── analysis.py              # Statistical analysis & visualization
├── experiments/
│   ├── monte_carlo_experiment.py
│   └── walkforward_experiment.py
├── tests/
│   └── test_implementation.py   # Comprehensive test suite
├── run_experiments.py           # Main experiment runner
└── README.md
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or manually install key packages:
pip install pandas numpy scipy scikit-learn matplotlib seaborn yfinance tqdm pytest
```

## Usage

### Run Full Experiments

```bash
# Run both experiments and generate all outputs
python run_experiments.py
```

This will:
- Download data for 50 S&P 500 stocks (2010-2024)
- Run 9,000 Monte Carlo trials
- Run walk-forward validation
- Generate Tables 1-5 and Figures 1-3
- Save consolidated report to `results/RESULTS.md`

### Run Individual Experiments

```bash
# Monte Carlo only
python -m experiments.monte_carlo_experiment

# Walk-Forward only
python -m experiments.walkforward_experiment
```

### Run Tests

```bash
pytest tests/test_implementation.py -v
```

## Outputs

### Tables

- **Table 1**: Monte Carlo aggregated metrics (Test Mean, Std, Train Mean, Gen Ratio, N)
- **Table 2**: Walk-Forward aggregated metrics
- **Table 3**: Paired statistical tests (t-test, Wilcoxon, Cohen's d)
- **Table 4**: Validation returns by period and objective
- **Table 5**: Mean test returns by strategy (RSI, MACD, Bollinger)

### Figures

- **Figure 1**: Generalization ratio bar chart (Monte Carlo)
- **Figure 2**: Generalization ratio by walk-forward split
- **Figure 3**: Transaction cost sensitivity curve (0-10 bps)

All outputs saved to:
- `results/` - Raw CSV results
- `output/tables/` - Analysis tables
- `output/figures/` - Visualization figures
- `results/RESULTS.md` - Consolidated markdown report

## Implementation Details

### Data

- **Source**: yFinance
- **Period**: 2010-01-01 to 2024-12-31
- **Frequency**: Daily (1d)
- **Assets**: Top 50 S&P 500 by market cap
- **Price**: Close (unadjusted)

### Strategies

1. **RSI**: Optimizes buy/sell thresholds and lookback window
2. **MACD**: Optimizes fast/slow/signal periods
3. **Bollinger Bands**: Optimizes window and band width

### Objective Functions

1. **Simple**: -Total Return (naive baseline)
2. **Sharpe**: -Sharpe Ratio (risk-adjusted)
3. **Sortino**: -Sortino Ratio (downside risk-adjusted)
4. **GT-Score**: Composite metric incorporating:
   - Mean return (μ)
   - Statistical significance vs buy-and-hold (z-score)
   - Equity curve consistency (R²)
   - Downside deviation (σd)

### GT-Score Formula

```
GT-Score = -(μ × ln(z) × R²) / σd

where:
  z = (μ - μ_market) / (σ / √N)
  
Piecewise handling:
  - z ≤ 0: penalty = 100 + 100(1 - exp(-|z-1|))
  - 0 < z ≤ 1: penalty = 100(1 - exp(-|z-1|))
  - z > 1: score = -(μ × ln(z) × R²) / σd
```

### Optimization

- **Method**: Random search
- **Evaluations**: 25 per trial
- **Seeds**: 42-56 (15 seeds for Monte Carlo)
- **Split**: 70% train / 30% test (Monte Carlo)

## Expected Results

Based on the paper's findings:

- GT-Score generalization ratio: ~0.183 (Monte Carlo), ~0.365 (Walk-Forward)
- Baseline generalization ratios: ~0.116-0.117 (Monte Carlo), ~0.180-0.188 (Walk-Forward)
- GT-Score provides ~57-98% improvement in generalization
- Paired tests show statistical significance (p < 0.05 for most comparisons)
- Small effect sizes (Cohen's d ~ -0.04 to -0.09)

## Testing

Comprehensive test suite covering:
- Strategy signal generation
- Backtester accuracy
- Objective function correctness
- GT-Score mathematical properties
- Edge cases (empty signals, single trades, etc.)

Run tests:
```bash
pytest tests/ -v
```

## Citation

If you use this code, please cite:

```bibtex
@article{gt_score2024,
  title={GT-Score: A Novel Objective Function for Trading Strategy Optimization},
  author={},
  year={2024}
}
```

## License

MIT License

## Acknowledgments

- Supplementary code: https://github.com/shep-analytics/gt_score
- Data source: yFinance

---

Generated by [QuantCode Automata](https://qca.limex.pro).
