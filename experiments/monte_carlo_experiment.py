"""
Monte Carlo Repeated-Search Experiment (Experiment 1)

Repeatedly optimize RSI, MACD, and Bollinger Band strategy parameters using
four objective functions (GT-Score, Sharpe, Sortino, Simple) across 15 random
seeds (42-56), 50 S&P 500 equities, and 3 strategies via random search with
25 evaluations per trial.

Total trials: 50 tickers × 3 strategies × 4 objectives × 15 seeds = 9,000
Per objective: 2,250 trials

Outputs:
- Table 1: Monte Carlo aggregated metrics by objective
- Table 3: Paired statistical tests (GT-Score vs baselines)
- Table 5: Mean test returns by strategy and objective
- Figure 1: Generalization ratio bar chart
- Figure 3: Transaction cost sensitivity curve
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from typing import Dict, List
import json
from tqdm import tqdm

from data.ticker_list import TOP_50_SP500
from data.data_loader import download_multiple_tickers, get_train_test_split
from src.objective_functions import LOSS_FUNCTIONS
from src.optimizer import random_search_optimize
from src.backtester import run_backtest

# Import strategy modules
from strategies import rsi_strategy, macd_strategy, bollinger_strategy


# Experiment configuration
SEEDS = list(range(42, 57))  # 15 seeds: 42-56
OBJECTIVES = ['gt_score', 'sharpe', 'sortino', 'simple']
STRATEGIES = {
    'RSI': rsi_strategy,
    'MACD': macd_strategy,
    'Bollinger': bollinger_strategy
}

TRAIN_PCT = 0.7  # 70% train, 30% test
MAX_EVALS = 25   # Random search evaluations per trial
OUTPUT_DIR = Path(__file__).parent.parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_single_trial(
    ticker: str,
    data: pd.DataFrame,
    strategy_name: str,
    strategy_module,
    objective_name: str,
    seed: int
) -> Dict:
    """
    Run a single Monte Carlo trial.
    
    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    data : pd.DataFrame
        Full OHLCV data for ticker.
    strategy_name : str
        Name of strategy (RSI, MACD, Bollinger).
    strategy_module : module
        Strategy module with generate_signals() and get_param_bounds().
    objective_name : str
        Name of objective function.
    seed : int
        Random seed for this trial.
    
    Returns
    -------
    dict
        Trial results with train/test performance metrics.
    """
    # Split data
    train_data, test_data = get_train_test_split(data, TRAIN_PCT)
    
    # Check data sufficiency
    if len(train_data) < 200 or len(test_data) < 50:
        return {
            'ticker': ticker,
            'strategy': strategy_name,
            'objective': objective_name,
            'seed': seed,
            'error': 'Insufficient data'
        }
    
    # Get objective function and parameter bounds
    loss_function = LOSS_FUNCTIONS[objective_name]
    param_bounds = strategy_module.get_param_bounds()
    
    try:
        # Optimize on training data
        opt_result = random_search_optimize(
            data=train_data,
            strategy_module=strategy_module,
            loss_function=loss_function,
            param_bounds=param_bounds,
            max_evals=MAX_EVALS,
            random_seed=seed
        )
        
        best_params = opt_result['best_params']
        
        # Evaluate on training data
        train_signals = strategy_module.generate_signals(train_data, best_params)
        train_backtest = run_backtest(train_signals)
        train_return = train_backtest.get('total_percentage_gain', 0.0)
        train_trades = train_backtest.get('total_trades', 0)
        train_loss = opt_result['best_loss']
        
        # Evaluate on test data
        test_signals = strategy_module.generate_signals(test_data, best_params)
        test_backtest = run_backtest(test_signals)
        test_return = test_backtest.get('total_percentage_gain', 0.0)
        test_trades = test_backtest.get('total_trades', 0)
        test_loss = loss_function(test_backtest)
        
        # Calculate generalization ratio
        gen_ratio = test_return / train_return if train_return != 0 else 0.0
        
        return {
            'ticker': ticker,
            'strategy': strategy_name,
            'objective': objective_name,
            'seed': seed,
            'train_start': str(train_data['Date'].iloc[0]),
            'train_end': str(train_data['Date'].iloc[-1]),
            'test_start': str(test_data['Date'].iloc[0]),
            'test_end': str(test_data['Date'].iloc[-1]),
            'best_params': json.dumps(best_params),
            'train_return': train_return,
            'test_return': test_return,
            'train_trades': train_trades,
            'test_trades': test_trades,
            'train_loss': train_loss,
            'test_loss': test_loss,
            'gen_ratio': gen_ratio,
            'error': None
        }
    
    except Exception as e:
        return {
            'ticker': ticker,
            'strategy': strategy_name,
            'objective': objective_name,
            'seed': seed,
            'error': str(e)
        }


def run_monte_carlo_experiment(tickers: List[str] = None) -> pd.DataFrame:
    """
    Run full Monte Carlo experiment across all tickers, strategies, objectives, and seeds.
    
    Parameters
    ----------
    tickers : list of str, optional
        List of tickers to run. If None, uses TOP_50_SP500.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with all trial results.
    """
    if tickers is None:
        tickers = TOP_50_SP500
    
    print(f"Starting Monte Carlo Experiment with {len(tickers)} tickers")
    print(f"Total trials: {len(tickers)} tickers × {len(STRATEGIES)} strategies × {len(OBJECTIVES)} objectives × {len(SEEDS)} seeds = {len(tickers) * len(STRATEGIES) * len(OBJECTIVES) * len(SEEDS)}")
    
    # Download data for all tickers
    print("\nDownloading data...")
    ticker_data = download_multiple_tickers(tickers, use_cache=True)
    
    print(f"Successfully loaded data for {len(ticker_data)} tickers")
    
    # Run all trials
    results = []
    total_trials = len(ticker_data) * len(STRATEGIES) * len(OBJECTIVES) * len(SEEDS)
    
    print(f"\nRunning {total_trials} optimization trials...")
    with tqdm(total=total_trials) as pbar:
        for ticker, data in ticker_data.items():
            for strategy_name, strategy_module in STRATEGIES.items():
                for objective_name in OBJECTIVES:
                    for seed in SEEDS:
                        result = run_single_trial(
                            ticker=ticker,
                            data=data,
                            strategy_name=strategy_name,
                            strategy_module=strategy_module,
                            objective_name=objective_name,
                            seed=seed
                        )
                        results.append(result)
                        pbar.update(1)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Save raw results
    output_file = OUTPUT_DIR / "monte_carlo_raw_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nSaved raw results to {output_file}")
    
    return results_df


if __name__ == "__main__":
    # Run experiment
    results_df = run_monte_carlo_experiment()
    
    # Print summary
    print("\n" + "="*80)
    print("Monte Carlo Experiment Complete")
    print("="*80)
    
    # Filter out errors
    valid_results = results_df[results_df['error'].isna()].copy()
    print(f"\nValid trials: {len(valid_results)}/{len(results_df)}")
    
    # Summary by objective
    print("\nSummary by Objective:")
    print("-" * 80)
    for obj in OBJECTIVES:
        obj_data = valid_results[valid_results['objective'] == obj]
        if len(obj_data) > 0:
            print(f"\n{obj.upper()}:")
            print(f"  N = {len(obj_data)}")
            print(f"  Test Mean = {obj_data['test_return'].mean():.2f}%")
            print(f"  Test Std = {obj_data['test_return'].std():.2f}%")
            print(f"  Train Mean = {obj_data['train_return'].mean():.2f}%")
            print(f"  Gen Ratio = {obj_data['gen_ratio'].mean():.4f}")
