"""
Walk-Forward Validation Experiment (Experiment 2)

Apply 9 sequential walk-forward splits (4-year training, 30-day embargo,
2-year validation, 1-year step) across 50 S&P 500 equities and 3 strategies
to compare GT-Score, Sharpe, Sortino, and Simple objective functions.

Validation periods: 2014-2016, 2015-2017, ..., 2022-2024

Outputs:
- Table 2: Walk-forward aggregated metrics by objective
- Table 4: Validation returns by period and objective
- Figure 2: Generalization ratio by split
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import json
from tqdm import tqdm

from data.ticker_list import TOP_50_SP500
from data.data_loader import download_multiple_tickers
from src.objective_functions import LOSS_FUNCTIONS
from src.optimizer import random_search_optimize
from src.backtester import run_backtest
from strategies import rsi_strategy, macd_strategy, bollinger_strategy


# Experiment configuration
OBJECTIVES = ['gt_score', 'sharpe', 'sortino', 'simple']
STRATEGIES = {
    'RSI': rsi_strategy,
    'MACD': macd_strategy,
    'Bollinger': bollinger_strategy
}

MAX_EVALS = 25
OUTPUT_DIR = Path(__file__).parent.parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_walkforward_splits(data: pd.DataFrame) -> List[Dict]:
    """
    Create 9 sequential walk-forward splits.
    
    Parameters
    ----------
    data : pd.DataFrame
        Full OHLCV data with Date column.
    
    Returns
    -------
    list of dict
        List of split definitions with train/validation periods.
    """
    splits = []
    
    # Define validation periods (2 years each, stepping 1 year)
    validation_periods = [
        ("2014-01-01", "2015-12-31"),
        ("2015-01-01", "2016-12-31"),
        ("2016-01-01", "2017-12-31"),
        ("2017-01-01", "2018-12-31"),
        ("2018-01-01", "2019-12-31"),
        ("2019-01-01", "2020-12-31"),
        ("2020-01-01", "2021-12-31"),
        ("2021-01-01", "2022-12-31"),
        ("2022-01-01", "2023-12-31"),
    ]
    
    for val_start_str, val_end_str in validation_periods:
        val_start = pd.to_datetime(val_start_str)
        val_end = pd.to_datetime(val_end_str)
        
        # Training: 4 years before validation start
        train_start = val_start - pd.DateOffset(years=4)
        # Embargo: 30 days before validation start
        train_end = val_start - pd.Timedelta(days=30)
        
        splits.append({
            'train_start': train_start,
            'train_end': train_end,
            'val_start': val_start,
            'val_end': val_end,
            'val_label': f"{val_start.year}-{val_end.year}"
        })
    
    return splits


def get_split_data(data: pd.DataFrame, split: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract train and validation data for a split.
    
    Parameters
    ----------
    data : pd.DataFrame
        Full data.
    split : dict
        Split definition.
    
    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        (train_data, val_data)
    """
    train_mask = (data['Date'] >= split['train_start']) & (data['Date'] <= split['train_end'])
    val_mask = (data['Date'] >= split['val_start']) & (data['Date'] <= split['val_end'])
    
    train_data = data[train_mask].reset_index(drop=True)
    val_data = data[val_mask].reset_index(drop=True)
    
    return train_data, val_data


def run_single_trial(
    ticker: str,
    data: pd.DataFrame,
    split: Dict,
    split_id: int,
    strategy_name: str,
    strategy_module,
    objective_name: str
) -> Dict:
    """
    Run a single walk-forward trial.
    
    Parameters
    ----------
    ticker : str
        Stock ticker.
    data : pd.DataFrame
        Full OHLCV data.
    split : dict
        Split definition.
    split_id : int
        Split index (0-8).
    strategy_name : str
        Strategy name.
    strategy_module : module
        Strategy module.
    objective_name : str
        Objective function name.
    
    Returns
    -------
    dict
        Trial results.
    """
    train_data, val_data = get_split_data(data, split)
    
    if len(train_data) < 200 or len(val_data) < 50:
        return {
            'ticker': ticker,
            'strategy': strategy_name,
            'objective': objective_name,
            'split_id': split_id,
            'val_period': split['val_label'],
            'error': 'Insufficient data'
        }
    
    loss_function = LOSS_FUNCTIONS[objective_name]
    param_bounds = strategy_module.get_param_bounds()
    
    try:
        # Optimize on training data (use split_id as seed for consistency)
        opt_result = random_search_optimize(
            data=train_data,
            strategy_module=strategy_module,
            loss_function=loss_function,
            param_bounds=param_bounds,
            max_evals=MAX_EVALS,
            random_seed=42 + split_id  # Consistent seed per split
        )
        
        best_params = opt_result['best_params']
        
        # Evaluate on training data
        train_signals = strategy_module.generate_signals(train_data, best_params)
        train_backtest = run_backtest(train_signals)
        train_return = train_backtest.get('total_percentage_gain', 0.0)
        train_trades = train_backtest.get('total_trades', 0)
        
        # Evaluate on validation data
        val_signals = strategy_module.generate_signals(val_data, best_params)
        val_backtest = run_backtest(val_signals)
        val_return = val_backtest.get('total_percentage_gain', 0.0)
        val_trades = val_backtest.get('total_trades', 0)
        
        # Calculate generalization ratio
        gen_ratio = val_return / train_return if train_return != 0 else 0.0
        
        return {
            'ticker': ticker,
            'strategy': strategy_name,
            'objective': objective_name,
            'split_id': split_id,
            'val_period': split['val_label'],
            'train_start': str(split['train_start'].date()),
            'train_end': str(split['train_end'].date()),
            'val_start': str(split['val_start'].date()),
            'val_end': str(split['val_end'].date()),
            'best_params': json.dumps(best_params),
            'train_return': train_return,
            'val_return': val_return,
            'train_trades': train_trades,
            'val_trades': val_trades,
            'gen_ratio': gen_ratio,
            'error': None
        }
    
    except Exception as e:
        return {
            'ticker': ticker,
            'strategy': strategy_name,
            'objective': objective_name,
            'split_id': split_id,
            'val_period': split['val_label'],
            'error': str(e)
        }


def run_walkforward_experiment(tickers: List[str] = None) -> pd.DataFrame:
    """
    Run full walk-forward experiment.
    
    Parameters
    ----------
    tickers : list of str, optional
        Tickers to run. If None, uses TOP_50_SP500.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with all trial results.
    """
    if tickers is None:
        tickers = TOP_50_SP500
    
    print(f"Starting Walk-Forward Experiment with {len(tickers)} tickers")
    
    # Download data
    print("\nDownloading data...")
    ticker_data = download_multiple_tickers(tickers, use_cache=True)
    print(f"Successfully loaded data for {len(ticker_data)} tickers")
    
    # Create splits based on first ticker (all use same time periods)
    first_ticker = list(ticker_data.keys())[0]
    splits = create_walkforward_splits(ticker_data[first_ticker])
    print(f"\nCreated {len(splits)} walk-forward splits")
    
    # Run all trials
    results = []
    total_trials = len(ticker_data) * len(STRATEGIES) * len(OBJECTIVES) * len(splits)
    
    print(f"\nRunning {total_trials} optimization trials...")
    with tqdm(total=total_trials) as pbar:
        for ticker, data in ticker_data.items():
            for strategy_name, strategy_module in STRATEGIES.items():
                for objective_name in OBJECTIVES:
                    for split_id, split in enumerate(splits):
                        result = run_single_trial(
                            ticker=ticker,
                            data=data,
                            split=split,
                            split_id=split_id,
                            strategy_name=strategy_name,
                            strategy_module=strategy_module,
                            objective_name=objective_name
                        )
                        results.append(result)
                        pbar.update(1)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Save raw results
    output_file = OUTPUT_DIR / "walkforward_raw_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nSaved raw results to {output_file}")
    
    return results_df


if __name__ == "__main__":
    results_df = run_walkforward_experiment()
    
    # Print summary
    print("\n" + "="*80)
    print("Walk-Forward Experiment Complete")
    print("="*80)
    
    valid_results = results_df[results_df['error'].isna()].copy()
    print(f"\nValid trials: {len(valid_results)}/{len(results_df)}")
    
    print("\nSummary by Objective:")
    print("-" * 80)
    for obj in OBJECTIVES:
        obj_data = valid_results[valid_results['objective'] == obj]
        if len(obj_data) > 0:
            print(f"\n{obj.upper()}:")
            print(f"  N = {len(obj_data)}")
            print(f"  Val Mean = {obj_data['val_return'].mean():.2f}%")
            print(f"  Val Std = {obj_data['val_return'].std():.2f}%")
            print(f"  Train Mean = {obj_data['train_return'].mean():.2f}%")
            print(f"  Gen Ratio = {obj_data['gen_ratio'].mean():.4f}")
