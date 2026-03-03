
"""
Comprehensive Tests for GT-Score Experiment Implementation

Tests cover:
- Strategy logic (RSI, MACD, Bollinger)
- Objective functions (GT-Score, Sharpe, Sortino, Simple)
- Backtester functionality
- Edge cases and mathematical properties
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from strategies import rsi_strategy, macd_strategy, bollinger_strategy
from src.objective_functions import (
    simple_loss_function, sharpe_ratio_loss_function,
    sortino_ratio_loss_function, gt_score
)
from src.backtester import run_backtest
from src.optimizer import random_search_optimize


def create_sample_data(n_days=500):
    """Create sample OHLCV data for testing."""
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='D')
    np.random.seed(42)
    close_prices = 100 + np.cumsum(np.random.randn(n_days) * 0.5)
    
    df = pd.DataFrame({
        'Date': dates,
        'Open': close_prices + np.random.rand(n_days) * 0.5,
        'High': close_prices + np.random.rand(n_days) * 1.5,
        'Low': close_prices - np.random.rand(n_days) * 1.5,
        'Close': close_prices,
        'Volume': np.random.randint(1000000, 5000000, n_days)
    })
    return df


# Strategy Tests

def test_rsi_strategy_generates_signals():
    """Test RSI strategy generates valid buy/sell signals."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    
    signals = rsi_strategy.generate_signals(data, params)
    
    assert 'RSI' in signals.columns
    assert 'action' in signals.columns
    assert set(signals['action'].unique()).issubset({'buy', 'sell', 'none'})
    assert signals['RSI'].notna().sum() > 0


def test_rsi_strategy_parameter_bounds():
    """Test RSI parameter bounds are correct."""
    bounds = rsi_strategy.get_param_bounds()
    
    assert 'rsi_buy_threshold' in bounds
    assert 'rsi_sell_threshold' in bounds
    assert 'window' in bounds
    assert bounds['rsi_buy_threshold'] == (10.0, 40.0)
    assert bounds['rsi_sell_threshold'] == (60.0, 90.0)
    assert bounds['window'] == (5, 30)


def test_macd_strategy_generates_signals():
    """Test MACD strategy generates valid signals."""
    data = create_sample_data()
    params = {'short_window': 12, 'long_window': 26, 'signal_window': 9}
    
    signals = macd_strategy.generate_signals(data, params)
    
    assert 'MACD' in signals.columns
    assert 'Signal' in signals.columns
    assert 'action' in signals.columns
    assert set(signals['action'].unique()).issubset({'buy', 'sell', 'none'})


def test_bollinger_strategy_generates_signals():
    """Test Bollinger Bands strategy generates valid signals."""
    data = create_sample_data()
    params = {'window': 20, 'num_std_dev': 2.0}
    
    signals = bollinger_strategy.generate_signals(data, params)
    
    assert 'Rolling Mean' in signals.columns
    assert 'Upper Band' in signals.columns
    assert 'Lower Band' in signals.columns
    assert 'action' in signals.columns


# Backtester Tests

def test_backtester_basic_functionality():
    """Test backtester runs and produces valid output."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    
    backtest = run_backtest(signals)
    
    assert 'total_percentage_gain' in backtest
    assert 'total_trades' in backtest
    assert 'trades_history' in backtest
    assert 'portfolio_values_over_time' in backtest
    assert isinstance(backtest['total_trades'], int)
    assert backtest['total_trades'] >= 0


def test_backtester_with_transaction_costs():
    """Test backtester applies transaction costs correctly."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    
    backtest_no_cost = run_backtest(signals, transaction_cost_bps=0.0)
    backtest_with_cost = run_backtest(signals, transaction_cost_bps=10.0)
    
    if backtest_no_cost['total_trades'] > 0:
        assert backtest_with_cost['total_percentage_gain'] <= backtest_no_cost['total_percentage_gain']


# Objective Function Tests

def test_simple_loss_function():
    """Test simple loss function returns negative total return."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    backtest = run_backtest(signals)
    
    loss = simple_loss_function(backtest)
    
    assert isinstance(loss, (int, float))
    assert loss == -backtest['total_percentage_gain']


def test_sharpe_ratio_loss_function():
    """Test Sharpe ratio loss function computation."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    backtest = run_backtest(signals)
    
    loss = sharpe_ratio_loss_function(backtest)
    
    assert isinstance(loss, (int, float))
    assert loss != 0 or len(backtest['portfolio_values_over_time']) < 2


def test_sortino_ratio_loss_function():
    """Test Sortino ratio loss function computation."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    backtest = run_backtest(signals)
    
    loss = sortino_ratio_loss_function(backtest)
    
    assert isinstance(loss, (int, float))


def test_gt_score_basic():
    """Test GT-Score basic computation."""
    data = create_sample_data()
    params = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    backtest = run_backtest(signals)
    
    score = gt_score(backtest)
    
    assert isinstance(score, (int, float))
    assert not np.isnan(score)


def test_gt_score_penalty_for_low_trades():
    """Test GT-Score assigns penalty for insufficient trades."""
    data = create_sample_data(n_days=100)
    params = {'rsi_buy_threshold': 5, 'rsi_sell_threshold': 95, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    backtest = run_backtest(signals)
    
    score = gt_score(backtest, n_min=50)
    
    if backtest['total_trades'] <= 50:
        assert score > 100  # Should be in penalty range


def test_gt_score_mathematical_properties():
    """Test GT-Score mathematical properties hold."""
    data = create_sample_data()
    params_good = {'rsi_buy_threshold': 30, 'rsi_sell_threshold': 70, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params_good)
    backtest = run_backtest(signals)
    
    score = gt_score(backtest)
    
    # GT-Score should be finite
    assert np.isfinite(score)
    
    # For strategies with many trades, score should not be in penalty range
    if backtest['total_trades'] > 50:
        assert score != 999


# Optimizer Tests

def test_random_search_optimizer():
    """Test random search optimizer finds valid parameters."""
    data = create_sample_data(n_days=300)
    
    result = random_search_optimize(
        data=data,
        strategy_module=rsi_strategy,
        loss_function=simple_loss_function,
        param_bounds=rsi_strategy.get_param_bounds(),
        max_evals=5,
        random_seed=42
    )
    
    assert 'best_params' in result
    assert 'best_loss' in result
    assert 'num_evals' in result
    assert result['num_evals'] == 5
    assert isinstance(result['best_params'], dict)


# Edge Case Tests

def test_empty_signal_handling():
    """Test backtester handles data with no signals."""
    data = create_sample_data(n_days=50)
    params = {'rsi_buy_threshold': 1, 'rsi_sell_threshold': 99, 'window': 14}
    signals = rsi_strategy.generate_signals(data, params)
    
    backtest = run_backtest(signals)
    
    assert backtest['total_trades'] >= 0
    assert 'portfolio_values_over_time' in backtest


def test_single_trade_handling():
    """Test objective functions handle single-trade scenarios."""
    data = create_sample_data(n_days=100)
    
    # Create a minimal backtest result with one trade
    backtest = {
        'total_percentage_gain': 5.0,
        'total_trades': 1,
        'trades_history': [{'profit_loss_percent': 5.0}],
        'portfolio_values_over_time': [
            {'date_time': pd.Timestamp('2020-01-01'), 'value': 10000, 'stock_value': 10000},
            {'date_time': pd.Timestamp('2020-01-02'), 'value': 10500, 'stock_value': 10200}
        ]
    }
    
    # All loss functions should handle this without errors
    simple_loss = simple_loss_function(backtest)
    gt = gt_score(backtest)
    
    assert isinstance(simple_loss, (int, float))
    assert isinstance(gt, (int, float))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
