"""
Objective Functions for Strategy Optimization

Implements four loss functions for comparing optimization approaches:
1. Simple: Negative total profit
2. Sharpe: Negative Sharpe ratio
3. Sortino: Negative Sortino ratio
4. GT-Score: Golden-Ticket Score (custom composite metric)

All functions return loss values (lower is better for minimization).

Implementation follows exactly the supplementary repository at:
https://github.com/shep-analytics/gt_score
"""

import numpy as np
import pandas as pd
from scipy.stats import linregress
import math
from typing import Dict


def simple_loss_function(backtest_results: Dict) -> float:
    """
    Simple loss function based on total profit.
    
    Parameters
    ----------
    backtest_results : dict
        Backtest results dictionary.
    
    Returns
    -------
    float
        Negative total return percentage (lower = better).
    
    Notes
    -----
    This is the most naive objective function. It maximizes raw profit
    without considering risk, consistency, or statistical significance.
    Highly prone to overfitting.
    """
    total_return = backtest_results.get('total_percentage_gain', 0.0)
    return -total_return


def sharpe_ratio_loss_function(backtest_results: Dict) -> float:
    """
    Loss function based on Sharpe Ratio.
    
    Parameters
    ----------
    backtest_results : dict
        Backtest results dictionary.
    
    Returns
    -------
    float
        Negative Sharpe ratio (lower = better risk-adjusted returns).
    
    Notes
    -----
    Sharpe Ratio = mean(returns) / std(returns)
    
    Computed on portfolio value returns (not trade-level returns).
    No risk-free rate subtraction (simplified version).
    Not annualized (for consistency with supplementary code).
    """
    values = [d['value'] for d in backtest_results['portfolio_values_over_time']]
    
    if len(values) < 2:
        return 100.0  # Penalty for insufficient data
    
    returns = np.diff(values) / np.array(values[:-1])
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    
    if std_return == 0:
        return 100.0  # Penalty for zero volatility
    
    sharpe_ratio = mean_return / std_return
    return -sharpe_ratio


def sortino_ratio_loss_function(backtest_results: Dict, target_return: float = 0.0) -> float:
    """
    Loss function based on Sortino Ratio.
    
    Parameters
    ----------
    backtest_results : dict
        Backtest results dictionary.
    target_return : float, default=0.0
        Minimum acceptable return (MAR). Returns below this are considered downside.
    
    Returns
    -------
    float
        Negative Sortino ratio (lower = better downside-adjusted returns).
    
    Notes
    -----
    Sortino Ratio = (mean(returns) - MAR) / downside_deviation
    
    downside_deviation = sqrt(mean((returns - MAR)^2)) for returns < MAR
    
    Only penalizes downside volatility, making it more appropriate for
    strategies with positive skew or asymmetric return distributions.
    """
    values = [d['value'] for d in backtest_results['portfolio_values_over_time']]
    
    if len(values) < 2:
        return 100.0
    
    returns = np.diff(values) / np.array(values[:-1])
    mean_return = np.mean(returns)
    
    # Calculate downside deviation
    downside_returns = [r - target_return for r in returns if r < target_return]
    
    if len(downside_returns) == 0:
        # No downside returns - use small epsilon to avoid division by zero
        downside_deviation = 1e-6
    else:
        downside_deviation = np.sqrt(np.mean([r**2 for r in downside_returns]))
    
    if downside_deviation == 0:
        downside_deviation = 1e-6
    
    sortino_ratio = (mean_return - target_return) / downside_deviation
    return -sortino_ratio


def gt_score(backtest_results: Dict, n_min: int = 50, mode: str = "trades") -> float:
    """
    Calculate the GT-Score (Golden-Ticket Score) loss function.
    
    GT-Score is a composite metric that rewards:
    - Higher average returns (μ)
    - Statistically significant excess returns over buy-and-hold (z-score)
    - Consistent equity curve growth (R²)
    - Lower downside volatility (σd)
    
    Parameters
    ----------
    backtest_results : dict
        Backtest results dictionary.
    n_min : int, default=50
        Minimum number of trades required. Strategies with fewer trades
        receive penalty scores.
    mode : str, default="trades"
        Either "trades" (use trade-level returns) or "portfolio_value"
        (use period-based returns). Per supplementary code, use "trades".
    
    Returns
    -------
    float
        GT-Score loss value (lower is better):
        - Large positive (>100): Poor performance, underperforms buy-and-hold
        - Small positive (0-100): Marginal performance
        - Negative: Good performance (more negative = better)
    
    Notes
    -----
    Piecewise Formula (from supplementary code):
    
    1. If num_trades <= n_min:
       Returns penalty score: 999 - (num_trades * interval)
       where interval = (999 - 100) / n_min
       
    2. Calculate z-score: z = (μ - μ_m) / (σ / sqrt(N))
       where:
       - μ = mean trade-level return
       - μ_m = buy-and-hold return mapped to trade-level
       - σ = std of trade-level returns
       - N = number of trades
       
    3. Piecewise z-score handling:
       a) z <= 0 (underperforms buy-and-hold):
          score = 100 + 100 * (1 - exp(-|z - 1|))
          
       b) 0 < z <= 1 (marginal outperformance):
          score = 100 * (1 - exp(-|z - 1|))
          
       c) z > 1 (statistically significant outperformance):
          score = -(μ * ln(z) * R²) / (σd + ε)
          where:
          - R² = coefficient of determination of trade returns over time
          - σd = downside deviation (std of negative returns)
          - ε = 1e-6 (smoothing parameter)
    
    References
    ----------
    Supplementary code: src/gt_score.py
    """
    # Get number of trades
    num_trades = len(backtest_results["trades_history"])
    
    # Edge case: insufficient trades
    if num_trades <= n_min:
        interval = (999 - 100) / n_min
        return 999 - (num_trades * interval)
    
    # Get trade-level returns
    trade_returns = [
        trade["profit_loss_percent"] / 100.0  # Convert to decimal
        for trade in backtest_results["trades_history"]
    ]
    
    if len(trade_returns) == 0:
        return 999.0
    
    # Calculate mean trade return (μ)
    mu = np.mean(trade_returns)
    
    # Calculate benchmark (buy-and-hold) return mapped to trade-level
    # Formula from supplementary code: geometric mean from start to end
    portfolio_values = backtest_results['portfolio_values_over_time']
    starting_market_value = portfolio_values[0]["stock_value"]
    ending_market_value = portfolio_values[-1]["stock_value"]
    
    total_market_return = (ending_market_value / starting_market_value) - 1
    # Map to per-trade return using geometric mean
    mean_market_return = (1 + total_market_return) ** (1 / num_trades) - 1
    mu_m = mean_market_return
    
    # Calculate R² (coefficient of determination) for equity curve smoothness
    # Use linear regression of returns over time
    time_indices = np.arange(len(trade_returns))
    if len(trade_returns) >= 2:
        r_value = linregress(time_indices, trade_returns).rvalue
        r2 = r_value ** 2
    else:
        r2 = 0.0
    
    # Calculate downside deviation (σd) with epsilon smoothing
    negative_returns = [r for r in trade_returns if r < 0]
    sigma_d = np.std(negative_returns) if len(negative_returns) > 0 else 1e-6
    
    # Standard deviation of trade returns
    sigma = np.std(trade_returns)
    
    if sigma == 0:
        sigma = 1e-6
    
    # Calculate z-score for excess returns
    z = (mu - mu_m) / (sigma / np.sqrt(num_trades))
    
    # Piecewise GT-Score formula
    if z <= 0:
        # Case 1: Underperforms buy-and-hold (large penalty)
        score = 100 + 100 * (1 - math.exp(-abs(z - 1)))
        return score
    elif z <= 1:
        # Case 2: Marginal outperformance (smooth transition)
        score = 100 * (1 - math.exp(-abs(z - 1)))
        return score
    else:
        # Case 3: Statistically significant outperformance
        ln_z = math.log(z)
        gt = (mu * ln_z * r2) / (sigma_d + 1e-6)
        # Negate for minimization (more negative = better)
        return -gt


# Dictionary of all loss functions
LOSS_FUNCTIONS = {
    'simple': simple_loss_function,
    'sharpe': sharpe_ratio_loss_function,
    'sortino': sortino_ratio_loss_function,
    'gt_score': gt_score,
}


def get_loss_function(name: str):
    """
    Get loss function by name.
    
    Parameters
    ----------
    name : str
        One of: 'simple', 'sharpe', 'sortino', 'gt_score'
    
    Returns
    -------
    callable
        Loss function.
    
    Raises
    ------
    ValueError
        If loss function name is unknown.
    """
    if name not in LOSS_FUNCTIONS:
        raise ValueError(f"Unknown loss function: {name}. Available: {list(LOSS_FUNCTIONS.keys())}")
    return LOSS_FUNCTIONS[name]
