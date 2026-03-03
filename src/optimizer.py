"""
Random Search Optimizer for Trading Strategies

Implements random search optimization to find optimal strategy parameters
that minimize a given loss function.

Per the paper's Monte Carlo experiment:
- Optimizer: Random search
- Evaluations per trial: 25
- Random seed control for reproducibility
"""

import numpy as np
from typing import Dict, Callable, Tuple
import pandas as pd


def random_search_optimize(
    data: pd.DataFrame,
    strategy_module,
    loss_function: Callable,
    param_bounds: Dict[str, Tuple[float, float]],
    max_evals: int = 25,
    random_seed: int = 42
) -> Dict:
    """
    Optimize strategy parameters using random search.
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data for backtesting.
    strategy_module : module
        Strategy module with generate_signals() function.
    loss_function : callable
        Objective function to minimize (takes backtest_results dict).
    param_bounds : dict
        Parameter bounds as {param_name: (min, max)}.
    max_evals : int, default=25
        Number of random parameter evaluations (per paper: 25).
    random_seed : int, default=42
        Random seed for reproducibility.
    
    Returns
    -------
    dict
        Optimization results containing:
        - best_params: Dict of optimal parameter values
        - best_loss: Best (minimum) loss value achieved
        - num_evals: Number of evaluations performed
        - all_trials: List of all (params, loss) tuples
    
    Notes
    -----
    Random search procedure:
    1. Initialize RNG with seed
    2. For each evaluation:
       a. Sample parameters uniformly from bounds
       b. Generate signals with current parameters
       c. Run backtest
       d. Evaluate loss function
       e. Track best parameters
    3. Return best parameters found
    
    Integer parameters (identified by name patterns like 'window') are
    sampled as integers, others as floats.
    """
    from src.backtester import run_backtest
    
    # Set random seed for reproducibility
    rng = np.random.default_rng(random_seed)
    
    best_params = None
    best_loss = float('inf')
    all_trials = []
    
    for eval_num in range(max_evals):
        # Sample random parameters
        params = {}
        for param_name, (min_val, max_val) in param_bounds.items():
            # Determine if parameter should be integer
            # Per supplementary code: window parameters are integers
            if 'window' in param_name.lower():
                params[param_name] = int(rng.uniform(min_val, max_val + 1))
            else:
                params[param_name] = float(rng.uniform(min_val, max_val))
        
        try:
            # Generate signals with current parameters
            signals = strategy_module.generate_signals(data, params)
            
            # Run backtest
            backtest_results = run_backtest(signals)
            
            # Evaluate loss
            loss = loss_function(backtest_results)
            
            # Track trial
            all_trials.append((params.copy(), loss))
            
            # Update best if improved
            if loss < best_loss:
                best_loss = loss
                best_params = params.copy()
        
        except Exception as e:
            # If backtest fails, assign penalty
            loss = 1000.0
            all_trials.append((params.copy(), loss))
    
    return {
        'best_params': best_params if best_params is not None else {},
        'best_loss': best_loss,
        'num_evals': max_evals,
        'all_trials': all_trials
    }
