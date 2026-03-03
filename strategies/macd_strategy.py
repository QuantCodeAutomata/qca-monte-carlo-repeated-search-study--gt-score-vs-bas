"""
MACD (Moving Average Convergence Divergence) Strategy

Implements the MACD trading strategy exactly as specified in the
supplementary repository at https://github.com/shep-analytics/gt_score

Strategy Logic:
- Calculate MACD line and signal line with optimizable parameters
- Generate buy signal when MACD crosses above signal line
- Generate sell signal when MACD crosses below signal line
- Execution: close-to-close with 1-day shift

Parameter Space (extracted from supplementary code):
- short_window: [5, 20] (integer, fast EMA period)
- long_window: [21, 50] (integer, slow EMA period)
- signal_window: [5, 20] (integer, signal line EMA period)

Note: Supplementary code includes TP/SL parameters, but for simplicity
and to match the paper's main experiments, we use MACD-only signals.
"""

import pandas as pd
import numpy as np
from typing import Dict


# Parameter bounds for optimization (excluding TP/SL for main experiments)
PARAM_BOUNDS = {
    'short_window': (5, 20),
    'long_window': (21, 50),
    'signal_window': (5, 20)
}


def calculate_macd(
    data: pd.DataFrame,
    short_window: int = 12,
    long_window: int = 26,
    signal_window: int = 9
) -> tuple[pd.Series, pd.Series]:
    """
    Calculate MACD and Signal line.
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data with 'Close' column.
    short_window : int, default=12
        Fast EMA period.
    long_window : int, default=26
        Slow EMA period.
    signal_window : int, default=9
        Signal line EMA period.
    
    Returns
    -------
    tuple of (pd.Series, pd.Series)
        (MACD line, Signal line)
    
    Notes
    -----
    MACD formula:
    1. short_ema = EMA(Close, short_window)
    2. long_ema = EMA(Close, long_window)
    3. MACD = short_ema - long_ema
    4. Signal = EMA(MACD, signal_window)
    """
    short_ema = data['Close'].ewm(span=short_window, adjust=False).mean()
    long_ema = data['Close'].ewm(span=long_window, adjust=False).mean()
    macd = short_ema - long_ema
    signal = macd.ewm(span=signal_window, adjust=False).mean()
    
    return macd, signal


def check_macd_action(
    current_macd: float,
    current_signal: float,
    previous_macd: float,
    previous_signal: float
) -> str:
    """
    Determine trading action based on MACD crossover.
    
    Parameters
    ----------
    current_macd : float
        MACD value at current time.
    current_signal : float
        Signal line value at current time.
    previous_macd : float
        MACD value at previous time.
    previous_signal : float
        Signal line value at previous time.
    
    Returns
    -------
    str
        'buy', 'sell', or 'none'
    
    Notes
    -----
    Signal Logic (from supplementary code):
    - Buy: MACD crosses above signal (previous <= signal, current > signal)
    - Sell: MACD crosses below signal (previous >= signal, current < signal)
    """
    if current_macd > current_signal and previous_macd <= previous_signal:
        return 'buy'
    elif current_macd < current_signal and previous_macd >= previous_signal:
        return 'sell'
    return 'none'


def generate_signals(
    data: pd.DataFrame,
    params: Dict[str, float]
) -> pd.DataFrame:
    """
    Generate MACD trading signals for given parameters.
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data with columns: Date, Open, High, Low, Close, Volume.
    params : dict
        Strategy parameters with keys:
        - short_window: int or float (will be cast to int)
        - long_window: int or float (will be cast to int)
        - signal_window: int or float (will be cast to int)
    
    Returns
    -------
    pd.DataFrame
        Original data with added columns:
        - MACD: MACD line values
        - Signal: Signal line values
        - action: 'buy', 'sell', or 'none'
    
    Notes
    -----
    Per supplementary code:
    - Window parameters must be cast to int (hyperopt returns floats)
    - Actions are generated with 1-day shift for realistic execution
    - First long_window+signal_window rows will have NaN and 'none' action
    """
    short_window = int(params.get('short_window', 12))
    long_window = int(params.get('long_window', 26))
    signal_window = int(params.get('signal_window', 9))
    
    data_copy = data.copy()
    
    # Calculate MACD and Signal
    data_copy['MACD'], data_copy['Signal'] = calculate_macd(
        data_copy, short_window, long_window, signal_window
    )
    data_copy['action'] = 'none'
    
    # Generate signals with 1-day shift
    for i in range(1, len(data_copy)):
        if i < 2:
            continue
        
        current_macd = data_copy['MACD'].iloc[i - 1]
        current_signal = data_copy['Signal'].iloc[i - 1]
        previous_macd = data_copy['MACD'].iloc[i - 2]
        previous_signal = data_copy['Signal'].iloc[i - 2]
        
        if pd.isna(current_macd) or pd.isna(current_signal) or \
           pd.isna(previous_macd) or pd.isna(previous_signal):
            continue
        
        data_copy.at[i, 'action'] = check_macd_action(
            current_macd=current_macd,
            current_signal=current_signal,
            previous_macd=previous_macd,
            previous_signal=previous_signal
        )
    
    return data_copy


def get_param_bounds() -> Dict[str, tuple]:
    """
    Get parameter bounds for optimization.
    
    Returns
    -------
    dict
        Parameter bounds as {param_name: (min, max)}.
    """
    return PARAM_BOUNDS.copy()
