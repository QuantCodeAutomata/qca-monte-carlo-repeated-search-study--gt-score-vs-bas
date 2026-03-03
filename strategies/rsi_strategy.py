"""
RSI (Relative Strength Index) Strategy

Implements the RSI trading strategy exactly as specified in the
supplementary repository at https://github.com/shep-analytics/gt_score

Strategy Logic:
- Calculate RSI with optimizable window parameter
- Generate buy signal when RSI crosses below buy_threshold
- Generate sell signal when RSI crosses above sell_threshold
- Execution: close-to-close with 1-day shift

Parameter Space (extracted from supplementary code):
- rsi_buy_threshold: [10, 40] (float, oversold threshold)
- rsi_sell_threshold: [60, 90] (float, overbought threshold)
- window: [5, 30] (integer, RSI lookback period)
"""

import pandas as pd
import numpy as np
from typing import Dict


# Parameter bounds for optimization
PARAM_BOUNDS = {
    'rsi_buy_threshold': (10.0, 40.0),
    'rsi_sell_threshold': (60.0, 90.0),
    'window': (5, 30)
}


def calculate_rsi(data: pd.DataFrame, window: int) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI).
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data with 'Close' column.
    window : int
        Lookback period for RSI calculation.
    
    Returns
    -------
    pd.Series
        RSI values (0-100 scale).
    
    Notes
    -----
    RSI formula:
    1. delta = Close[t] - Close[t-1]
    2. gain = average of positive deltas over window
    3. loss = average of absolute negative deltas over window
    4. RS = gain / loss
    5. RSI = 100 - (100 / (1 + RS))
    """
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    # Avoid division by zero
    rs = gain / loss.replace(0, 1e-10)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def check_rsi_action(
    current_rsi: float,
    previous_rsi: float,
    rsi_buy_threshold: float,
    rsi_sell_threshold: float
) -> str:
    """
    Determine trading action based on RSI crossover.
    
    Parameters
    ----------
    current_rsi : float
        RSI value at current time.
    previous_rsi : float
        RSI value at previous time.
    rsi_buy_threshold : float
        Oversold threshold (cross below triggers buy).
    rsi_sell_threshold : float
        Overbought threshold (cross above triggers sell).
    
    Returns
    -------
    str
        'buy', 'sell', or 'none'
    
    Notes
    -----
    Signal Logic (from supplementary code):
    - Buy: RSI crosses below buy_threshold (previous >= threshold, current < threshold)
    - Sell: RSI crosses above sell_threshold (previous <= threshold, current > threshold)
    """
    if current_rsi < rsi_buy_threshold and previous_rsi >= rsi_buy_threshold:
        return 'buy'
    elif current_rsi > rsi_sell_threshold and previous_rsi <= rsi_sell_threshold:
        return 'sell'
    return 'none'


def generate_signals(
    data: pd.DataFrame,
    params: Dict[str, float]
) -> pd.DataFrame:
    """
    Generate RSI trading signals for given parameters.
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data with columns: Date, Open, High, Low, Close, Volume.
    params : dict
        Strategy parameters with keys:
        - rsi_buy_threshold: float
        - rsi_sell_threshold: float
        - window: int or float (will be cast to int)
    
    Returns
    -------
    pd.DataFrame
        Original data with added columns:
        - RSI: RSI indicator values
        - action: 'buy', 'sell', or 'none'
    
    Notes
    -----
    Per supplementary code:
    - Window parameter must be cast to int (hyperopt returns floats)
    - Actions are generated with 1-day shift for realistic execution
    - First window+1 rows will have NaN RSI and 'none' action
    """
    rsi_buy_threshold = params['rsi_buy_threshold']
    rsi_sell_threshold = params['rsi_sell_threshold']
    window = int(params['window'])
    
    data_copy = data.copy()
    
    # Calculate RSI
    data_copy['RSI'] = calculate_rsi(data_copy, window)
    data_copy['action'] = 'none'
    
    # Generate signals with 1-day shift
    # i=1 means we look at data[i-1] and data[i-2] to decide action at data[i]
    for i in range(1, len(data_copy)):
        if i < 2:
            continue
        
        current_rsi = data_copy['RSI'].iloc[i - 1]
        previous_rsi = data_copy['RSI'].iloc[i - 2]
        
        if pd.isna(current_rsi) or pd.isna(previous_rsi):
            continue
        
        data_copy.at[i, 'action'] = check_rsi_action(
            current_rsi=current_rsi,
            previous_rsi=previous_rsi,
            rsi_buy_threshold=rsi_buy_threshold,
            rsi_sell_threshold=rsi_sell_threshold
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
