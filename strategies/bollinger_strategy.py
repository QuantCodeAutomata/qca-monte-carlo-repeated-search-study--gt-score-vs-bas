"""
Bollinger Bands Strategy

Implements the Bollinger Bands trading strategy exactly as specified in the
supplementary repository at https://github.com/shep-analytics/gt_score

Strategy Logic:
- Calculate rolling mean and upper/lower bands with optimizable parameters
- Generate buy signal when price crosses below lower band
- Generate sell signal when price crosses above upper band
- Execution: close-to-close with 1-day shift

Parameter Space (extracted from supplementary code):
- window: [10, 50] (integer, rolling window for mean and std dev)
- num_std_dev: [1.0, 3.0] (float, number of standard deviations for bands)
"""

import pandas as pd
import numpy as np
from typing import Dict


# Parameter bounds for optimization
PARAM_BOUNDS = {
    'window': (10, 50),
    'num_std_dev': (1.0, 3.0)
}


def calculate_bollinger_bands(
    data: pd.DataFrame,
    window: int = 20,
    num_std_dev: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Bollinger Bands.
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data with 'Close' column.
    window : int, default=20
        Rolling window for mean and standard deviation.
    num_std_dev : float, default=2.0
        Number of standard deviations for band width.
    
    Returns
    -------
    tuple of (pd.Series, pd.Series, pd.Series)
        (rolling_mean, upper_band, lower_band)
    
    Notes
    -----
    Bollinger Bands formula:
    1. rolling_mean = SMA(Close, window)
    2. rolling_std = StdDev(Close, window)
    3. upper_band = rolling_mean + (num_std_dev * rolling_std)
    4. lower_band = rolling_mean - (num_std_dev * rolling_std)
    """
    rolling_mean = data['Close'].rolling(window=window).mean()
    rolling_std = data['Close'].rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * num_std_dev)
    lower_band = rolling_mean - (rolling_std * num_std_dev)
    
    return rolling_mean, upper_band, lower_band


def check_bollinger_action(
    current_close: float,
    upper_band: float,
    lower_band: float,
    previous_close: float,
    previous_upper_band: float,
    previous_lower_band: float
) -> str:
    """
    Determine trading action based on Bollinger Band crossover.
    
    Parameters
    ----------
    current_close : float
        Close price at current time.
    upper_band : float
        Upper band value at current time.
    lower_band : float
        Lower band value at current time.
    previous_close : float
        Close price at previous time.
    previous_upper_band : float
        Upper band value at previous time.
    previous_lower_band : float
        Lower band value at previous time.
    
    Returns
    -------
    str
        'buy', 'sell', or 'none'
    
    Notes
    -----
    Signal Logic (from supplementary code):
    - Buy: price crosses below lower band (previous >= lower, current < lower)
    - Sell: price crosses above upper band (previous <= upper, current > upper)
    """
    if current_close < lower_band and previous_close >= previous_lower_band:
        return 'buy'
    elif current_close > upper_band and previous_close <= previous_upper_band:
        return 'sell'
    return 'none'


def generate_signals(
    data: pd.DataFrame,
    params: Dict[str, float]
) -> pd.DataFrame:
    """
    Generate Bollinger Bands trading signals for given parameters.
    
    Parameters
    ----------
    data : pd.DataFrame
        Price data with columns: Date, Open, High, Low, Close, Volume.
    params : dict
        Strategy parameters with keys:
        - window: int or float (will be cast to int)
        - num_std_dev: float
    
    Returns
    -------
    pd.DataFrame
        Original data with added columns:
        - Rolling Mean: Simple moving average
        - Upper Band: Upper Bollinger Band
        - Lower Band: Lower Bollinger Band
        - action: 'buy', 'sell', or 'none'
    
    Notes
    -----
    Per supplementary code:
    - Window parameter must be cast to int (hyperopt returns floats)
    - Actions are generated with 1-day shift for realistic execution
    - First window rows will have NaN bands and 'none' action
    """
    window = int(params.get('window', 20))
    num_std_dev = float(params.get('num_std_dev', 2.0))
    
    data_copy = data.copy()
    
    # Calculate Bollinger Bands
    data_copy['Rolling Mean'], data_copy['Upper Band'], data_copy['Lower Band'] = \
        calculate_bollinger_bands(data_copy, window, num_std_dev)
    
    data_copy['action'] = 'none'
    
    # Generate signals with 1-day shift
    # Start from i=2 to have both current and previous values
    for i in range(2, len(data_copy)):
        current_close = data_copy['Close'].iloc[i - 1]
        upper_band = data_copy['Upper Band'].iloc[i - 1]
        lower_band = data_copy['Lower Band'].iloc[i - 1]
        previous_close = data_copy['Close'].iloc[i - 2]
        previous_upper_band = data_copy['Upper Band'].iloc[i - 2]
        previous_lower_band = data_copy['Lower Band'].iloc[i - 2]
        
        if pd.isna(current_close) or pd.isna(upper_band) or pd.isna(lower_band) or \
           pd.isna(previous_close) or pd.isna(previous_upper_band) or pd.isna(previous_lower_band):
            continue
        
        data_copy.at[i, 'action'] = check_bollinger_action(
            current_close=current_close,
            upper_band=upper_band,
            lower_band=lower_band,
            previous_close=previous_close,
            previous_upper_band=previous_upper_band,
            previous_lower_band=previous_lower_band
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
