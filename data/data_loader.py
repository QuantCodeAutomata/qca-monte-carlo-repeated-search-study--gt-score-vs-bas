"""
Data Loader for GT-Score Experiments

This module handles downloading and caching OHLCV data from yFinance
for the Monte Carlo and walk-forward validation experiments.

Data Requirements:
- Source: yFinance
- Interval: 1d (daily)
- Period: 2010-01-01 to 2024-12-31
- Fields: Open, High, Low, Close, Volume
- Price column: Close (unadjusted, as per supplementary code)
"""

import os
from pathlib import Path
from typing import Optional
import pandas as pd
import yfinance as yf
from datetime import datetime


# Data cache directory
CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def download_ticker_data(
    ticker: str,
    start_date: str = "2010-01-01",
    end_date: str = "2024-12-31",
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """
    Download daily OHLCV data for a single ticker from yFinance.
    
    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g., 'AAPL').
    start_date : str, default='2010-01-01'
        Start date in YYYY-MM-DD format.
    end_date : str, default='2024-12-31'
        End date in YYYY-MM-DD format.
    use_cache : bool, default=True
        If True, use cached data if available.
    
    Returns
    -------
    pd.DataFrame or None
        DataFrame with columns: Date, Open, High, Low, Close, Volume.
        Returns None if download fails.
    
    Notes
    -----
    - Data is cached as CSV in data/cache/ directory
    - Uses Close price (not Adj Close) per supplementary code
    - Missing data is forward-filled
    - Duplicates are removed
    """
    cache_file = CACHE_DIR / f"{ticker}_{start_date}_{end_date}.csv"
    
    # Check cache
    if use_cache and cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=['Date'])
            df['Date'] = pd.to_datetime(df['Date'])
            return df
        except Exception as e:
            print(f"Warning: Failed to load cache for {ticker}: {e}")
    
    # Download from yFinance
    try:
        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            interval='1d',
            progress=False,
            auto_adjust=False  # Keep unadjusted Close
        )
        
        if data.empty:
            print(f"Warning: No data downloaded for {ticker}")
            return None
        
        # Reset index to get Date as column
        df = data.reset_index()
        
        # Ensure we have required columns
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in df.columns for col in required_cols):
            print(f"Warning: Missing required columns for {ticker}")
            return None
        
        # Keep only required columns
        df = df[required_cols].copy()
        
        # Data cleaning per supplementary code
        df = df.sort_values('Date').drop_duplicates(subset='Date')
        
        # Forward-fill missing data
        df = df.fillna(method='ffill')
        
        # Drop any remaining NaN rows
        df = df.dropna()
        
        # Save to cache
        df.to_csv(cache_file, index=False)
        
        return df
    
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")
        return None


def download_multiple_tickers(
    tickers: list[str],
    start_date: str = "2010-01-01",
    end_date: str = "2024-12-31",
    use_cache: bool = True
) -> dict[str, pd.DataFrame]:
    """
    Download data for multiple tickers.
    
    Parameters
    ----------
    tickers : list of str
        List of ticker symbols.
    start_date : str, default='2010-01-01'
        Start date in YYYY-MM-DD format.
    end_date : str, default='2024-12-31'
        End date in YYYY-MM-DD format.
    use_cache : bool, default=True
        If True, use cached data if available.
    
    Returns
    -------
    dict of {str: pd.DataFrame}
        Dictionary mapping ticker to DataFrame.
        Tickers with download failures are excluded.
    """
    data_dict = {}
    failed_tickers = []
    
    print(f"Downloading data for {len(tickers)} tickers...")
    for ticker in tickers:
        df = download_ticker_data(ticker, start_date, end_date, use_cache)
        if df is not None and len(df) > 0:
            data_dict[ticker] = df
        else:
            failed_tickers.append(ticker)
    
    print(f"Successfully downloaded {len(data_dict)}/{len(tickers)} tickers")
    if failed_tickers:
        print(f"Failed tickers: {failed_tickers}")
    
    return data_dict


def get_train_test_split(
    df: pd.DataFrame,
    train_pct: float = 0.7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame into training and testing sets.
    
    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    train_pct : float, default=0.7
        Fraction of data for training (0 to 1).
    
    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        (train_data, test_data)
    
    Notes
    -----
    Per Monte Carlo experiment configuration:
    - Default train_pct = 0.7 (~70/30 split)
    - Approximately 2010-2018 train, 2018-2024 test
    """
    n = len(df)
    train_end = int(n * train_pct)
    
    train_data = df.iloc[:train_end].copy().reset_index(drop=True)
    test_data = df.iloc[train_end:].copy().reset_index(drop=True)
    
    return train_data, test_data
