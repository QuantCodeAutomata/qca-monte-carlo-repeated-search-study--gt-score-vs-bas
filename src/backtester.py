"""
Backtester for Trading Strategies

Implements a simple backtester that simulates trading based on buy/sell signals
and calculates portfolio performance metrics.

Execution Model:
- Long-only positions
- Buy/sell at close price
- Full portfolio allocation on each trade
- No transaction costs in base backtest (added in sensitivity analysis)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime


def run_backtest(
    signals: pd.DataFrame,
    initial_capital: float = 10000.0,
    transaction_cost_bps: float = 0.0
) -> Dict:
    """
    Run backtest on trading signals and calculate performance metrics.
    
    Parameters
    ----------
    signals : pd.DataFrame
        DataFrame with columns: Date, Close, action
        action values: 'buy', 'sell', or 'none'
    initial_capital : float, default=10000.0
        Starting portfolio value.
    transaction_cost_bps : float, default=0.0
        Transaction cost in basis points per trade (one-way).
        E.g., 10.0 means 10 bps = 0.1% per trade.
    
    Returns
    -------
    dict
        Backtest results containing:
        - total_percentage_gain: Total return (%)
        - total_amount_of_money_made: Dollar P&L
        - total_trades: Number of completed trades
        - trades_history: List of trade records
        - portfolio_values_over_time: List of {date_time, value, stock_value}
        - final_value: Final portfolio value
        - initial_value: Initial portfolio value
    
    Notes
    -----
    Trading Logic:
    - Long-only: buy on 'buy' signal, hold until 'sell' signal
    - Position sizing: 100% of capital
    - Execution: trades execute at Close price on signal day
    - Transaction costs applied symmetrically to buys and sells
    """
    portfolio_value = initial_capital
    cash = initial_capital
    shares = 0
    in_position = False
    
    trades_history = []
    portfolio_values = []
    
    buy_price = None
    buy_date = None
    trade_count = 0
    
    # Track buy-and-hold benchmark value
    initial_stock_price = signals['Close'].iloc[0]
    benchmark_shares = initial_capital / initial_stock_price
    
    for idx, row in signals.iterrows():
        current_date = row['Date'] if 'Date' in signals.columns else idx
        current_price = row['Close']
        action = row['action']
        
        # Update current portfolio value
        if in_position:
            portfolio_value = shares * current_price
        else:
            portfolio_value = cash
        
        # Calculate buy-and-hold benchmark value
        stock_value = benchmark_shares * current_price
        
        # Record portfolio value
        portfolio_values.append({
            'date_time': pd.to_datetime(current_date),
            'value': portfolio_value,
            'stock_value': stock_value
        })
        
        # Execute trades
        if action == 'buy' and not in_position:
            # Buy: invest all cash
            transaction_cost = cash * (transaction_cost_bps / 10000.0)
            cash_after_cost = cash - transaction_cost
            shares = cash_after_cost / current_price
            buy_price = current_price
            buy_date = current_date
            in_position = True
            cash = 0
        
        elif action == 'sell' and in_position:
            # Sell: liquidate all shares
            cash = shares * current_price
            transaction_cost = cash * (transaction_cost_bps / 10000.0)
            cash -= transaction_cost
            
            # Record trade
            profit_loss = cash - initial_capital if trade_count == 0 else cash - (buy_price * shares * (1 - transaction_cost_bps / 10000.0))
            profit_loss_percent = (current_price - buy_price) / buy_price * 100
            
            trades_history.append({
                'buy_date': buy_date,
                'sell_date': current_date,
                'buy_price': buy_price,
                'sell_price': current_price,
                'shares': shares,
                'profit_loss': profit_loss,
                'profit_loss_percent': profit_loss_percent
            })
            
            shares = 0
            in_position = False
            trade_count += 1
    
    # Close any open position at end
    if in_position:
        final_price = signals['Close'].iloc[-1]
        cash = shares * final_price
        transaction_cost = cash * (transaction_cost_bps / 10000.0)
        cash -= transaction_cost
        
        profit_loss_percent = (final_price - buy_price) / buy_price * 100
        
        trades_history.append({
            'buy_date': buy_date,
            'sell_date': signals.iloc[-1]['Date'] if 'Date' in signals.columns else signals.index[-1],
            'buy_price': buy_price,
            'sell_price': final_price,
            'shares': shares,
            'profit_loss': cash - initial_capital,
            'profit_loss_percent': profit_loss_percent
        })
        
        trade_count += 1
        portfolio_value = cash
        in_position = False
    
    # Calculate final metrics
    final_value = portfolio_value
    total_return_pct = (final_value - initial_capital) / initial_capital * 100
    total_pnl = final_value - initial_capital
    
    return {
        'total_percentage_gain': total_return_pct,
        'total_amount_of_money_made': total_pnl,
        'total_trades': len(trades_history),
        'trades_history': trades_history,
        'portfolio_values_over_time': portfolio_values,
        'final_value': final_value,
        'initial_value': initial_capital
    }
