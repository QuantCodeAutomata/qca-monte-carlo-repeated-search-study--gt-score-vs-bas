"""
Ticker List for GT-Score Experiments

This module defines the exact set of 50 S&P 500 companies used in the
Monte Carlo and walk-forward validation experiments, extracted from
the supplementary repository at https://github.com/shep-analytics/gt_score
"""

# Top 50 S&P 500 companies by market capitalization (as of 2024)
# Extracted from supplementary code: data/asset_list.py::SP500_TOP_100[:50]
TOP_50_SP500 = [
    # Top 10 - Mega caps
    'AAPL',   # Apple
    'MSFT',   # Microsoft
    'GOOGL',  # Alphabet Class A
    'AMZN',   # Amazon
    'NVDA',   # NVIDIA
    'META',   # Meta Platforms
    'BRK-B',  # Berkshire Hathaway
    'TSLA',   # Tesla
    'UNH',    # UnitedHealth
    'LLY',    # Eli Lilly
    
    # 11-20
    'JPM',    # JPMorgan Chase
    'V',      # Visa
    'XOM',    # Exxon Mobil
    'JNJ',    # Johnson & Johnson
    'MA',     # Mastercard
    'AVGO',   # Broadcom
    'PG',     # Procter & Gamble
    'HD',     # Home Depot
    'CVX',    # Chevron
    'MRK',    # Merck
    
    # 21-30
    'COST',   # Costco
    'ABBV',   # AbbVie
    'PEP',    # PepsiCo
    'KO',     # Coca-Cola
    'ADBE',   # Adobe
    'WMT',    # Walmart
    'MCD',    # McDonald's
    'CRM',    # Salesforce
    'CSCO',   # Cisco
    'BAC',    # Bank of America
    
    # 31-40
    'TMO',    # Thermo Fisher
    'ACN',    # Accenture
    'NFLX',   # Netflix
    'AMD',    # AMD
    'LIN',    # Linde
    'ABT',    # Abbott Labs
    'ORCL',   # Oracle
    'DHR',    # Danaher
    'INTC',   # Intel
    'DIS',    # Disney
    
    # 41-50
    'WFC',    # Wells Fargo
    'VZ',     # Verizon
    'PM',     # Philip Morris
    'INTU',   # Intuit
    'CMCSA',  # Comcast
    'NKE',    # Nike
    'RTX',    # RTX Corp (Raytheon)
    'TXN',    # Texas Instruments
    'IBM',    # IBM
    'QCOM',   # Qualcomm
]


def get_ticker_list() -> list[str]:
    """
    Get the list of tickers used in experiments.
    
    Returns
    -------
    list of str
        List of 50 S&P 500 ticker symbols.
    """
    return TOP_50_SP500.copy()
