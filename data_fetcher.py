"""
Data fetching for stocks and cryptocurrencies
"""
import numpy as np
import pandas as pd
import yfinance as yf
import ccxt
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataFetcher:
    """Fetch market data for stocks and cryptocurrencies."""

    def __init__(self):
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes

        # Define exchange fallback order for crypto
        self.exchange_fallback_order = ['binance', 'coinbase', 'kraken', 'bybit']

        # Track failed exchanges to avoid repeated attempts
        self.failed_exchanges = set()
        self.failure_timestamp = {}

    def fetch_stock_data(self, symbol: str, period: str = '2y') -> pd.DataFrame:
        """
        Fetch stock data using yfinance.

        Args:
            symbol: Stock ticker (e.g., 'AAPL', 'TSLA')
            period: Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')

        Returns:
            DataFrame with OHLCV data
        """
        try:
            cache_key = f"stock_{symbol}_{period}"
            if cache_key in self.cache:
                cached_data, timestamp = self.cache[cache_key]
                if (datetime.now() - timestamp).seconds < self.cache_ttl:
                    logger.info(f"Using cached stock data for {symbol}")
                    return cached_data.copy()

            logger.info(f"Fetching stock data for {symbol}")
            ticker = yf.Ticker(symbol)

            # Get historical data
            df = ticker.history(period=period)

            if df.empty:
                raise ValueError(f"No data found for symbol: {symbol}")

            # Reset index to get Date as column
            df = df.reset_index()

            # Handle different column naming conventions
            if 'Date' in df.columns:
                pass  # Already has Date column
            elif 'datetime' in df.columns:
                df.rename(columns={'datetime': 'Date'}, inplace=True)
            else:
                # If no date column, use index
                df['Date'] = df.index

            df.rename(columns={
                'Open': 'Open',
                'High': 'High',
                'Low': 'Low',
                'Close': 'Close',
                'Volume': 'Volume'
            }, inplace=True)

            # Ensure we have 'Adj Close' (use Close if not available)
            if 'Adj Close' not in df.columns:
                df['Adj Close'] = df['Close']

            # Add Index column
            df['Index'] = symbol

            # Sort by date
            df = df.sort_values('Date').reset_index(drop=True)

            # Cache the result
            self.cache[cache_key] = (df.copy(), datetime.now())

            logger.info(f"Successfully fetched {len(df)} rows for {symbol}")
            return df

        except Exception as e:
            logger.error(f"Error fetching stock data for {symbol}: {e}")
            raise

    # Add to data_fetcher.py
    def fetch_crypto_data(self, symbol: str, exchange: str = 'binance',
                          timeframe: str = '1d', limit: int = 500) -> pd.DataFrame:
        """
        Fetch cryptocurrency data with proper handling of small prices.
        """
        try:
            cache_key = f"crypto_{symbol}_{exchange}_{timeframe}"
            if cache_key in self.cache:
                cached_data, timestamp = self.cache[cache_key]
                if (datetime.now() - timestamp).seconds < self.cache_ttl:
                    return cached_data.copy()

            logger.info(f"Fetching crypto data for {symbol} from {exchange}")

            # Get exchange instance
            exchange_class = getattr(ccxt, exchange)
            exchange_instance = exchange_class({
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'},
                'timeout': 30000,
            })

            # Fetch OHLCV data
            ohlcv = exchange_instance.fetch_ohlcv(symbol, timeframe, limit=limit)

            if not ohlcv:
                raise ValueError(f"No data found for symbol: {symbol} on {exchange}")

            # Convert to DataFrame with proper float precision
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['Adj Close'] = df['Close']
            df['Index'] = symbol.replace('/', '_')

            # Keep only needed columns with proper precision
            df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Index']]

            # Convert to float64 for precision
            for col in ['Open', 'High', 'Low', 'Close', 'Adj Close']:
                df[col] = df[col].astype(np.float64)

            # Cache the result
            self.cache[cache_key] = (df.copy(), datetime.now())

            logger.info(f"Successfully fetched {len(df)} rows for {symbol} from {exchange}")
            return df

        except Exception as e:
            logger.error(f"Error fetching crypto data for {symbol}: {e}")
            raise

    def _get_exchanges_to_try(self, preferred_exchange: str) -> List[str]:
        """Get ordered list of exchanges to try."""
        # Start with the preferred exchange
        exchanges = [preferred_exchange]

        # Add fallbacks in order, avoiding duplicates
        for ex in self.exchange_fallback_order:
            if ex not in exchanges:
                exchanges.append(ex)

        return exchanges

    def _is_exchange_failed(self, exchange: str) -> bool:
        """Check if an exchange has recently failed."""
        if exchange not in self.failure_timestamp:
            return False

        # If failed more than 5 minutes ago, try again
        if (datetime.now() - self.failure_timestamp[exchange]).seconds > 300:
            self._clear_exchange_failure(exchange)
            return False

        return True

    def _mark_exchange_failed(self, exchange: str):
        """Mark an exchange as failed to avoid repeated attempts."""
        self.failure_timestamp[exchange] = datetime.now()
        self.failed_exchanges.add(exchange)
        logger.info(f"Marked {exchange} as failed until {self.failure_timestamp[exchange] + timedelta(seconds=300)}")

    def _clear_exchange_failure(self, exchange: str):
        """Clear failure status for an exchange."""
        if exchange in self.failed_exchanges:
            self.failed_exchanges.remove(exchange)
        if exchange in self.failure_timestamp:
            del self.failure_timestamp[exchange]

    def fetch_latest_price(self, symbol: str, asset_type: str = 'stock',
                           exchange: str = 'binance') -> Dict:
        """
        Fetch the latest price for a symbol.
        """
        try:
            if asset_type == 'stock':
                ticker = yf.Ticker(symbol)
                data = ticker.history(period='1d')
                if not data.empty:
                    latest = data.iloc[-1]
                    return {
                        'symbol': symbol,
                        'price': float(latest['Close']),
                        'open': float(latest['Open']),
                        'high': float(latest['High']),
                        'low': float(latest['Low']),
                        'volume': float(latest['Volume']),
                        'timestamp': datetime.now().isoformat()
                    }
            else:
                # Try multiple exchanges for crypto price
                exchanges_to_try = self._get_exchanges_to_try(exchange)
                for ex in exchanges_to_try:
                    try:
                        exchange_class = getattr(ccxt, ex)
                        exchange_instance = exchange_class({
                            'enableRateLimit': True,
                            'timeout': 10000,
                        })
                        ticker = exchange_instance.fetch_ticker(symbol)
                        return {
                            'symbol': symbol,
                            'price': float(ticker['last'] or ticker['close']),
                            'open': float(ticker['open']),
                            'high': float(ticker['high']),
                            'low': float(ticker['low']),
                            'volume': float(ticker['volume']),
                            'exchange': ex,
                            'timestamp': datetime.now().isoformat()
                        }
                    except Exception as e:
                        logger.warning(f"Failed to get price from {ex}: {e}")
                        continue
                raise Exception(f"Failed to fetch price from all exchanges")
        except Exception as e:
            logger.error(f"Error fetching latest price for {symbol}: {e}")
            return None

    def get_supported_symbols(self, asset_type: str = 'stock') -> List[str]:
        """Get list of supported symbols."""
        if asset_type == 'stock':
            # Common US stocks
            return ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'VTI', 'SPY']
        else:
            # Common crypto pairs
            return ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'SOL/USDT', 'XRP/USDT', 'ADA/USDT']

    def clear_cache(self):
        """Clear all cached data."""
        self.cache.clear()
        logger.info("Cache cleared")