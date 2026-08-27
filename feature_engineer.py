"""
Feature engineering for predictions - Complete version matching training
"""
import pandas as pd
import numpy as np
from datetime import datetime
import json
from pathlib import Path

class FeatureEngineer:
    """Replicate the feature engineering from training."""

    def __init__(self, feature_names_path: Path = None):
        self.feature_names = None
        if feature_names_path:
            with open(feature_names_path, 'r') as f:
                self.feature_names = json.load(f)

    def engineer_features(self, df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
        """
        Apply feature engineering AND return the processed data.
        """
        # Ensure data is sorted
        df = df.sort_values('Date').copy()

        # Store original index name for later
        index_name = df['Index'].iloc[0] if 'Index' in df.columns else 'UNKNOWN'

        # === Basic Returns ===
        df['ret_1d'] = df['Adj Close'].pct_change(1)
        df['ret_5d'] = df['Adj Close'].pct_change(5)
        df['ret_10d'] = df['Adj Close'].pct_change(10)
        df['ret_20d'] = df['Adj Close'].pct_change(20)

        # === Moving Average Ratios ===
        for window in [5, 10, 20, 50, 200]:
            ma = df['Adj Close'].rolling(window=window, min_periods=1).mean()
            df[f'price_to_ma_{window}'] = df['Adj Close'] / ma - 1

        # === Volatility ===
        daily_ret = df['Adj Close'].pct_change()
        df['volatility_10d'] = daily_ret.rolling(10, min_periods=1).std()
        df['volatility_20d'] = daily_ret.rolling(20, min_periods=1).std()
        df['volatility_60d'] = daily_ret.rolling(60, min_periods=1).std()

        # === RSI ===
        df['rsi_14'] = self._calculate_rsi(df['Adj Close'], 14)

        # === MACD ===
        ema_12 = df['Adj Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Adj Close'].ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, adjust=False).mean()
        df['macd_pct'] = macd / df['Adj Close']
        df['macd_signal_pct'] = signal / df['Adj Close']
        df['macd_hist_pct'] = (macd - signal) / df['Adj Close']

        # === Intraday Features ===
        df['intraday_return'] = df['Close'] / df['Open'] - 1
        df['daily_range'] = (df['High'] - df['Low']) / df['Close']
        df['gap_from_prev_close'] = df['Open'] / df['Close'].shift(1) - 1

        # === Distance from 252-day high ===
        rolling_high_252 = df['Adj Close'].rolling(252, min_periods=1).max()
        df['distance_from_252d_high'] = df['Adj Close'] / rolling_high_252 - 1

        # === Volume Features ===
        df['volume_change_1d'] = df['Volume'].pct_change()
        volume_ma20 = df['Volume'].rolling(20, min_periods=1).mean()
        df['volume_to_ma20'] = df['Volume'] / volume_ma20

        # === Microstructure Features ===
        df['close_position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'] + 1e-9)
        df['open_position'] = (df['Open'] - df['Low']) / (df['High'] - df['Low'] + 1e-9)
        df['price_efficiency'] = abs(df['Close'] - df['Open']) / (df['High'] - df['Low'] + 1e-9)

        # === Candlestick Patterns ===
        df['bullish_engulfing'] = ((df['Close'] > df['Open']) &
                                   (df['Close'].shift(1) < df['Open'].shift(1)) &
                                   (df['Close'] > df['Open'].shift(1)) &
                                   (df['Open'] < df['Close'].shift(1))).astype(int)
        df['bearish_engulfing'] = ((df['Close'] < df['Open']) &
                                   (df['Close'].shift(1) > df['Open'].shift(1)) &
                                   (df['Close'] < df['Open'].shift(1)) &
                                   (df['Open'] > df['Close'].shift(1))).astype(int)
        df['doji'] = (abs(df['Close'] - df['Open']) / (df['High'] - df['Low'] + 1e-9) < 0.1).astype(int)

        # === Multi-timeframe Features ===
        df['vol_ratio_weekly'] = df['volatility_10d'] / (df['volatility_20d'] + 1e-9)
        df['vol_ratio_monthly'] = df['volatility_20d'] / (df['volatility_60d'] + 1e-9)

        # === Advanced Indicators ===
        df['adx'] = self._calculate_adx(df, 14)
        df['donchian_position'] = self._calculate_donchian(df, 20)
        df['keltner_position'] = self._calculate_keltner(df, 20)
        df['bb_position'], df['bb_width'] = self._calculate_bollinger(df, 20)

        # === Regime Features ===
        df['vol_10d'] = daily_ret.rolling(10, min_periods=1).std()
        df['vol_30d'] = daily_ret.rolling(30, min_periods=1).std()
        df['vol_60d'] = daily_ret.rolling(60, min_periods=1).std()
        df['vol_ratio_10_30'] = df['vol_10d'] / (df['vol_30d'] + 1e-9)
        df['vol_ratio_30_60'] = df['vol_30d'] / (df['vol_60d'] + 1e-9)
        df['trend_strength'] = df['adx'] / 100
        df['trend_direction'] = np.sign(df['Adj Close'] - df['Adj Close'].rolling(50, min_periods=1).mean())

        # Volatility percentile
        df['vol_percentile'] = df['vol_30d'].rolling(252, min_periods=1).rank(pct=True)
        df['vol_regime_high'] = (df['vol_percentile'] > 0.8).astype(int)
        df['vol_regime_low'] = (df['vol_percentile'] < 0.2).astype(int)

        # === Regime Classification ===
        df['regime'] = np.select(
            [(df['vol_ratio_10_30'] > 1.5) & (df['adx'] > 25),
             (df['vol_ratio_10_30'] > 1.5) & (df['adx'] <= 25),
             (df['vol_ratio_10_30'] <= 1.5) & (df['adx'] > 25),
             (df['vol_ratio_10_30'] <= 1.5) & (df['adx'] <= 25)],
            [3, 2, 1, 0],
            default=0
        )

        # === Time Features ===
        df['day_of_week'] = pd.to_datetime(df['Date']).dt.dayofweek
        df['month'] = pd.to_datetime(df['Date']).dt.month
        df['quarter'] = pd.to_datetime(df['Date']).dt.quarter
        df['year'] = pd.to_datetime(df['Date']).dt.year

        # Cyclical encoding
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Days until month/quarter end
        df['days_until_month_end'] = (pd.to_datetime(df['Date']).dt.days_in_month -
                                      pd.to_datetime(df['Date']).dt.day)
        df['days_until_quarter_end'] = (df['quarter'] * 3).map({
            1: 90, 2: 180, 3: 270, 4: 365
        }) - pd.to_datetime(df['Date']).dt.dayofyear

        # YTD performance
        df['ytd_return'] = df.groupby('year')['Adj Close'].transform(
            lambda x: x / x.iloc[0] - 1 if len(x) > 0 else 0
        )

        # Month start/end flags
        df['is_month_start'] = pd.to_datetime(df['Date']).dt.is_month_start.astype(int)
        df['is_month_end'] = pd.to_datetime(df['Date']).dt.is_month_end.astype(int)

        # === Interaction Features ===
        df['price_volume_corr'] = df['Close'].pct_change().rolling(10, min_periods=1).corr(df['Volume'].pct_change())
        df['vol_momentum'] = df['vol_10d'] * df['Close'].pct_change(10)
        df['vol_momentum_ratio'] = df['vol_momentum'] / (df['vol_10d'] + 1e-9)

        # RSI divergence
        rsi_14 = df['rsi_14']
        df['rsi_divergence'] = df['Close'].pct_change(5) - rsi_14.pct_change(5)
        df['rsi_ma_diff'] = rsi_14 - rsi_14.rolling(10, min_periods=1).mean()  # <-- This was missing!

        # MACD divergence
        df['macd_divergence'] = macd - signal

        # Price-volume ratio
        df['price_volume_ratio'] = df['Adj Close'] / (df['Volume'] + 1e-9)
        df['price_volume_ratio_ma'] = df['price_volume_ratio'] / df['price_volume_ratio'].rolling(20, min_periods=1).mean()

        # Trend-volatility interaction
        df['trend_volatility'] = df['adx'] * df['vol_10d']

        # Moving average crossings
        ma_20 = df['Adj Close'].rolling(20, min_periods=1).mean()
        ma_50 = df['Adj Close'].rolling(50, min_periods=1).mean()
        df['ma_cross'] = ((ma_20 > ma_50) & (ma_20.shift(1) <= ma_50.shift(1))).astype(int)
        df['ma_cross_negative'] = ((ma_20 < ma_50) & (ma_20.shift(1) >= ma_50.shift(1))).astype(int)

        # === Fill NaN values ===
        df = df.fillna(0)
        df = df.replace([np.inf, -np.inf], 0)

        # === One-hot encode Index (if needed for prediction) ===
        # This is handled in the model_loader, but we keep the column
        if 'Index' in df.columns:
            # Keep the original Index column for reference
            df['Index_original'] = df['Index']

        return df

    def _calculate_rsi(self, prices, window=14):
        """Calculate RSI."""
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window, min_periods=1).mean()
        avg_loss = loss.rolling(window, min_periods=1).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        return 100 - (100 / (1 + rs))

    def _calculate_adx(self, df, period=14):
        """Calculate ADX (simplified)."""
        high, low, close = df['High'], df['Low'], df['Close']
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period, min_periods=1).mean()
        up_move = high - high.shift()
        down_move = low.shift() - low
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        plus_di = 100 * pd.Series(plus_dm).rolling(period, min_periods=1).mean() / (atr + 1e-9)
        minus_di = 100 * pd.Series(minus_dm).rolling(period, min_periods=1).mean() / (atr + 1e-9)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
        return dx.rolling(period, min_periods=1).mean().fillna(0)

    def _calculate_donchian(self, df, period=20):
        """Calculate Donchian Channel position."""
        high = df['High'].rolling(period, min_periods=1).max()
        low = df['Low'].rolling(period, min_periods=1).min()
        return (df['Close'] - low) / (high - low + 1e-9)

    def _calculate_keltner(self, df, period=20):
        """Calculate Keltner Channel position."""
        typical = (df['High'] + df['Low'] + df['Close']) / 3
        atr = (df['High'] - df['Low']).rolling(period, min_periods=1).mean()
        lower = typical.rolling(period, min_periods=1).mean() - (2 * atr)
        upper = typical.rolling(period, min_periods=1).mean() + (2 * atr)
        return (df['Close'] - lower) / (upper - lower + 1e-9)

    def _calculate_bollinger(self, df, period=20):
        """Calculate Bollinger Bands position and width."""
        ma = df['Close'].rolling(period, min_periods=1).mean()
        std = df['Close'].rolling(period, min_periods=1).std()
        upper = ma + (2 * std)
        lower = ma - (2 * std)
        position = (df['Close'] - lower) / (upper - lower + 1e-9)
        width = (upper - lower) / (ma + 1e-9)
        return position.fillna(0), width.fillna(0)