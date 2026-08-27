"""
backtesting_engine.py - Complete Fixed Version
Returns clean JSON data for frontend rendering.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class HistoricalPosition:
    """Single position snapshot at a point in time."""
    date: datetime
    symbol: str
    shares: float
    purchase_price: float
    current_price: float
    market_value: float
    cost_basis: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    prediction_at_purchase: Optional[str] = None
    confidence_at_purchase: Optional[float] = None

@dataclass
class HistoricalTrade:
    """Single trade record."""
    entry_date: datetime
    exit_date: Optional[datetime]
    symbol: str
    shares: float
    entry_price: float
    exit_price: Optional[float]
    direction: str
    pnl: Optional[float]
    pnl_pct: Optional[float]
    entry_confidence: Optional[float] = None
    exit_confidence: Optional[float] = None
    entry_signal: Optional[str] = None
    exit_signal: Optional[str] = None
    is_open: bool = True

@dataclass
class BacktestResult:
    """Complete backtest results with all metrics."""
    symbol: str
    start_date: datetime
    end_date: datetime
    initial_shares: float
    initial_price: float
    initial_value: float
    final_shares: float
    final_price: float
    final_value: float
    total_return_pct: float
    annualized_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_win: float
    avg_loss: float
    best_trade: float
    worst_trade: float
    benchmark_return_pct: float
    excess_return_pct: float
    historical_positions: List[HistoricalPosition]
    trades: List[HistoricalTrade]
    price_history: List[float]
    dates: List[datetime]
    predictions: List[Dict]
    daily_returns: List[float]
    cumulative_returns: List[float]

    def to_dict(self):
        """Convert to JSON-serializable dict."""
        return {
            'symbol': self.symbol,
            'start_date': self.start_date.isoformat(),
            'end_date': self.end_date.isoformat(),
            'initial_shares': self.initial_shares,
            'initial_price': self.initial_price,
            'initial_value': self.initial_value,
            'final_shares': self.final_shares,
            'final_price': self.final_price,
            'final_value': self.final_value,
            'total_return_pct': self.total_return_pct,
            'annualized_return_pct': self.annualized_return_pct,
            'sharpe_ratio': self.sharpe_ratio,
            'max_drawdown_pct': self.max_drawdown_pct,
            'win_rate': self.win_rate,
            'profit_factor': self.profit_factor,
            'num_trades': self.num_trades,
            'avg_win': self.avg_win,
            'avg_loss': self.avg_loss,
            'best_trade': self.best_trade,
            'worst_trade': self.worst_trade,
            'benchmark_return_pct': self.benchmark_return_pct,
            'excess_return_pct': self.excess_return_pct,
            'historical_positions': [
                {
                    'date': p.date.isoformat(),
                    'symbol': p.symbol,
                    'shares': p.shares,
                    'purchase_price': p.purchase_price,
                    'current_price': p.current_price,
                    'market_value': p.market_value,
                    'cost_basis': p.cost_basis,
                    'unrealized_pnl': p.unrealized_pnl,
                    'unrealized_pnl_pct': p.unrealized_pnl_pct,
                    'prediction_at_purchase': p.prediction_at_purchase,
                    'confidence_at_purchase': p.confidence_at_purchase
                }
                for p in self.historical_positions
            ],
            'trades': [
                {
                    'entry_date': t.entry_date.isoformat(),
                    'exit_date': t.exit_date.isoformat() if t.exit_date else None,
                    'symbol': t.symbol,
                    'shares': t.shares,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'direction': t.direction,
                    'pnl': t.pnl,
                    'pnl_pct': t.pnl_pct,
                    'entry_confidence': t.entry_confidence,
                    'is_open': t.is_open
                }
                for t in self.trades
            ],
            'price_history': self.price_history,
            'dates': [d.isoformat() for d in self.dates],
            'cumulative_returns': self.cumulative_returns,
            'daily_returns': self.daily_returns
        }

# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

class BacktestingEngine:
    """Complete backtesting engine with historical position tracking."""

    def __init__(self, model_loader, data_fetcher, feature_engineer):
        self.model_loader = model_loader
        self.data_fetcher = data_fetcher
        self.feature_engineer = feature_engineer
        self.results = None

    def run_backtest(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        initial_shares: float = 100,
        asset_type: str = 'stock',
        exchange: str = 'binance',
        period: str = '5y',
        confidence_threshold: float = 0.5,
        trade_signal: str = 'both',
        position_sizing: str = 'confidence',
        max_position_pct: float = 0.5,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        transaction_cost_pct: float = 0.001,
        rebalance_frequency: str = 'daily'
    ) -> BacktestResult:
        """Run backtest and return structured data."""

        logger.info(f"Running backtest for {symbol} from {start_date} to {end_date}")

        # Fetch data
        df = self._fetch_historical_data(symbol, start_date, end_date, asset_type, exchange, period)

        if df is None or df.empty:
            raise ValueError(f"No data available for {symbol}")

        # Generate predictions
        predictions = self._generate_predictions(df)

        # Simulate trading
        result = self._simulate_trading(
            df, predictions, initial_shares, confidence_threshold,
            trade_signal, position_sizing, max_position_pct,
            stop_loss_pct, take_profit_pct, transaction_cost_pct,
            rebalance_frequency
        )

        self.results = result
        return result

    def _fetch_historical_data(self, symbol, start_date, end_date, asset_type, exchange, period):
        try:
            if asset_type == 'stock':
                df = self.data_fetcher.fetch_stock_data(symbol, period)
            else:
                df = self.data_fetcher.fetch_crypto_data(symbol, exchange)

            if df is None or df.empty:
                return None

            df['Date'] = pd.to_datetime(df['Date'])
            mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
            df = df[mask].copy()

            logger.info(f"Fetched {len(df)} days of data for {symbol}")
            return df

        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            return None

    def _generate_predictions(self, df: pd.DataFrame) -> List[Dict]:
        logger.info("Generating historical predictions...")

        predictions = []
        days_to_skip = 50

        for i in range(days_to_skip, len(df)):
            try:
                data_slice = df.iloc[:i+1].copy()
                features_df = self.feature_engineer.engineer_features(data_slice)

                horizons = [1, 3, 5, 10, 20]
                horizon_predictions = {}

                for horizon in horizons:
                    result = self.model_loader.predict(features_df, horizon=horizon)
                    if result and result.get('success', False):
                        horizon_predictions[horizon] = {
                            'prediction': result.get('prediction', 'HOLD'),
                            'probability_up': result.get('probability_up', 0.5),
                            'confidence': result.get('confidence', 0.0)
                        }

                predictions.append({
                    'date': df.iloc[i]['Date'],
                    'price': df.iloc[i]['Close'],
                    'horizons': horizon_predictions,
                    'regime': result.get('regime', 0) if result else 0
                })

            except Exception as e:
                predictions.append({
                    'date': df.iloc[i]['Date'],
                    'price': df.iloc[i]['Close'],
                    'horizons': {},
                    'regime': 0
                })

        logger.info(f"Generated {len(predictions)} predictions")
        return predictions

    def _get_best_signal(self, horizons: Dict, confidence_threshold: float) -> Optional[Dict]:
        if not horizons:
            return None

        weights = {1: 0.1, 3: 0.15, 5: 0.2, 10: 0.25, 20: 0.3}
        best_signal = None
        best_score = 0

        for horizon, pred in horizons.items():
            if pred['confidence'] < confidence_threshold:
                continue

            direction = 1 if pred['prediction'] == 'UP' else -1
            weight = weights.get(horizon, 0.2)
            score = pred['confidence'] * weight * direction

            if abs(score) > abs(best_score):
                best_score = score
                best_signal = pred

        return best_signal

    def _calculate_position_size(self, shares, cash, price, position_sizing, max_position_pct, confidence):
        total_value = shares * price + cash

        if position_sizing == 'fixed':
            pct = max_position_pct * 0.5
        elif position_sizing == 'confidence':
            pct = max_position_pct * confidence
        else:  # kelly
            kelly_fraction = (confidence - 0.5) * 2
            pct = max_position_pct * max(0, min(kelly_fraction, 0.5))

        return (total_value * pct) / price

    def _execute_trade(self, shares, cash, price, direction, trade_shares, prediction, transaction_cost_pct):
        trade = None

        if direction == 'BUY':
            cost = trade_shares * price * (1 + transaction_cost_pct)
            if cash >= cost:
                shares += trade_shares
                cash -= cost
                trade = HistoricalTrade(
                    entry_date=prediction['date'],
                    exit_date=None,
                    symbol='',
                    shares=trade_shares,
                    entry_price=price,
                    exit_price=None,
                    direction='BUY',
                    pnl=None,
                    pnl_pct=None,
                    entry_confidence=prediction['horizons'].get(5, {}).get('confidence', 0),
                    entry_signal='BUY',
                    is_open=True
                )
        else:  # SELL
            if shares >= trade_shares:
                shares -= trade_shares
                cash += trade_shares * price * (1 - transaction_cost_pct)
                trade = HistoricalTrade(
                    entry_date=prediction['date'],
                    exit_date=prediction['date'],
                    symbol='',
                    shares=trade_shares,
                    entry_price=price,
                    exit_price=price,
                    direction='SELL',
                    pnl=0,
                    pnl_pct=0,
                    entry_confidence=prediction['horizons'].get(5, {}).get('confidence', 0),
                    entry_signal='SELL',
                    is_open=False
                )

        return shares, cash, trade

    def _simulate_trading(
        self, df, predictions, initial_shares, confidence_threshold,
        trade_signal, position_sizing, max_position_pct,
        stop_loss_pct, take_profit_pct, transaction_cost_pct,
        rebalance_frequency
    ) -> BacktestResult:
        logger.info("Simulating trading...")

        shares = initial_shares
        cash = 0
        initial_price = df.iloc[0]['Close']
        initial_value = shares * initial_price

        historical_positions = []
        trades = []
        price_history = []
        dates = []
        daily_returns = []
        cumulative_returns = [1.0]

        rebalance_days = 1 if rebalance_frequency == 'daily' else 7 if rebalance_frequency == 'weekly' else 30

        for i, pred in enumerate(predictions):
            date = pred['date']
            price = pred['price']
            price_history.append(price)
            dates.append(date)

            best_signal = self._get_best_signal(pred['horizons'], confidence_threshold)

            # Check stop loss / take profit
            if stop_loss_pct or take_profit_pct:
                current_return = (price / initial_price - 1) * 100

                if stop_loss_pct and current_return < -stop_loss_pct:
                    shares, cash, trade = self._execute_trade(
                        shares, cash, price, 'SELL', shares, pred, transaction_cost_pct
                    )
                    if trade:
                        trades.append(trade)
                    continue

                if take_profit_pct and current_return > take_profit_pct:
                    shares, cash, trade = self._execute_trade(
                        shares, cash, price, 'SELL', shares * 0.5, pred, transaction_cost_pct
                    )
                    if trade:
                        trades.append(trade)

            # Check for new signals
            should_trade = False
            trade_shares = 0
            trade_direction = None

            if best_signal:
                signal = best_signal['prediction']
                confidence = best_signal['confidence']

                if signal == 'UP' and trade_signal in ['buy', 'both'] and confidence >= confidence_threshold:
                    trade_shares = self._calculate_position_size(
                        shares, cash, price, position_sizing, max_position_pct, confidence
                    )
                    if trade_shares > 0:
                        should_trade = True
                        trade_direction = 'BUY'

                elif signal == 'DOWN' and trade_signal in ['sell', 'both'] and confidence >= confidence_threshold:
                    trade_shares = shares * 0.5
                    if trade_shares > 0:
                        should_trade = True
                        trade_direction = 'SELL'

            if should_trade and trade_direction:
                shares, cash, trade = self._execute_trade(
                    shares, cash, price, trade_direction, trade_shares,
                    pred, transaction_cost_pct
                )
                if trade:
                    trades.append(trade)

            # Track position
            total_value = shares * price + cash
            historical_positions.append(HistoricalPosition(
                date=date,
                symbol=df.iloc[0]['Index'] if 'Index' in df.columns else 'Unknown',
                shares=shares,
                purchase_price=initial_price,
                current_price=price,
                market_value=shares * price,
                cost_basis=initial_price,
                unrealized_pnl=(price - initial_price) * shares,
                unrealized_pnl_pct=(price / initial_price - 1) * 100,
                prediction_at_purchase=best_signal['prediction'] if best_signal else None,
                confidence_at_purchase=best_signal['confidence'] if best_signal else None
            ))

            # Daily returns
            if i > 0:
                daily_return = (total_value / (price_history[i-1] * shares + cash)) - 1
                daily_returns.append(daily_return)
                cumulative_returns.append(cumulative_returns[-1] * (1 + daily_return))

        final_price = price_history[-1]
        final_value = shares * final_price + cash

        # Calculate all metrics
        return self._calculate_results(
            symbol=df.iloc[0]['Index'] if 'Index' in df.columns else 'Unknown',
            start_date=dates[0],
            end_date=dates[-1],
            initial_shares=initial_shares,
            initial_price=initial_price,
            initial_value=initial_value,
            final_shares=shares,
            final_price=final_price,
            final_value=final_value,
            historical_positions=historical_positions,
            trades=trades,
            price_history=price_history,
            dates=dates,
            predictions=predictions,
            daily_returns=daily_returns,
            cumulative_returns=cumulative_returns
        )

    def _calculate_results(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        initial_shares: float,
        initial_price: float,
        initial_value: float,
        final_shares: float,
        final_price: float,
        final_value: float,
        historical_positions: List[HistoricalPosition],
        trades: List[HistoricalTrade],
        price_history: List[float],
        dates: List[datetime],
        predictions: List[Dict],
        daily_returns: List[float],
        cumulative_returns: List[float]
    ) -> BacktestResult:
        """Calculate all performance metrics."""

        # Total return
        total_return_pct = (final_value / initial_value - 1) * 100

        # Annualized return
        days = (end_date - start_date).days
        if days > 0:
            annualized_return_pct = (1 + total_return_pct / 100) ** (365 / days) - 1
            annualized_return_pct *= 100
        else:
            annualized_return_pct = 0

        # Sharpe ratio
        if daily_returns:
            mean_return = np.mean(daily_returns)
            std_return = np.std(daily_returns)
            sharpe_ratio = (mean_return * np.sqrt(252) / std_return) if std_return > 0 else 0
        else:
            sharpe_ratio = 0

        # Max drawdown
        equity_curve = [p.market_value for p in historical_positions]
        if equity_curve:
            peak = equity_curve[0]
            max_drawdown_pct = 0
            for eq in equity_curve:
                if eq > peak:
                    peak = eq
                drawdown = (peak - eq) / peak * 100 if peak > 0 else 0
                if drawdown > max_drawdown_pct:
                    max_drawdown_pct = drawdown
        else:
            max_drawdown_pct = 0

        # Trade statistics
        closed_trades = [t for t in trades if not t.is_open and t.pnl is not None]
        if closed_trades:
            winning_trades = [t for t in closed_trades if t.pnl > 0]
            losing_trades = [t for t in closed_trades if t.pnl < 0]

            win_rate = len(winning_trades) / len(closed_trades) if closed_trades else 0

            avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0
            avg_loss = np.mean([abs(t.pnl) for t in losing_trades]) if losing_trades else 0

            profit_factor = (sum(t.pnl for t in winning_trades) /
                           abs(sum(t.pnl for t in losing_trades))) if losing_trades and sum(t.pnl for t in losing_trades) != 0 else 0

            best_trade = max(t.pnl for t in closed_trades) if closed_trades else 0
            worst_trade = min(t.pnl for t in closed_trades) if closed_trades else 0
            num_trades = len(closed_trades)
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
            best_trade = 0
            worst_trade = 0
            num_trades = len(trades)

        # Benchmark
        benchmark_return_pct = (final_price / initial_price - 1) * 100
        excess_return_pct = total_return_pct - benchmark_return_pct

        return BacktestResult(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            initial_shares=initial_shares,
            initial_price=initial_price,
            initial_value=initial_value,
            final_shares=final_shares,
            final_price=final_price,
            final_value=final_value,
            total_return_pct=total_return_pct,
            annualized_return_pct=annualized_return_pct,
            sharpe_ratio=sharpe_ratio,
            max_drawdown_pct=max_drawdown_pct,
            win_rate=win_rate,
            profit_factor=profit_factor,
            num_trades=num_trades,
            avg_win=avg_win,
            avg_loss=avg_loss,
            best_trade=best_trade,
            worst_trade=worst_trade,
            benchmark_return_pct=benchmark_return_pct,
            excess_return_pct=excess_return_pct,
            historical_positions=historical_positions,
            trades=trades,
            price_history=price_history,
            dates=dates,
            predictions=predictions,
            daily_returns=daily_returns,
            cumulative_returns=cumulative_returns
        )