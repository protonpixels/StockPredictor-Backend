"""
portfolio_predictor.py - COMPLETE FIX
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PortfolioPredictor:
    """
    Predicts portfolio value changes using the multi-horizon model.
    """

    def __init__(self, model_loader, data_fetcher, feature_engineer):
        self.model_loader = model_loader
        self.data_fetcher = data_fetcher
        self.feature_engineer = feature_engineer
        self.horizons = [1, 3, 5, 10, 20]
        self.regime_labels = {
            0: 'Low Vol / Low Trend',
            1: 'Low Vol / High Trend',
            2: 'High Vol / Low Trend',
            3: 'High Vol / High Trend'
        }

    def predict_portfolio_value(
        self,
        symbol: str,
        shares: float,
        asset_type: str = 'stock',
        exchange: str = 'binance',
        period: str = '1y',
        include_confidence_bands: bool = True
    ) -> Dict:
        """
        Predict portfolio value over multiple horizons.
        """
        try:
            logger.info(f"Predicting portfolio for {symbol} ({asset_type})")

            # Get current price and historical data
            current_data = self._get_current_data(symbol, asset_type, exchange, period)

            if current_data is None:
                return {
                    'success': False,
                    'error': f'Could not fetch data for {symbol}'
                }

            current_price = current_data['price']
            if current_price is None or current_price == 0:
                return {
                    'success': False,
                    'error': f'Invalid price for {symbol}: {current_price}'
                }

            current_value = current_price * shares

            logger.info(f"Current price: ${current_price:.2f}, Value: ${current_value:.2f}")

            # Get predictions for all horizons
            future_values = []
            for horizon in self.horizons:
                pred = self._predict_horizon(
                    symbol,
                    asset_type,
                    current_data['df'],
                    horizon
                )

                if not pred or 'probability_up' not in pred:
                    continue

                prob_up = pred['probability_up']

                # Calculate expected return
                expected_return = self._calculate_expected_return(
                    prob_up,
                    current_data,
                    horizon
                )

                future_price = current_price * (1 + expected_return)
                future_value = future_price * shares

                # Calculate confidence bands
                if include_confidence_bands:
                    lower_bound, upper_bound = self._calculate_confidence_bands(
                        future_price,
                        future_value,
                        prob_up,
                        pred.get('confidence', 0.5),
                        current_data['volatility'],
                        horizon
                    )
                else:
                    lower_bound, upper_bound = None, None

                future_values.append({
                    'horizon': horizon,
                    'prediction': pred.get('prediction', 'HOLD'),
                    'probability_up': prob_up,
                    'confidence': pred.get('confidence', 0.5),
                    'regime': pred.get('regime', 0),
                    'regime_label': self.regime_labels.get(pred.get('regime', 0), 'Unknown'),
                    'current_price': current_price,
                    'future_price': future_price,
                    'price_change_pct': (future_price / current_price - 1) * 100,
                    'current_value': current_value,
                    'future_value': future_value,
                    'value_change': future_value - current_value,
                    'value_change_pct': (future_value / current_value - 1) * 100,
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound
                })

            if not future_values:
                return {
                    'success': False,
                    'error': 'No predictions generated'
                }

            # Calculate portfolio summary
            summary = self._calculate_portfolio_summary(future_values, current_value)

            return {
                'success': True,
                'symbol': symbol,
                'asset_type': asset_type,
                'shares': shares,
                'current_price': current_price,
                'current_value': current_value,
                'horizons': future_values,
                'summary': summary,
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Portfolio prediction error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'success': False,
                'error': str(e)
            }

    def _get_current_data(self, symbol: str, asset_type: str, exchange: str, period: str) -> Optional[Dict]:
        """Get current price and historical data."""
        try:
            if asset_type == 'stock':
                df = self.data_fetcher.fetch_stock_data(symbol, period)
            else:
                df = self.data_fetcher.fetch_crypto_data(symbol, exchange)

            if df is None or df.empty:
                logger.error(f"No data found for {symbol}")
                return None

            # Get the latest price
            latest_close = df['Close'].iloc[-1]
            if pd.isna(latest_close) or latest_close <= 0:
                logger.error(f"Invalid price for {symbol}: {latest_close}")
                return None

            # Calculate returns and volatility (DAILY volatility, not annualized)
            returns = df['Close'].pct_change().dropna()
            avg_return = returns.mean() if len(returns) > 0 else 0
            daily_volatility = returns.std() if len(returns) > 0 else 0.02

            # For crypto, volatility is higher
            if asset_type == 'crypto':
                daily_volatility = max(daily_volatility, 0.03)  # Minimum 3% daily vol for crypto

            logger.info(f"Daily volatility for {symbol}: {daily_volatility:.2%}")

            return {
                'price': float(latest_close),
                'avg_return': float(avg_return),
                'volatility': float(daily_volatility),
                'historical_returns': returns,
                'df': df
            }

        except Exception as e:
            logger.error(f"Error getting current data: {e}")
            return None

    def _predict_horizon(self, symbol: str, asset_type: str, df: pd.DataFrame, horizon: int) -> Dict:
        """Get prediction for a specific horizon."""
        try:
            # Engineer features
            features_df = self.feature_engineer.engineer_features(df)

            # Use the model loader to get prediction
            result = self.model_loader.predict(features_df, horizon=horizon)

            if not result or not result.get('success', False):
                logger.warning(f"Prediction failed for horizon {horizon}: {result}")
                return {
                    'horizon': horizon,
                    'prediction': 'HOLD',
                    'probability_up': 0.5,
                    'confidence': 0.0,
                    'regime': 0
                }

            return {
                'horizon': horizon,
                'prediction': result.get('prediction', 'HOLD'),
                'probability_up': result.get('probability_up', 0.5),
                'confidence': result.get('confidence', 0.0),
                'regime': result.get('regime', 0)
            }

        except Exception as e:
            logger.error(f"Prediction error for horizon {horizon}: {e}")
            return {
                'horizon': horizon,
                'prediction': 'HOLD',
                'probability_up': 0.5,
                'confidence': 0.0,
                'regime': 0
            }

    def _calculate_expected_return(
        self,
        prob_up: float,
        current_data: Dict,
        horizon: int
    ) -> float:
        """
        Calculate expected return based on probability.
        """
        # Historical average daily return (drift)
        hist_return = current_data.get('avg_return', 0.0002)  # Default 0.02%

        # Calculate expected return based on probability
        # If prob_up > 0.5, expect positive return, else negative
        # The magnitude scales with how far from 0.5
        direction = 1 if prob_up > 0.5 else -1
        strength = abs(prob_up - 0.5) * 4  # 0 to 2 (max 2x)

        # Expected return = historical drift + probability-based adjustment
        expected_return = hist_return + (direction * strength * 0.001 * horizon)

        # Clamp to realistic daily moves
        max_daily_move = 0.05  # 5% max daily move
        expected_return = np.clip(expected_return, -max_daily_move * horizon, max_daily_move * horizon)

        return float(expected_return)

    def _calculate_confidence_bands(
        self,
        future_price: float,
        future_value: float,
        prob_up: float,
        confidence: float,
        daily_volatility: float,
        horizon: int
    ) -> tuple:
        """
        Calculate upper and lower confidence bounds.
        """
        # Scale volatility by sqrt of days (standard financial model)
        scaled_vol = daily_volatility * np.sqrt(horizon)

        # Confidence factor: higher confidence = wider bands
        # Confidence 0.2 -> factor 1.8, Confidence 0.8 -> factor 1.2
        confidence_factor = 1.8 - confidence * 0.75

        # 95% confidence interval uses 1.96 standard deviations
        z_score = 1.96

        # Calculate percentage move
        move_pct = scaled_vol * confidence_factor * z_score

        # Apply to price
        price_lower = future_price * (1 - move_pct)
        price_upper = future_price * (1 + move_pct)

        # Apply to value (shares * price)
        value_lower = price_lower * (future_value / future_price) if future_price > 0 else future_value * (1 - move_pct)
        value_upper = price_upper * (future_value / future_price) if future_price > 0 else future_value * (1 + move_pct)

        # Ensure lower bound is not negative
        value_lower = max(value_lower, 0.01)

        return value_lower, value_upper

    def _calculate_portfolio_summary(
        self,
        future_values: List[Dict],
        current_value: float
    ) -> Dict:
        """Calculate overall portfolio summary."""
        if not future_values:
            return {
                'current_value': current_value,
                'most_likely_value': current_value,
                'best_case_value': current_value,
                'worst_case_value': current_value,
                'weighted_avg_value': current_value,
                'expected_return_pct': 0,
                'upside_potential': 0,
                'downside_risk': 0,
                'risk_reward_ratio': 0
            }

        # Best and worst case
        best_case = max(f['future_value'] for f in future_values)
        worst_case = min(f['future_value'] for f in future_values)

        # Most likely is the 5-day (middle horizon)
        most_likely = future_values[2]['future_value'] if len(future_values) > 2 else future_values[-1]['future_value']

        # Weighted average of all horizons
        weights = [0.1, 0.15, 0.25, 0.30, 0.20][:len(future_values)]
        weighted_avg = sum(f['future_value'] * w for f, w in zip(future_values, weights))

        # Calculate risk/reward
        upside = best_case - current_value
        downside = current_value - worst_case if current_value > worst_case else 0.01

        return {
            'current_value': current_value,
            'most_likely_value': most_likely,
            'best_case_value': best_case,
            'worst_case_value': worst_case,
            'weighted_avg_value': weighted_avg,
            'expected_return_pct': (weighted_avg / current_value - 1) * 100 if current_value > 0 else 0,
            'upside_potential': (best_case / current_value - 1) * 100 if current_value > 0 else 0,
            'downside_risk': (worst_case / current_value - 1) * 100 if current_value > 0 else 0,
            'risk_reward_ratio': upside / downside if downside > 0 else 0
        }