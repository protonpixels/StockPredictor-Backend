"""
risk_calculator.py - Complete Risk/Reward Calculator with Real Data
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RiskRewardResult:
    """Complete risk/reward calculation results."""
    position_size_pct: float
    position_size_usd: float
    recommended_shares: float
    risk_amount_usd: float
    risk_per_share: float
    stop_loss_price: float
    stop_loss_pct: float
    take_profit_price: float
    take_profit_pct: float
    reward_amount_usd: float
    risk_reward_ratio: float
    kelly_fraction: float
    expected_value: float
    confidence_level: float
    volatility: float
    volatility_adjusted: bool
    action: str
    reason: str
    entry_price: float
    current_price: float

class RiskRewardCalculator:
    """
    Calculate optimal position sizes and stop-loss levels using REAL market data.
    """

    def __init__(
        self,
        max_portfolio_risk_pct: float = 2.0,
        default_stop_loss_pct: float = 5.0,
        default_take_profit_pct: float = 15.0,
        kelly_fraction: float = 0.25,
        min_confidence: float = 0.50,
        max_position_pct: float = 0.20
    ):
        self.max_portfolio_risk_pct = max_portfolio_risk_pct
        self.default_stop_loss_pct = default_stop_loss_pct
        self.default_take_profit_pct = default_take_profit_pct
        self.kelly_fraction = kelly_fraction
        self.min_confidence = min_confidence
        self.max_position_pct = max_position_pct

    def calculate(
        self,
        current_price: float,
        portfolio_value: float,
        confidence: float,
        prediction: str,
        volatility: Optional[float] = None,
        historical_returns: Optional[List[float]] = None,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        shares_owned: float = 0,
        risk_tolerance: str = 'moderate'
    ) -> RiskRewardResult:
        """
        Calculate risk/reward using REAL market data.
        """
        try:
            # Validate price (handle very small prices like SHIB)
            if current_price <= 0:
                return self._get_error_result(
                    current_price,
                    portfolio_value,
                    f"Invalid price: {current_price}"
                )

            # Calculate REAL volatility from historical data
            if historical_returns and len(historical_returns) > 0:
                real_volatility = np.std(historical_returns)
            elif volatility:
                real_volatility = volatility
            else:
                # Estimate volatility from price (daily returns)
                real_volatility = 0.03  # Default 3% daily volatility

            # Adjust volatility for crypto (higher)
            if current_price < 0.01:  # Meme coins like SHIB
                real_volatility = max(real_volatility, 0.08)  # 8% daily volatility

            # Confidence check - use REAL confidence from model
            if confidence < self.min_confidence:
                return self._get_hold_result(
                    current_price,
                    portfolio_value,
                    f"Confidence ({confidence:.1%}) below threshold ({self.min_confidence:.1%})"
                )

            # Get risk tolerance multipliers
            risk_multipliers = self._get_risk_tolerance_multipliers(risk_tolerance)

            # Calculate Kelly Criterion using REAL confidence
            kelly_fraction = self._calculate_kelly(
                confidence,
                prediction,
                stop_loss_pct or self.default_stop_loss_pct,
                take_profit_pct or self.default_take_profit_pct
            )

            # Adjust for REAL volatility
            volatility_adjusted = False
            if real_volatility > 0:
                kelly_fraction = self._adjust_for_volatility(kelly_fraction, real_volatility)
                volatility_adjusted = True

            # Apply risk tolerance
            kelly_fraction *= risk_multipliers['kelly_multiplier']

            # Calculate position size based on REAL risk
            if prediction == 'UP':
                position_size_pct = min(
                    kelly_fraction * self.kelly_fraction * 4,
                    self.max_position_pct * risk_multipliers['position_multiplier']
                )
            else:
                position_size_pct = min(
                    kelly_fraction * self.kelly_fraction * 4 * 0.8,
                    self.max_position_pct * risk_multipliers['position_multiplier'] * 0.8
                )

            # Ensure position size is reasonable
            position_size_pct = max(position_size_pct, 0.01)
            position_size_pct = min(position_size_pct, self.max_position_pct * risk_multipliers['position_multiplier'])

            # Calculate dollar amounts with REAL price
            position_size_usd = portfolio_value * position_size_pct
            recommended_shares = position_size_usd / current_price if current_price > 0 else 0

            # Calculate stop-loss with REAL price
            stop_loss_pct = stop_loss_pct or self.default_stop_loss_pct
            stop_loss_pct = stop_loss_pct * risk_multipliers['stop_loss_multiplier']

            if prediction == 'UP':
                stop_loss_price = current_price * (1 - stop_loss_pct / 100)
            else:
                stop_loss_price = current_price * (1 + stop_loss_pct / 100)

            # Calculate take-profit
            take_profit_pct = take_profit_pct or self.default_take_profit_pct
            take_profit_pct = take_profit_pct * risk_multipliers['take_profit_multiplier']

            if prediction == 'UP':
                take_profit_price = current_price * (1 + take_profit_pct / 100)
            else:
                take_profit_price = current_price * (1 - take_profit_pct / 100)

            # Calculate REAL risk and reward
            if prediction == 'UP':
                risk_per_share = current_price - stop_loss_price
                reward_per_share = take_profit_price - current_price
            else:
                risk_per_share = stop_loss_price - current_price
                reward_per_share = current_price - take_profit_price

            risk_amount_usd = risk_per_share * recommended_shares
            reward_amount_usd = reward_per_share * recommended_shares
            risk_reward_ratio = abs(reward_amount_usd / risk_amount_usd) if risk_amount_usd != 0 else 0

            # Expected value with REAL probabilities
            win_probability = confidence
            expected_value = (win_probability * reward_amount_usd) - ((1 - win_probability) * risk_amount_usd)

            # Generate action with REAL reasons
            action, reason = self._generate_recommendation(
                confidence,
                risk_reward_ratio,
                expected_value,
                position_size_pct,
                risk_amount_usd,
                portfolio_value,
                prediction
            )

            return RiskRewardResult(
                position_size_pct=position_size_pct * 100,
                position_size_usd=position_size_usd,
                recommended_shares=recommended_shares,
                risk_amount_usd=risk_amount_usd,
                risk_per_share=risk_per_share,
                stop_loss_price=stop_loss_price,
                stop_loss_pct=stop_loss_pct,
                take_profit_price=take_profit_price,
                take_profit_pct=take_profit_pct,
                reward_amount_usd=reward_amount_usd,
                risk_reward_ratio=risk_reward_ratio,
                kelly_fraction=kelly_fraction,
                expected_value=expected_value,
                confidence_level=confidence,
                volatility=real_volatility,
                volatility_adjusted=volatility_adjusted,
                action=action,
                reason=reason,
                entry_price=current_price,
                current_price=current_price
            )

        except Exception as e:
            logger.error(f"Risk calculation error: {e}")
            return self._get_error_result(current_price, portfolio_value, str(e))

    def _calculate_kelly(
        self,
        confidence: float,
        prediction: str,
        stop_loss_pct: float,
        take_profit_pct: float
    ) -> float:
        """Calculate Kelly Criterion fraction."""
        p = confidence
        b = take_profit_pct / stop_loss_pct if stop_loss_pct > 0 else 1
        q = 1 - p
        kelly = (p * b - q) / b if b > 0 else 0
        return max(0, min(kelly, 0.5))

    def _adjust_for_volatility(self, kelly: float, volatility: float) -> float:
        """Adjust Kelly for volatility."""
        vol_multiplier = 1 / (1 + volatility * 10)
        return kelly * vol_multiplier

    def _get_risk_tolerance_multipliers(self, risk_tolerance: str) -> Dict:
        """Get multipliers for different risk tolerances."""
        multipliers = {
            'conservative': {
                'kelly_multiplier': 0.5,
                'position_multiplier': 0.5,
                'stop_loss_multiplier': 0.7,
                'take_profit_multiplier': 0.8
            },
            'moderate': {
                'kelly_multiplier': 1.0,
                'position_multiplier': 1.0,
                'stop_loss_multiplier': 1.0,
                'take_profit_multiplier': 1.0
            },
            'aggressive': {
                'kelly_multiplier': 1.5,
                'position_multiplier': 1.5,
                'stop_loss_multiplier': 1.3,
                'take_profit_multiplier': 1.2
            }
        }
        return multipliers.get(risk_tolerance, multipliers['moderate'])

    def _generate_recommendation(
        self,
        confidence: float,
        risk_reward_ratio: float,
        expected_value: float,
        position_size_pct: float,
        risk_amount_usd: float,
        portfolio_value: float,
        prediction: str
    ) -> Tuple[str, str]:
        """Generate trading recommendation with reason."""

        if risk_reward_ratio < 1.5:
            return 'AVOID', f'Risk/Reward ratio ({risk_reward_ratio:.1f}x) is below minimum (1.5x)'

        if confidence < 0.55:
            return 'AVOID', f'Confidence ({confidence:.1%}) is below threshold (55%)'

        if expected_value <= 0:
            return 'AVOID', f'Expected value is negative (${expected_value:.2f})'

        if position_size_pct < 0.02:
            return 'AVOID', f'Position size ({position_size_pct:.1%}) is too small'

        # Risk/portfolio ratio
        risk_ratio = risk_amount_usd / portfolio_value
        if risk_ratio > 0.05:  # Risking more than 5% of portfolio
            return 'CAUTIOUS', f'Risk is {risk_ratio:.1%} of portfolio - consider reducing position'

        # Generate action
        if risk_reward_ratio >= 3 and confidence >= 0.7:
            return 'STRONG_BUY' if prediction == 'UP' else 'STRONG_SELL', f'Excellent opportunity! R/R: {risk_reward_ratio:.1f}x, Confidence: {confidence:.1%}'
        elif risk_reward_ratio >= 2 and confidence >= 0.6:
            return 'BUY' if prediction == 'UP' else 'SELL', f'Good opportunity. R/R: {risk_reward_ratio:.1f}x, Confidence: {confidence:.1%}'
        else:
            return 'CAUTIOUS_BUY' if prediction == 'UP' else 'CAUTIOUS_SELL', f'Moderate opportunity. R/R: {risk_reward_ratio:.1f}x, Confidence: {confidence:.1%}'

    def _get_hold_result(self, current_price: float, portfolio_value: float, reason: str) -> RiskRewardResult:
        """Return a hold result when conditions aren't met."""
        return RiskRewardResult(
            position_size_pct=0,
            position_size_usd=0,
            recommended_shares=0,
            risk_amount_usd=0,
            risk_per_share=0,
            stop_loss_price=current_price,
            stop_loss_pct=0,
            take_profit_price=current_price,
            take_profit_pct=0,
            reward_amount_usd=0,
            risk_reward_ratio=0,
            kelly_fraction=0,
            expected_value=0,
            confidence_level=0,
            volatility=0,
            volatility_adjusted=False,
            action='HOLD',
            reason=reason,
            entry_price=current_price,
            current_price=current_price
        )

    def _get_error_result(self, current_price: float, portfolio_value: float, error: str) -> RiskRewardResult:
        """Return an error result."""
        return self._get_hold_result(current_price, portfolio_value, f'Error: {error}')