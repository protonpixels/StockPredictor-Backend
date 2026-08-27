"""
signal_enhancer.py
Fetches analyst ratings and news sentiment as separate, comparable signals.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import yfinance as yf
from textblob import TextBlob
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class AnalystSignal:
    """Analyst rating and price target data as a separate signal."""
    symbol: str
    rating: str  # 'Strong Buy', 'Buy', 'Hold', 'Sell', 'Strong Sell'
    rating_score: float  # 1-5 scale
    target_price: float
    current_price: float
    upside_potential: float  # percentage
    num_analysts: int
    recommendation_trend: str  # 'upgrading', 'downgrading', 'stable'
    signal: str  # 'BULLISH', 'BEARISH', 'NEUTRAL'
    confidence: float  # based on analyst consensus
    date: datetime

@dataclass
class NewsSignal:
    """News sentiment as a separate signal."""
    symbol: str
    headlines: List[str]
    sentiment_score: float  # -1 to 1
    sentiment_label: str  # 'BULLISH', 'BEARISH', 'NEUTRAL'
    confidence: float
    news_count: int
    signal: str  # 'BULLISH', 'BEARISH', 'NEUTRAL'
    timestamp: datetime

@dataclass
class SeparateSignals:
    """Container for all separate signals."""
    symbol: str
    current_price: float
    timestamp: datetime
    asset_type: str

    # Model signal (your XGBoost)
    model_prediction: str
    model_probability: float
    model_confidence: float

    # Analyst signal (stocks only)
    analyst_signal: Optional[AnalystSignal] = None

    # News signal (stocks only)
    news_signal: Optional[NewsSignal] = None

    # Summary
    signals_summary: Dict[str, str] = None

    # Availability flags
    analyst_available: bool = False
    news_available: bool = False

class SignalEnhancer:
    """
    Fetches analyst ratings and news sentiment as separate signals.
    No combination - just displays them side by side.
    """

    def __init__(self):
        self._analyst_cache = {}
        self._news_cache = {}
        self._cache_ttl = 3600  # 1 hour

    def get_separate_signals(
        self,
        symbol: str,
        model_prediction: str,
        model_probability: float,
        model_confidence: float,
        current_price: float,
        asset_type: str = 'stock',
        exchange: str = 'binance'
    ) -> SeparateSignals:
        """
        Fetch all signals separately without combining them.
        """
        try:
            signals_summary = {'model': model_prediction}
            analyst_signal = None
            news_signal = None
            analyst_available = False
            news_available = False

            # Only fetch analyst and news data for stocks
            # (yfinance doesn't work for crypto)
            if asset_type == 'stock':
                try:
                    analyst_signal = self._get_analyst_signal(symbol, current_price)
                    if analyst_signal:
                        signals_summary['analyst'] = analyst_signal.signal
                        analyst_available = True
                except Exception as e:
                    logger.warning(f"Could not fetch analyst data for {symbol}: {e}")

                try:
                    news_signal = self._get_news_signal(symbol)
                    if news_signal:
                        signals_summary['news'] = news_signal.signal
                        news_available = True
                except Exception as e:
                    logger.warning(f"Could not fetch news data for {symbol}: {e}")
            else:
                # For crypto, we don't try to fetch analyst/news data
                # Just note that it's crypto-only
                pass

            return SeparateSignals(
                symbol=symbol,
                current_price=current_price,
                timestamp=datetime.now(),
                asset_type=asset_type,
                model_prediction=model_prediction,
                model_probability=model_probability,
                model_confidence=model_confidence,
                analyst_signal=analyst_signal,
                news_signal=news_signal,
                signals_summary=signals_summary,
                analyst_available=analyst_available,
                news_available=news_available
            )

        except Exception as e:
            logger.error(f"Error fetching signals for {symbol}: {e}")
            return SeparateSignals(
                symbol=symbol,
                current_price=current_price,
                timestamp=datetime.now(),
                asset_type=asset_type,
                model_prediction=model_prediction,
                model_probability=model_probability,
                model_confidence=model_confidence,
                signals_summary={'model': model_prediction},
                analyst_available=False,
                news_available=False
            )

    def _get_analyst_signal(self, symbol: str, current_price: float) -> Optional[AnalystSignal]:
        """Fetch analyst ratings as a separate signal."""
        try:
            cache_key = f"{symbol}_analyst"
            if cache_key in self._analyst_cache:
                cached_data, timestamp = self._analyst_cache[cache_key]
                if (datetime.now() - timestamp).seconds < self._cache_ttl:
                    return cached_data

            ticker = yf.Ticker(symbol)
            info = ticker.info

            # Get rating
            rating = info.get('recommendationKey', 'Hold')
            rating_score = {
                'Strong Buy': 5,
                'Buy': 4,
                'Hold': 3,
                'Sell': 2,
                'Strong Sell': 1
            }.get(rating, 3)

            # Get target price
            target_price = info.get('targetMeanPrice', current_price * 1.05)
            if not target_price or target_price <= 0:
                target_price = current_price * 1.05

            # Calculate upside
            upside = (target_price / current_price - 1) * 100

            # Determine signal
            if rating_score >= 4 and upside > 5:
                signal = 'BULLISH'
                confidence = min(0.5 + (rating_score - 4) * 0.15 + (upside / 40), 0.9)
            elif rating_score <= 2 and upside < -5:
                signal = 'BEARISH'
                confidence = min(0.5 + (3 - rating_score) * 0.15 + (abs(upside) / 40), 0.9)
            else:
                signal = 'NEUTRAL'
                confidence = 0.4 + (rating_score / 10)

            # Get number of analysts
            num_analysts = info.get('numberOfAnalystOpinions', 0)

            analyst_signal = AnalystSignal(
                symbol=symbol,
                rating=rating,
                rating_score=rating_score / 5,
                target_price=target_price,
                current_price=current_price,
                upside_potential=upside,
                num_analysts=num_analysts,
                recommendation_trend='stable',
                signal=signal,
                confidence=min(confidence, 0.9),
                date=datetime.now()
            )

            self._analyst_cache[cache_key] = (analyst_signal, datetime.now())
            return analyst_signal

        except Exception as e:
            logger.warning(f"Could not fetch analyst data for {symbol}: {e}")
            return None

    def _get_news_signal(self, symbol: str) -> Optional[NewsSignal]:
        """Fetch news sentiment as a separate signal."""
        try:
            cache_key = f"{symbol}_news"
            if cache_key in self._news_cache:
                cached_data, timestamp = self._news_cache[cache_key]
                if (datetime.now() - timestamp).seconds < self._cache_ttl:
                    return cached_data

            ticker = yf.Ticker(symbol)
            news_list = ticker.news if hasattr(ticker, 'news') else []

            if not news_list:
                return None

            headlines = []
            for news in news_list[:20]:
                if 'title' in news:
                    headlines.append(news['title'])

            if not headlines:
                return None

            # Calculate sentiment
            sentiment_score = self._calculate_sentiment(headlines)

            # Determine signal
            if sentiment_score > 0.15:
                signal = 'BULLISH'
                confidence = min(abs(sentiment_score) * 2, 0.85)
            elif sentiment_score < -0.15:
                signal = 'BEARISH'
                confidence = min(abs(sentiment_score) * 2, 0.85)
            else:
                signal = 'NEUTRAL'
                confidence = 0.3

            news_signal = NewsSignal(
                symbol=symbol,
                headlines=headlines[:5],
                sentiment_score=sentiment_score,
                sentiment_label='BULLISH' if sentiment_score > 0.1 else 'BEARISH' if sentiment_score < -0.1 else 'NEUTRAL',
                confidence=confidence,
                news_count=len(headlines),
                signal=signal,
                timestamp=datetime.now()
            )

            self._news_cache[cache_key] = (news_signal, datetime.now())
            return news_signal

        except Exception as e:
            logger.warning(f"Could not fetch news for {symbol}: {e}")
            return None

    def _calculate_sentiment(self, headlines: List[str]) -> float:
        """Calculate overall sentiment from headlines."""
        if not headlines:
            return 0

        total_score = 0
        weighted_count = 0

        for i, headline in enumerate(headlines):
            try:
                blob = TextBlob(headline)
                sentiment = blob.sentiment.polarity
                weight = 1 + (len(headlines) - i) / len(headlines)
                total_score += sentiment * weight
                weighted_count += weight
            except:
                continue

        return total_score / weighted_count if weighted_count > 0 else 0