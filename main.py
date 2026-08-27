"""
FastAPI server for stock/crypto prediction - Multi-horizon support
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
import pandas as pd
import logging

import model_loader
from config import Config
from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer
from multi_horizon_loader import MultiHorizonLoader

# NEW: Import backtesting engine
from backtesting_engine import BacktestingEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize components
data_fetcher = DataFetcher()
feature_engineer = FeatureEngineer(Config.FEATURE_NAMES_PATH)
multi_horizon_loader = MultiHorizonLoader(
    Config.MODEL_BASE_DIR,
    Config.HORIZONS
)
API_KEY = "your-secret-api-key-here"

# Lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading multi-horizon models...")
    try:
        multi_horizon_loader.load_models()
        available = multi_horizon_loader.get_available_horizons()
        performance = multi_horizon_loader.get_horizon_performance()
        logger.info(f"✅ Loaded models for horizons: {available}")
        logger.info(f"📊 Performance: {performance}")
        logger.info(f"🏆 Best horizon: {multi_horizon_loader.get_best_horizon()}d")
    except Exception as e:
        logger.error(f"❌ Failed to load models: {e}")
    yield
    logger.info("Cleaning up...")

# Create FastAPI app
app = FastAPI(
    title="Multi-Horizon Stock & Crypto Predictor API",
    version="2.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key
api_key_header = APIKeyHeader(name=Config.API_KEY_NAME, auto_error=False)

async def verify_api_key(api_key: str = Depends(api_key_header)):
    if not api_key:
        raise HTTPException(status_code=401, detail="API key required")
    if api_key != Config.API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return api_key


# ============================================================================
# BACKTESTING MODELS
# ============================================================================

class BacktestRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker or crypto symbol")
    start_date: str = Field(..., description="Start date (YYYY-MM-DD)")
    end_date: str = Field(..., description="End date (YYYY-MM-DD)")
    initial_shares: float = Field(100, description="Initial number of shares")
    asset_type: str = Field("stock", description="'stock' or 'crypto'")
    exchange: str = Field("binance", description="Exchange for crypto")
    period: str = Field("5y", description="Data period for stocks")
    confidence_threshold: float = Field(0.5, description="Minimum confidence to trade")
    trade_signal: str = Field("both", description="'buy', 'sell', or 'both'")
    position_sizing: str = Field("confidence", description="'fixed', 'confidence', or 'kelly'")
    max_position_pct: float = Field(0.5, description="Maximum position as % of portfolio")
    stop_loss_pct: Optional[float] = Field(None, description="Stop loss percentage")
    take_profit_pct: Optional[float] = Field(None, description="Take profit percentage")
    transaction_cost_pct: float = Field(0.001, description="Trading cost as percentage")
    rebalance_frequency: str = Field("daily", description="'daily', 'weekly', or 'monthly'")


class BacktestResponse(BaseModel):
    success: bool
    metrics: Optional[Dict] = None
    report_url: Optional[str] = None
    error: Optional[str] = None


# Add these imports
from signal_enhancer import SignalEnhancer

# Initialize signal enhancer (no weights needed anymore)
signal_enhancer = SignalEnhancer()


# New endpoint for separate signals
class SeparateSignalsRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker")
    asset_type: str = Field("stock", description="'stock' or 'crypto'")
    exchange: Optional[str] = Field("binance", description="Exchange for crypto")
    period: Optional[str] = Field("1y", description="Data period for stocks")
    horizon: Optional[int] = Field(10, description="Prediction horizon")

class SeparateSignalsResponse(BaseModel):
    success: bool
    symbol: str
    asset_type: str
    current_price: Optional[float] = None
    timestamp: Optional[str] = None
    error: Optional[str] = None

    # Model Signal (Your XGBoost)
    model: Optional[Dict] = None

    # Analyst Signal (Separate)
    analyst: Optional[Dict] = None

    # News Signal (Separate)
    news: Optional[Dict] = None

    # Quick summary
    signals_summary: Optional[Dict] = None

    # Availability flags
    analyst_available: bool = False
    news_available: bool = False


@app.post("/signals", response_model=SeparateSignalsResponse)
async def get_separate_signals(
        request: SeparateSignalsRequest,
        api_key: str = Depends(verify_api_key)
):
    """
    Get model prediction, analyst ratings, and news sentiment as separate signals.
    For crypto, only the model prediction is available.
    """
    try:
        # Fetch data
        if request.asset_type == 'stock':
            df = data_fetcher.fetch_stock_data(request.symbol, request.period)
        else:
            # For crypto, try the requested exchange, but don't fail if it doesn't work
            try:
                df = data_fetcher.fetch_crypto_data(request.symbol, request.exchange)
            except Exception as e:
                # If the exchange fails, try Coinbase as fallback
                logger.warning(f"Primary exchange {request.exchange} failed, trying Coinbase...")
                try:
                    df = data_fetcher.fetch_crypto_data(request.symbol, 'coinbase')
                except Exception as e2:
                    # If both fail, return error
                    raise HTTPException(status_code=400,
                                        detail=f"Could not fetch data for {request.symbol}. Please try a different exchange.")

        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for {request.symbol}")

        if 'Index' not in df.columns:
            df['Index'] = request.symbol

        current_price = float(df['Close'].iloc[-1])
        features_df = feature_engineer.engineer_features(df)

        # Get model prediction
        result = multi_horizon_loader.predict(features_df, horizon=request.horizon)

        if not result['success']:
            return SeparateSignalsResponse(
                success=False,
                symbol=request.symbol,
                asset_type=request.asset_type,
                error=result.get('error', 'Prediction failed')
            )

        # Get separate signals
        signals = signal_enhancer.get_separate_signals(
            symbol=request.symbol,
            model_prediction=result['prediction'],
            model_probability=result['probability_up'],
            model_confidence=result['confidence'],
            current_price=current_price,
            asset_type=request.asset_type,
            exchange=request.exchange
        )

        # Build response
        response = SeparateSignalsResponse(
            success=True,
            symbol=request.symbol,
            asset_type=request.asset_type,
            current_price=signals.current_price,
            timestamp=signals.timestamp.isoformat(),
            signals_summary=signals.signals_summary
        )

        # Add model signal
        response.model = {
            'prediction': signals.model_prediction,
            'probability': signals.model_probability,
            'confidence': signals.model_confidence,
            'horizon': request.horizon
        }

        # Add analyst signal if available
        if signals.analyst_signal:
            response.analyst = {
                'signal': signals.analyst_signal.signal,
                'rating': signals.analyst_signal.rating,
                'rating_score': signals.analyst_signal.rating_score,
                'target_price': signals.analyst_signal.target_price,
                'upside_potential': signals.analyst_signal.upside_potential,
                'num_analysts': signals.analyst_signal.num_analysts,
                'confidence': signals.analyst_signal.confidence
            }

        # Add news signal if available
        if signals.news_signal:
            response.news = {
                'signal': signals.news_signal.signal,
                'sentiment_score': signals.news_signal.sentiment_score,
                'sentiment_label': signals.news_signal.sentiment_label,
                'confidence': signals.news_signal.confidence,
                'news_count': signals.news_signal.news_count,
                'headlines': signals.news_signal.headlines
            }

        # Add availability flags
        response.analyst_available = signals.analyst_available
        response.news_available = signals.news_available

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Separate signals error: {e}")
        return SeparateSignalsResponse(
            success=False,
            symbol=request.symbol,
            asset_type=request.asset_type,
            error=str(e)
        )
# ============================================================================
# BACKTESTING ENDPOINT
# ============================================================================

@app.post("/backtest/run", response_model=BacktestResponse)
async def run_backtest(
        request: BacktestRequest,
        api_key: str = Depends(verify_api_key)
):
    try:
        logger.info(f"Running backtest for {request.symbol} from {request.start_date} to {request.end_date}")

        result = backtesting_engine.run_backtest(
            symbol=request.symbol,
            start_date=request.start_date,
            end_date=request.end_date,
            initial_shares=request.initial_shares,
            asset_type=request.asset_type,
            exchange=request.exchange,
            period=request.period,
            confidence_threshold=request.confidence_threshold,
            trade_signal=request.trade_signal,
            position_sizing=request.position_sizing,
            max_position_pct=request.max_position_pct,
            stop_loss_pct=request.stop_loss_pct,
            take_profit_pct=request.take_profit_pct,
            transaction_cost_pct=request.transaction_cost_pct,
            rebalance_frequency=request.rebalance_frequency
        )

        return {
            'success': True,
            'metrics': {
                'total_return_pct': result.total_return_pct,
                'annualized_return_pct': result.annualized_return_pct,
                'sharpe_ratio': result.sharpe_ratio,
                'max_drawdown_pct': result.max_drawdown_pct,
                'win_rate': result.win_rate,
                'profit_factor': result.profit_factor,
                'num_trades': result.num_trades,
                'avg_win': result.avg_win,
                'avg_loss': result.avg_loss,
                'best_trade': result.best_trade,
                'worst_trade': result.worst_trade,
                'benchmark_return_pct': result.benchmark_return_pct,
                'excess_return_pct': result.excess_return_pct,
                'final_value': result.final_value,
                'initial_value': result.initial_value
            },
            'data': result.to_dict()
        }

    except Exception as e:
        logger.error(f"Backtest error: {e}")
        return {
            'success': False,
            'error': str(e)
        }


@app.get("/backtest/supported_symbols")
async def get_backtest_symbols(
        asset_type: str = "stock",
        api_key: str = Depends(verify_api_key)
):
    """
    Get list of supported symbols for backtesting.
    """
    symbols = data_fetcher.get_supported_symbols(asset_type)
    return {
        "asset_type": asset_type,
        "symbols": symbols,
        "count": len(symbols)
    }


# Models
class PredictRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker or crypto symbol")
    asset_type: str = Field("stock", description="'stock' or 'crypto'")
    exchange: Optional[str] = Field("binance", description="Exchange for crypto")
    period: Optional[str] = Field("1y", description="Data period for stocks")
    horizon: Optional[int] = Field(Config.DEFAULT_HORIZON, description="Prediction horizon in days")

class PredictResponse(BaseModel):
    success: bool
    symbol: str
    asset_type: str
    prediction: Optional[str] = None
    probability_up: Optional[float] = None
    confidence: Optional[float] = None
    horizon: Optional[int] = None
    auc: Optional[float] = None
    regime: Optional[int] = None
    regime_label: Optional[str] = None
    current_price: Optional[float] = None
    timestamp: Optional[str] = None
    error: Optional[str] = None

class AllHorizonsResponse(BaseModel):
    success: bool
    symbol: str
    asset_type: str
    consensus: Optional[str] = None
    avg_probability: Optional[float] = None
    avg_confidence: Optional[float] = None
    weighted_probability: Optional[float] = None
    weighted_confidence: Optional[float] = None
    best_horizon: Optional[int] = None
    best_auc: Optional[float] = None
    horizons: Dict[int, Dict] = Field(default_factory=dict)
    error: Optional[str] = None


# Add to your api_server.py

from portfolio_predictor import PortfolioPredictor

# Initialize with your existing components
portfolio_predictor = PortfolioPredictor(
    model_loader=multi_horizon_loader,
    data_fetcher=data_fetcher,
    feature_engineer=feature_engineer
)



# NEW: Initialize backtesting engine
backtesting_engine = BacktestingEngine(
    model_loader=multi_horizon_loader,
    data_fetcher=data_fetcher,
    feature_engineer=feature_engineer
)


# Add to your api_server.py


class PortfolioRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker or crypto symbol")
    shares: float = Field(..., gt=0, description="Number of shares owned")
    asset_type: str = Field("stock", description="'stock' or 'crypto'")
    exchange: Optional[str] = Field("binance", description="Exchange for crypto (binance, coinbase, kraken, bybit)")
    period: Optional[str] = Field("1y", description="Data period for stocks (1mo, 6mo, 1y, 2y, 5y)")
    include_confidence_bands: bool = Field(True, description="Show upper/lower bounds")


class PortfolioResponse(BaseModel):
    success: bool
    symbol: str
    asset_type: str
    shares: float
    current_price: float
    current_value: float
    horizons: List[Dict]
    summary: Dict
    timestamp: Optional[str] = None
    error: Optional[str] = None



@app.post("/portfolio_predict", response_model=PortfolioResponse)
async def predict_portfolio(
        request: PortfolioRequest,
        api_key: str = Depends(verify_api_key)
):
    """
    Predict portfolio value over multiple time horizons.
    """
    try:
        result = portfolio_predictor.predict_portfolio_value(
            symbol=request.symbol,
            shares=request.shares,
            asset_type=request.asset_type,
            exchange=request.exchange or 'binance',
            period=request.period or '1y',
            include_confidence_bands=request.include_confidence_bands
        )

        if not result['success']:
            raise HTTPException(status_code=400, detail=result.get('error', 'Prediction failed'))

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Portfolio prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {
        "service": "Multi-Horizon Stock & Crypto Predictor API",
        "version": "2.0.0",
        "status": "running",
        "available_horizons": multi_horizon_loader.get_available_horizons(),
        "best_horizon": multi_horizon_loader.get_best_horizon(),
        "performance": multi_horizon_loader.get_horizon_performance()
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": multi_horizon_loader.is_loaded,
        "horizons": multi_horizon_loader.get_available_horizons(),
        "best_horizon": multi_horizon_loader.get_best_horizon(),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model_performance")
async def get_model_performance():
    """Get performance metrics for all horizons."""
    return multi_horizon_loader.get_horizon_performance()

@app.get("/available_horizons")
async def get_available_horizons():
    return {
        "horizons": multi_horizon_loader.get_available_horizons(),
        "default": Config.DEFAULT_HORIZON,
        "best": multi_horizon_loader.get_best_horizon()
    }

from fastapi.staticfiles import StaticFiles
from pathlib import Path

# Mount static files for backtest reports
report_dir = Path("backtest_reports")
report_dir.mkdir(exist_ok=True)

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest, api_key: str = Depends(verify_api_key)):
    try:
        # Fetch data
        if request.asset_type == 'stock':
            df = data_fetcher.fetch_stock_data(request.symbol, request.period)
        else:
            df = data_fetcher.fetch_crypto_data(request.symbol, request.exchange)

        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for {request.symbol}")

        if 'Index' not in df.columns:
            df['Index'] = request.symbol

        # Engineer features
        features_df = feature_engineer.engineer_features(df)

        # Make prediction with specified horizon
        result = multi_horizon_loader.predict(features_df, horizon=request.horizon)

        if not result['success']:
            return PredictResponse(
                success=False,
                symbol=request.symbol,
                asset_type=request.asset_type,
                error=result.get('error', 'Prediction failed')
            )

        latest_price = float(df['Close'].iloc[-1]) if not df.empty else None

        return PredictResponse(
            success=True,
            symbol=request.symbol,
            asset_type=request.asset_type,
            prediction=result.get('prediction'),
            probability_up=result.get('probability_up'),
            confidence=result.get('confidence'),
            horizon=result.get('horizon'),
            auc=result.get('auc'),
            regime=result.get('regime'),
            regime_label=result.get('regime_label'),
            current_price=latest_price,
            timestamp=result.get('timestamp')
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return PredictResponse(
            success=False,
            symbol=request.symbol,
            asset_type=request.asset_type,
            error=str(e)
        )

@app.post("/predict_all_horizons", response_model=AllHorizonsResponse)
async def predict_all_horizons(request: PredictRequest, api_key: str = Depends(verify_api_key)):
    """Make predictions for all available horizons."""
    try:
        # Fetch data
        if request.asset_type == 'stock':
            df = data_fetcher.fetch_stock_data(request.symbol, request.period)
        else:
            df = data_fetcher.fetch_crypto_data(request.symbol, request.exchange)

        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for {request.symbol}")

        if 'Index' not in df.columns:
            df['Index'] = request.symbol

        features_df = feature_engineer.engineer_features(df)
        result = multi_horizon_loader.predict_all_horizons(features_df)

        if 'error' in result:
            return AllHorizonsResponse(
                success=False,
                symbol=request.symbol,
                asset_type=request.asset_type,
                error=result['error']
            )

        return AllHorizonsResponse(
            success=True,
            symbol=request.symbol,
            asset_type=request.asset_type,
            consensus=result.get('consensus'),
            avg_probability=result.get('avg_probability'),
            avg_confidence=result.get('avg_confidence'),
            weighted_probability=result.get('weighted_probability'),
            weighted_confidence=result.get('weighted_confidence'),
            best_horizon=result.get('best_horizon'),
            best_auc=result.get('best_auc'),
            horizons=result.get('horizons', {})
        )

    except Exception as e:
        logger.error(f"Multi-horizon prediction error: {e}")
        return AllHorizonsResponse(
            success=False,
            symbol=request.symbol,
            asset_type=request.asset_type,
            error=str(e)
        )

@app.get("/available_horizons")
async def get_available_horizons():
    return {
        "horizons": multi_horizon_loader.get_available_horizons(),
        "default": Config.DEFAULT_HORIZON,
        "best": multi_horizon_loader.get_best_horizon()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)