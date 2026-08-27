"""
FastAPI server for stock/crypto prediction
"""
from fastapi import FastAPI, HTTPException, Depends, Header, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
import pandas as pd
import logging

from config import Config
from data_fetcher import DataFetcher
from feature_engineer import FeatureEngineer
from model_loader import ModelLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(title="Stock & Crypto Predictor API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key Security
api_key_header = APIKeyHeader(name=Config.API_KEY_NAME, auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    """Verify API key."""
    if not api_key:
        raise HTTPException(status_code=401, detail="API key required")
    if api_key != Config.API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return api_key


# Initialize components
data_fetcher = DataFetcher()
feature_engineer = FeatureEngineer(Config.FEATURE_NAMES_PATH)
model_loader = ModelLoader(Config.MODEL_DIR, Config.FEATURE_NAMES_PATH)


# Load models on startup
@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    try:
        model_loader.load_models()
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")


# Models
class PredictRequest(BaseModel):
    symbol: str = Field(..., description="Stock ticker or crypto symbol")
    asset_type: str = Field("stock", description="'stock' or 'crypto'")
    exchange: Optional[str] = Field("binance", description="Exchange for crypto")
    period: Optional[str] = Field("1y", description="Data period for stocks")


class PredictResponse(BaseModel):
    success: bool
    symbol: str
    asset_type: str
    prediction: Optional[str] = None
    probability_up: Optional[float] = None
    confidence: Optional[float] = None
    regime: Optional[int] = None
    regime_label: Optional[str] = None
    current_price: Optional[float] = None
    timestamp: Optional[str] = None
    error: Optional[str] = None


class BatchPredictRequest(BaseModel):
    symbols: List[str]
    asset_type: str = "stock"
    exchange: Optional[str] = "binance"


# Endpoints
@app.get("/")
async def root():
    return {
        "service": "Stock & Crypto Predictor API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": [
            "/predict",
            "/predict/batch",
            "/health",
            "/supported_symbols",
            "/latest_price"
        ]
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": model_loader.is_loaded,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest, api_key: str = Depends(verify_api_key)):
    """
    Make a prediction for a stock or cryptocurrency.
    """
    try:
        # Fetch data
        if request.asset_type == 'stock':
            df = data_fetcher.fetch_stock_data(request.symbol, request.period)
        else:
            df = data_fetcher.fetch_crypto_data(request.symbol, request.exchange)

        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for {request.symbol}")

        # Engineer features
        features_df = feature_engineer.engineer_features(df)

        # Make prediction
        result = model_loader.predict(features_df)

        # Get current price
        latest_price = df['Close'].iloc[-1] if not df.empty else None

        return PredictResponse(
            success=result['success'],
            symbol=request.symbol,
            asset_type=request.asset_type,
            prediction=result.get('prediction'),
            probability_up=result.get('probability_up'),
            confidence=result.get('confidence'),
            regime=result.get('regime'),
            regime_label=result.get('regime_label'),
            current_price=latest_price,
            timestamp=result.get('timestamp'),
            error=result.get('error')
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return PredictResponse(
            success=False,
            symbol=request.symbol,
            asset_type=request.asset_type,
            error=str(e)
        )


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictRequest, api_key: str = Depends(verify_api_key)):
    """
    Make predictions for multiple symbols.
    """
    results = []
    for symbol in request.symbols:
        pred_request = PredictRequest(
            symbol=symbol,
            asset_type=request.asset_type,
            exchange=request.exchange
        )
        result = await predict(pred_request, api_key)
        results.append(result.dict())

    return {
        "success": True,
        "total": len(results),
        "results": results,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/supported_symbols")
async def get_supported_symbols(asset_type: str = "stock"):
    """Get list of supported symbols."""
    symbols = data_fetcher.get_supported_symbols(asset_type)
    return {
        "asset_type": asset_type,
        "symbols": symbols,
        "count": len(symbols)
    }


@app.get("/latest_price")
async def get_latest_price(symbol: str, asset_type: str = "stock", exchange: str = "binance"):
    """Get the latest price for a symbol."""
    result = data_fetcher.fetch_latest_price(symbol, asset_type, exchange)
    if result:
        return result
    raise HTTPException(status_code=404, detail=f"Could not fetch price for {symbol}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)