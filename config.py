"""
Configuration for the Stock Predictor API
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Settings
    API_KEY = os.getenv('API_KEY', 'your-secret-api-key-here')
    API_KEY_NAME = "X-API-Key"

    # Model Settings
    PROJECT_ROOT = Path(__file__).parent.parent

    # Point to your trained multi-horizon models
    # Convert to Path object for proper path joining
    MODEL_BASE_DIR = Path("./multi_horizon_models")

    # Available horizons (trained models)
    HORIZONS = [1, 3, 5, 10, 20]
    DEFAULT_HORIZON = 10  # Best balance of signal and frequency

    # Primary horizons for trading (best performers)
    PRIMARY_HORIZONS = [10, 20]
    CONFIRMATION_HORIZONS = [3]  # For short-term confirmation

    # Feature names path (use the 5-day model as reference)
    FEATURE_NAMES_PATH = MODEL_BASE_DIR / "horizon_5d" / "feature_names.json"

    # Rate Limiting
    RATE_LIMIT_REQUESTS = 100
    RATE_LIMIT_PERIOD = 3600

    # Data Sources
    YFINANCE_ENABLED = True
    CCXT_ENABLED = True

    # Supported exchanges for crypto
    SUPPORTED_EXCHANGES = ['binance', 'coinbase', 'kraken', 'bybit']

    # Cache settings
    CACHE_TTL = 300