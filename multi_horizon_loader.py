"""
Multi-horizon model loader
"""
import json
import xgboost as xgb
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiHorizonLoader:
    """Load and manage models for different prediction horizons."""

    def __init__(self, model_base_dir: Path, horizons: List[int] = None):
        self.model_base_dir = Path(model_base_dir)
        self.horizons = horizons or [1, 3, 5, 10, 20]
        self.models = {}  # {horizon: {regime: model_data}}
        self.metadata = {}
        self.feature_names = None
        self.is_loaded = False

    def load_models(self):
        """Load models for all horizons."""

        logger.info(f"Loading multi-horizon models from {self.model_base_dir}")

        for horizon in self.horizons:
            model_dir = self.model_base_dir / f'horizon_{horizon}d'
            if not model_dir.exists():
                logger.warning(f"Model for {horizon}d not found at {model_dir}")
                continue

            # Load metadata
            metadata_path = model_dir / 'regime_metadata.json'
            if not metadata_path.exists():
                logger.warning(f"Metadata not found for {horizon}d")
                continue

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            # Load feature names
            feature_path = model_dir / 'feature_names.json'
            if feature_path.exists():
                with open(feature_path, 'r') as f:
                    self.feature_names = json.load(f)

            # Load models for each regime
            regime_models = {}
            for regime in metadata['regimes_trained']:
                model_path = model_dir / f'best_regime_{regime}_model.json'
                if not model_path.exists():
                    continue

                try:
                    model = xgb.XGBClassifier()
                    model.load_model(str(model_path))
                    regime_models[regime] = {
                        'model': model,
                        'feature_names': model.get_booster().feature_names
                    }
                except Exception as e:
                    logger.error(f"Failed to load {horizon}d regime {regime}: {e}")

            if regime_models:
                self.models[horizon] = {
                    'regime_models': regime_models,
                    'metadata': metadata,
                    'best_regime': metadata['best_regime'],
                    'best_regime_roc_auc': metadata['best_regime_roc_auc']
                }
                logger.info(
                    f"Loaded {len(regime_models)} models for {horizon}d horizon (Best AUC: {metadata['best_regime_roc_auc']:.4f})")

        self.is_loaded = True
        logger.info(f"Loaded models for {len(self.models)} horizons")

        return self.models

    def predict(self, features_df: pd.DataFrame, horizon: int = 5) -> Dict:
        """Make prediction for a specific horizon."""

        if not self.is_loaded:
            self.load_models()

        if horizon not in self.models:
            available = sorted(self.models.keys())
            logger.warning(f"Horizon {horizon}d not available. Using {available[0]}d")
            horizon = available[0]

        horizon_data = self.models[horizon]
        regime = self._detect_regime(features_df)

        # Get the right model
        if regime in horizon_data['regime_models']:
            model_data = horizon_data['regime_models'][regime]
        else:
            regime = horizon_data['best_regime']
            model_data = horizon_data['regime_models'][regime]

        model = model_data['model']

        # Prepare features
        X = self._prepare_features(features_df, model_data['feature_names'])

        # Predict
        prob_up = float(model.predict_proba(X)[0, 1])
        prediction = 'UP' if prob_up >= 0.5 else 'DOWN'
        confidence = abs(prob_up - 0.5) * 2

        regime_labels = {
            0: 'Low Vol / Low Trend (Range-bound)',
            1: 'Low Vol / High Trend (Steady Trend)',
            2: 'High Vol / Low Trend (Choppy)',
            3: 'High Vol / High Trend (Strong Trend)'
        }

        return {
            'success': True,
            'prediction': prediction,
            'probability_up': prob_up,
            'confidence': confidence,
            'regime': regime,
            'regime_label': regime_labels.get(regime, 'Unknown'),
            'horizon': horizon,
            'auc': horizon_data['best_regime_roc_auc'],
            'timestamp': pd.Timestamp.now().isoformat()
        }

    def predict_all_horizons(self, features_df: pd.DataFrame) -> Dict:
        """Make predictions for all available horizons."""

        if not self.is_loaded:
            self.load_models()

        results = {}
        for horizon in sorted(self.models.keys()):
            results[horizon] = self.predict(features_df, horizon)

        # Calculate consensus
        if results:
            predictions = [r['prediction'] for r in results.values()]
            probabilities = [r['probability_up'] for r in results.values()]
            confidences = [r['confidence'] for r in results.values()]

            consensus = 'UP' if predictions.count('UP') > len(predictions) / 2 else 'DOWN'

            # Weighted consensus (weight by AUC)
            aucs = [r.get('auc', 0.5) for r in results.values()]
            total_auc = sum(aucs)
            if total_auc > 0:
                weighted_prob = sum(p * a for p, a in zip(probabilities, aucs)) / total_auc
                weighted_conf = sum(c * a for c, a in zip(confidences, aucs)) / total_auc
            else:
                weighted_prob = sum(probabilities) / len(probabilities)
                weighted_conf = sum(confidences) / len(confidences)

            return {
                'horizons': results,
                'consensus': consensus,
                'avg_probability': sum(probabilities) / len(probabilities),
                'avg_confidence': sum(confidences) / len(confidences),
                'weighted_probability': weighted_prob,
                'weighted_confidence': weighted_conf,
                'n_horizons': len(results),
                'best_horizon': max(results.keys(), key=lambda h: results[h].get('auc', 0)),
                'best_auc': max(results.values(), key=lambda r: r.get('auc', 0)).get('auc', 0)
            }

        return {'error': 'No models loaded'}

    def _prepare_features(self, features_df: pd.DataFrame, model_feature_names: List[str]) -> np.ndarray:
        """Prepare features for prediction."""

        latest_data = features_df.iloc[-1:].copy()
        feature_dict = {name: 0.0 for name in model_feature_names}

        # Add numeric features
        for col in model_feature_names:
            if col in latest_data.columns:
                value = latest_data[col].iloc[0]
                if pd.isna(value):
                    value = 0.0
                feature_dict[col] = float(value)

        # Create array in the correct order
        X_array = np.array([[feature_dict[name] for name in model_feature_names]], dtype=np.float32)
        return X_array

    def _detect_regime(self, features_df: pd.DataFrame) -> int:
        """Detect market regime from features."""
        try:
            vol_10d = features_df['vol_10d'].iloc[-1] if 'vol_10d' in features_df.columns else 0
            adx = features_df['adx'].iloc[-1] if 'adx' in features_df.columns else 20

            is_high_vol = vol_10d > 0.02
            is_strong_trend = adx > 25

            if is_high_vol and is_strong_trend:
                return 3
            elif is_high_vol and not is_strong_trend:
                return 2
            elif not is_high_vol and is_strong_trend:
                return 1
            else:
                return 0
        except:
            return 0

    def get_available_horizons(self) -> List[int]:
        """Get list of available horizons."""
        return sorted(self.models.keys())

    def get_best_horizon(self) -> int:
        """Get the horizon with the best performance."""
        if not self.is_loaded:
            self.load_models()

        if not self.models:
            return 5

        best_horizon = max(self.models.keys(),
                           key=lambda h: self.models[h].get('best_regime_roc_auc', 0))
        return best_horizon

    def get_horizon_performance(self) -> Dict:
        """Get performance metrics for all horizons."""
        if not self.is_loaded:
            self.load_models()

        return {
            h: {
                'best_regime': self.models[h]['best_regime'],
                'roc_auc': self.models[h]['best_regime_roc_auc']
            }
            for h in sorted(self.models.keys())
        }