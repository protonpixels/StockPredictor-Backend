"""
Model loading and prediction - Handles Index one-hot encoding with proper ordering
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

class ModelLoader:
    """Load and manage XGBoost models."""

    def __init__(self, model_dir: Path, feature_names_path: Path):
        self.model_dir = Path(model_dir)
        self.feature_names_path = Path(feature_names_path)
        self.models = {}
        self.metadata = None
        self.feature_names = None
        self.numeric_features = None
        self.index_columns = None
        self.is_loaded = False
        self._try_fallback_paths()

    def _try_fallback_paths(self):
        """Check if models exist, try fallback paths if not."""
        if not self.model_dir.exists():
            fallbacks = [
                Path("./regime_models"),
                Path("../outputs_optimized/regime_models"),
                Path("regime_models"),
                Path.cwd() / "regime_models",
                Path.cwd().parent / "regime_models",
            ]
            for fb in fallbacks:
                if fb.exists():
                    logger.info(f"Using fallback model path: {fb}")
                    self.model_dir = fb
                    break

        if not self.feature_names_path.exists():
            fallbacks = [
                Path("outputs_optimized/feature_names.json"),
                Path("../outputs_optimized/feature_names.json"),
                Path("feature_names.json"),
                Path.cwd() / "feature_names.json",
                Path.cwd().parent / "feature_names.json",
            ]
            for fb in fallbacks:
                if fb.exists():
                    logger.info(f"Using fallback feature names path: {fb}")
                    self.feature_names_path = fb
                    break

    def load_models(self):
        """Load all regime models and metadata."""
        try:
            logger.info(f"Looking for models in: {self.model_dir}")
            logger.info(f"Looking for features in: {self.feature_names_path}")

            if not self.model_dir.exists():
                raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

            # Check for metadata file
            metadata_path = self.model_dir / 'regime_metadata.json'
            if not metadata_path.exists():
                raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

            # Load metadata
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Loaded metadata with {len(self.metadata.get('regimes_trained', []))} regimes")

            # Check for feature names
            if not self.feature_names_path.exists():
                raise FileNotFoundError(f"Feature names file not found: {self.feature_names_path}")

            with open(self.feature_names_path, 'r') as f:
                self.feature_names = json.load(f)
            logger.info(f"Loaded {len(self.feature_names)} feature names")

            # Separate index columns from numeric features
            self.index_columns = [col for col in self.feature_names if col.startswith('Index_')]
            self.numeric_features = [col for col in self.feature_names if not col.startswith('Index_')]
            logger.info(f"Found {len(self.index_columns)} index columns")
            logger.info(f"Found {len(self.numeric_features)} numeric features")

            # Load each regime model and get their actual feature count
            loaded_count = 0
            regimes_trained = self.metadata.get('regimes_trained', [])

            for regime in regimes_trained:
                model_path = self.model_dir / f'best_regime_{regime}_model.json'
                if not model_path.exists():
                    logger.warning(f"Model file not found: {model_path}")
                    continue

                try:
                    model = xgb.XGBClassifier()
                    model.load_model(str(model_path))

                    # Get the model's feature count from the booster
                    booster = model.get_booster()
                    model_feature_names = booster.feature_names
                    model_feature_count = len(model_feature_names) if model_feature_names else 0

                    logger.info(f"Loaded model for regime {regime} with {model_feature_count} features")

                    # Store the model and its feature names
                    self.models[regime] = {
                        'model': model,
                        'feature_names': model_feature_names,
                        'feature_count': model_feature_count
                    }
                    loaded_count += 1
                except Exception as e:
                    logger.error(f"Failed to load model for regime {regime}: {e}")

            if loaded_count == 0:
                raise FileNotFoundError(f"No model files found in {self.model_dir}")

            # Find the minimum feature count among models
            # (in case different regimes have different feature counts)
            self.model_feature_counts = {
                regime: data['feature_count']
                for regime, data in self.models.items()
            }
            self.min_feature_count = min(self.model_feature_counts.values())
            self.max_feature_count = max(self.model_feature_counts.values())

            if self.min_feature_count != self.max_feature_count:
                logger.warning(f"Models have different feature counts: {self.model_feature_counts}")

            # Use the first model's feature names as the reference
            first_model = list(self.models.values())[0]
            self.model_feature_names = first_model['feature_names']
            self.model_feature_count = first_model['feature_count']

            logger.info(f"Using model with {self.model_feature_count} features")

            self.is_loaded = True
            logger.info(f"✅ Successfully loaded {loaded_count} regime models")
            logger.info(f"Best regime: {self.metadata.get('best_regime', 'N/A')}")

        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise

    def _prepare_features(self, features_df: pd.DataFrame, index_name: str, regime: int) -> np.ndarray:
        """
        Prepare features with proper one-hot encoding and ordering.
        Uses the model's actual feature names.
        """
        try:
            # Get the model's feature names for this regime
            model_data = self.models.get(regime)
            if model_data is None:
                # Fallback to first model
                model_data = list(self.models.values())[0]

            model_feature_names = model_data['feature_names']
            model_feature_count = model_data['feature_count']

            logger.info(f"Preparing features for regime {regime} with {model_feature_count} features")

            # Get the latest row of data
            latest_data = features_df.iloc[-1:].copy()

            # Start with all features set to 0
            feature_dict = {name: 0.0 for name in model_feature_names}

            # Add numeric features
            for col in self.numeric_features:
                if col in latest_data.columns and col in model_feature_names:
                    value = latest_data[col].iloc[0]
                    if pd.isna(value):
                        value = 0.0
                    feature_dict[col] = float(value)

            # Add index dummies
            if index_name:
                # Try exact match
                matched_col = None
                for col in model_feature_names:
                    if col.startswith('Index_'):
                        idx_value = col.replace('Index_', '')
                        if idx_value == index_name:
                            matched_col = col
                            break

                # Try case-insensitive match if no exact match
                if matched_col is None and index_name:
                    index_name_lower = index_name.lower()
                    for col in model_feature_names:
                        if col.startswith('Index_'):
                            idx_value = col.replace('Index_', '').lower()
                            if idx_value == index_name_lower:
                                matched_col = col
                                break

                # If still no match, default to NYA or first index
                if matched_col is None:
                    for col in model_feature_names:
                        if col.startswith('Index_') and 'NYA' in col:
                            matched_col = col
                            break
                    if matched_col is None:
                        for col in model_feature_names:
                            if col.startswith('Index_'):
                                matched_col = col
                                break
                    if matched_col:
                        logger.warning(f"Index '{index_name}' not found, defaulting to {matched_col}")

                if matched_col:
                    feature_dict[matched_col] = 1.0

            # Create array in the correct order
            X_array = np.array([[feature_dict[name] for name in model_feature_names]], dtype=np.float32)

            # Verify shape
            if X_array.shape[1] != model_feature_count:
                logger.error(f"Feature shape mismatch: got {X_array.shape[1]}, expected {model_feature_count}")
                # Try to fix by padding or truncating
                if X_array.shape[1] < model_feature_count:
                    # Pad with zeros
                    pad_width = model_feature_count - X_array.shape[1]
                    X_array = np.pad(X_array, ((0, 0), (0, pad_width)), mode='constant')
                else:
                    # Truncate
                    X_array = X_array[:, :model_feature_count]

            return X_array

        except Exception as e:
            logger.error(f"Error preparing features: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def predict(self, features_df: pd.DataFrame) -> Dict:
        """
        Make a prediction using the appropriate regime model.
        """
        if not self.is_loaded:
            try:
                self.load_models()
            except Exception as e:
                return {
                    'success': False,
                    'error': f"Models not loaded: {str(e)}"
                }

        try:
            # Get the index name
            index_name = features_df['Index'].iloc[-1] if 'Index' in features_df.columns else None

            # Detect regime
            regime = self._detect_regime(features_df)

            # Get the right model
            if regime in self.models:
                model_data = self.models[regime]
                model = model_data['model']
            else:
                # Fallback to best model
                regime = self.metadata.get('best_regime', list(self.models.keys())[0])
                model_data = self.models.get(regime, list(self.models.values())[0])
                model = model_data['model']

            # Prepare features as numpy array
            X_array = self._prepare_features(features_df, index_name, regime)

            # Predict using numpy array
            prob_up = float(model.predict_proba(X_array)[0, 1])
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
                'model_used': f'Regime {regime} Model',
                'index_used': index_name or 'Unknown',
                'timestamp': pd.Timestamp.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'success': False,
                'error': str(e)
            }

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
            return self.metadata.get('best_regime', 0)