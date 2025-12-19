"""
Genomic Prediction Module for Cross Optimizer MVP

This module implements Ridge Regression BLUP (rrBLUP) for genomic prediction
of breeding values from SNP marker data.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy import stats

from .utils import calculate_grm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GenomicPredictor:
    """
    Genomic prediction model using Ridge Regression (rrBLUP approximation).

    This class implements genomic prediction for breeding value estimation
    using marker data. It supports training on multiple traits and provides
    cross-validation for accuracy assessment.

    Attributes:
        alpha: Ridge regularization parameter
        models: Dictionary of trained models for each trait
        scalers: Dictionary of feature scalers for each trait
        breeding_values: Dictionary of predicted breeding values
        cv_accuracies: Dictionary of cross-validation accuracies
        marker_effects: Dictionary of marker effects for each trait
        grm: Genomic relationship matrix
    """

    def __init__(self, alpha: float = 1.0):
        """
        Initialize the GenomicPredictor.

        Args:
            alpha: Ridge regularization parameter. Higher values = more regularization.
                   Default of 1.0 works well for most genomic prediction scenarios.
        """
        self.alpha = alpha
        self.models: Dict[str, Ridge] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.breeding_values: Dict[str, np.ndarray] = {}
        self.cv_accuracies: Dict[str, float] = {}
        self.marker_effects: Dict[str, np.ndarray] = {}
        self.grm: Optional[np.ndarray] = None
        self._is_fitted = False

    def fit(
        self,
        genotypes: np.ndarray,
        phenotypes: pd.DataFrame,
        trait_names: List[str],
        n_cv_folds: int = 5,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        Train genomic prediction models for specified traits.

        Fits Ridge Regression models to predict each trait from marker data.
        Also performs cross-validation to estimate prediction accuracy.

        Args:
            genotypes: Array of shape (n_samples, n_markers) with genotype values
            phenotypes: DataFrame with trait values
            trait_names: List of trait column names to predict
            n_cv_folds: Number of folds for cross-validation
            progress_callback: Optional callback function for progress updates

        Returns:
            Dictionary containing:
            - 'cv_accuracies': Cross-validation accuracies per trait
            - 'breeding_values': Predicted breeding values per trait
            - 'marker_effects': Marker effects per trait

        Raises:
            ValueError: If genotypes and phenotypes have different number of samples
        """
        n_samples, n_markers = genotypes.shape

        if n_samples != len(phenotypes):
            raise ValueError(
                f"Genotype ({n_samples}) and phenotype ({len(phenotypes)}) "
                "sample counts don't match"
            )

        logger.info(f"Training models for {len(trait_names)} traits")
        logger.info(f"Data: {n_samples} samples, {n_markers} markers")

        # Calculate GRM for later use
        logger.info("Calculating genomic relationship matrix...")
        self.grm = calculate_grm(genotypes)

        results = {
            'cv_accuracies': {},
            'breeding_values': {},
            'marker_effects': {},
            'cv_predictions': {}
        }

        total_steps = len(trait_names)

        for i, trait in enumerate(trait_names):
            if progress_callback:
                progress_callback((i + 1) / total_steps, f"Training model for {trait}")

            logger.info(f"Training model for trait: {trait}")

            # Get phenotype values
            y = phenotypes[trait].values

            # Handle missing values in phenotype
            valid_mask = ~np.isnan(y)
            X_valid = genotypes[valid_mask]
            y_valid = y[valid_mask]

            if len(y_valid) < 10:
                logger.warning(f"Too few valid samples for {trait} ({len(y_valid)}), skipping")
                continue

            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_valid)
            self.scalers[trait] = scaler

            # Cross-validation
            cv_accuracy, cv_predictions = self._cross_validate(
                X_scaled, y_valid, n_folds=n_cv_folds
            )
            self.cv_accuracies[trait] = cv_accuracy
            results['cv_accuracies'][trait] = cv_accuracy
            results['cv_predictions'][trait] = {
                'observed': y_valid,
                'predicted': cv_predictions
            }

            logger.info(f"  CV accuracy (correlation): {cv_accuracy:.4f}")

            # Train final model on all data
            model = Ridge(alpha=self.alpha)
            model.fit(X_scaled, y_valid)
            self.models[trait] = model

            # Store marker effects
            self.marker_effects[trait] = model.coef_
            results['marker_effects'][trait] = model.coef_

            # Predict breeding values for all samples
            X_all_scaled = scaler.transform(genotypes)
            breeding_values = model.predict(X_all_scaled)
            self.breeding_values[trait] = breeding_values
            results['breeding_values'][trait] = breeding_values

        self._is_fitted = True
        logger.info("Model training complete")

        return results

    def _cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5
    ) -> Tuple[float, np.ndarray]:
        """
        Perform k-fold cross-validation to estimate prediction accuracy.

        Args:
            X: Scaled feature matrix
            y: Target values
            n_folds: Number of CV folds

        Returns:
            Tuple of (accuracy, predictions)
            - accuracy: Pearson correlation between predicted and observed
            - predictions: Array of CV predictions for each sample
        """
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        predictions = np.full(len(y), np.nan)

        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train = y[train_idx]

            model = Ridge(alpha=self.alpha)
            model.fit(X_train, y_train)

            predictions[test_idx] = model.predict(X_test)

        # Calculate accuracy as Pearson correlation
        valid_mask = ~np.isnan(predictions)
        if valid_mask.sum() < 10:
            return 0.0, predictions

        correlation, _ = stats.pearsonr(y[valid_mask], predictions[valid_mask])

        return correlation, predictions

    def predict(
        self,
        genotypes: np.ndarray,
        trait_names: Optional[List[str]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Predict breeding values for new samples.

        Args:
            genotypes: Array of shape (n_samples, n_markers)
            trait_names: List of traits to predict (default: all trained traits)

        Returns:
            Dictionary mapping trait names to predicted breeding values

        Raises:
            ValueError: If model is not fitted
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        if trait_names is None:
            trait_names = list(self.models.keys())

        predictions = {}

        for trait in trait_names:
            if trait not in self.models:
                logger.warning(f"No model found for trait: {trait}")
                continue

            scaler = self.scalers[trait]
            model = self.models[trait]

            X_scaled = scaler.transform(genotypes)
            predictions[trait] = model.predict(X_scaled)

        return predictions

    def get_top_markers(
        self,
        trait: str,
        n_markers: int = 20,
        marker_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Get the top contributing markers for a trait.

        Args:
            trait: Trait name
            n_markers: Number of top markers to return
            marker_names: Optional list of marker names

        Returns:
            DataFrame with top markers and their effects

        Raises:
            ValueError: If trait is not in the model
        """
        if trait not in self.marker_effects:
            raise ValueError(f"No marker effects found for trait: {trait}")

        effects = self.marker_effects[trait]
        abs_effects = np.abs(effects)

        # Get indices of top markers by absolute effect
        top_indices = np.argsort(abs_effects)[::-1][:n_markers]

        if marker_names is None:
            marker_names = [f"Marker_{i}" for i in range(len(effects))]

        top_markers = pd.DataFrame({
            'Marker': [marker_names[i] for i in top_indices],
            'Effect': effects[top_indices],
            'Abs_Effect': abs_effects[top_indices],
            'Rank': range(1, n_markers + 1)
        })

        return top_markers

    def get_breeding_value_summary(self) -> pd.DataFrame:
        """
        Get summary statistics for predicted breeding values.

        Returns:
            DataFrame with mean, std, min, max for each trait
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")

        summary_data = []

        for trait, values in self.breeding_values.items():
            summary_data.append({
                'Trait': trait,
                'Mean': np.mean(values),
                'Std': np.std(values),
                'Min': np.min(values),
                'Max': np.max(values),
                'CV_Accuracy': self.cv_accuracies.get(trait, np.nan)
            })

        return pd.DataFrame(summary_data)

    def get_sample_rankings(
        self,
        trait: str,
        sample_ids: List[str],
        top_n: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Rank samples by their predicted breeding values for a trait.

        Args:
            trait: Trait name
            sample_ids: List of sample IDs
            top_n: Number of top samples to return (None = all)

        Returns:
            DataFrame with sample rankings
        """
        if trait not in self.breeding_values:
            raise ValueError(f"No breeding values found for trait: {trait}")

        values = self.breeding_values[trait]

        # Create ranking DataFrame
        df = pd.DataFrame({
            'Sample_ID': sample_ids,
            'Breeding_Value': values
        })

        df = df.sort_values('Breeding_Value', ascending=False)
        df['Rank'] = range(1, len(df) + 1)

        if top_n is not None:
            df = df.head(top_n)

        return df.reset_index(drop=True)

    def get_combined_breeding_values(
        self,
        weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        Calculate combined breeding values across traits.

        Args:
            weights: Dictionary mapping trait names to weights.
                     If None, uses equal weights for all traits.

        Returns:
            Array of combined breeding values
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")

        traits = list(self.breeding_values.keys())

        if weights is None:
            weights = {trait: 1.0 / len(traits) for trait in traits}

        # Normalize each trait to 0-1 scale before combining
        combined = np.zeros(len(next(iter(self.breeding_values.values()))))

        for trait in traits:
            values = self.breeding_values[trait]
            weight = weights.get(trait, 0)

            # Normalize to 0-1
            min_val, max_val = np.min(values), np.max(values)
            if max_val > min_val:
                normalized = (values - min_val) / (max_val - min_val)
            else:
                normalized = np.ones_like(values) * 0.5

            combined += weight * normalized

        return combined

    @property
    def is_fitted(self) -> bool:
        """Check if the model has been fitted."""
        return self._is_fitted

    def get_grm(self) -> Optional[np.ndarray]:
        """Get the genomic relationship matrix."""
        return self.grm


def train_genomic_model(
    genotypes: np.ndarray,
    phenotypes: pd.DataFrame,
    trait_names: List[str],
    alpha: float = 1.0,
    n_cv_folds: int = 5,
    progress_callback: Optional[callable] = None
) -> Tuple[GenomicPredictor, Dict[str, Any]]:
    """
    Convenience function to train a genomic prediction model.

    Args:
        genotypes: Array of shape (n_samples, n_markers)
        phenotypes: DataFrame with trait values
        trait_names: List of traits to predict
        alpha: Ridge regularization parameter
        n_cv_folds: Number of CV folds
        progress_callback: Optional progress callback

    Returns:
        Tuple of (trained model, training results)
    """
    model = GenomicPredictor(alpha=alpha)
    results = model.fit(
        genotypes,
        phenotypes,
        trait_names,
        n_cv_folds=n_cv_folds,
        progress_callback=progress_callback
    )
    return model, results
