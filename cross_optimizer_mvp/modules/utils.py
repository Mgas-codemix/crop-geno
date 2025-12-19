"""
Utility Functions for Cross Optimizer MVP

This module provides helper functions for genomic calculations, data generation,
and result formatting used throughout the cross optimization pipeline.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_grm(genotype_matrix: np.ndarray) -> np.ndarray:
    """
    Calculate the Genomic Relationship Matrix (GRM) from SNP genotype data.

    Uses the VanRaden (2008) method 1:
    G = (M * M.T) / (2 * sum(p * (1-p)))

    where M is the centered genotype matrix and p is the allele frequency.

    Args:
        genotype_matrix: numpy array of shape (n_samples, n_markers) with values 0, 1, or 2

    Returns:
        numpy array of shape (n_samples, n_samples) representing the GRM

    Raises:
        ValueError: If genotype matrix contains invalid values
    """
    logger.info(f"Calculating GRM for {genotype_matrix.shape[0]} samples and {genotype_matrix.shape[1]} markers")

    # Validate input
    unique_vals = np.unique(genotype_matrix[~np.isnan(genotype_matrix)])
    if not all(v in [0, 1, 2] for v in unique_vals):
        raise ValueError("Genotype matrix must contain only values 0, 1, or 2")

    # Calculate allele frequencies (p)
    p = np.nanmean(genotype_matrix, axis=0) / 2.0

    # Handle markers with no variation (p = 0 or p = 1)
    valid_markers = (p > 0.01) & (p < 0.99)
    if np.sum(~valid_markers) > 0:
        logger.warning(f"Removing {np.sum(~valid_markers)} monomorphic markers from GRM calculation")

    genotype_filtered = genotype_matrix[:, valid_markers]
    p_filtered = p[valid_markers]

    # Center the genotype matrix: M = X - 2p
    M = genotype_filtered - 2 * p_filtered

    # Calculate scaling factor: 2 * sum(p * (1-p))
    scaling_factor = 2.0 * np.sum(p_filtered * (1 - p_filtered))

    if scaling_factor == 0:
        raise ValueError("Scaling factor is zero - check for genetic variation in the data")

    # Calculate GRM: G = (M * M.T) / scaling_factor
    grm = np.dot(M, M.T) / scaling_factor

    logger.info(f"GRM calculated successfully. Shape: {grm.shape}")

    return grm


def calculate_inbreeding_coefficient(grm: np.ndarray) -> np.ndarray:
    """
    Calculate inbreeding coefficients from the diagonal of the GRM.

    The inbreeding coefficient F is estimated as F = G_ii - 1,
    where G_ii is the diagonal element of the GRM.

    Args:
        grm: Genomic relationship matrix of shape (n_samples, n_samples)

    Returns:
        numpy array of inbreeding coefficients for each sample
    """
    diagonal = np.diag(grm)
    inbreeding_coef = diagonal - 1.0

    logger.info(f"Inbreeding coefficients calculated. Mean F: {np.mean(inbreeding_coef):.4f}")

    return inbreeding_coef


def calculate_genetic_distance(
    grm: np.ndarray,
    parent1_idx: int,
    parent2_idx: int
) -> float:
    """
    Calculate genetic distance between two individuals using the GRM.

    Genetic distance is calculated as 1 - genomic relationship coefficient.
    Higher values indicate more distantly related individuals.

    Args:
        grm: Genomic relationship matrix
        parent1_idx: Index of first parent in the GRM
        parent2_idx: Index of second parent in the GRM

    Returns:
        Genetic distance value (0 to ~2, where 0 = identical, 1 = unrelated)
    """
    relationship = grm[parent1_idx, parent2_idx]
    distance = 1.0 - relationship
    return max(0.0, distance)  # Ensure non-negative


def calculate_pairwise_distances(grm: np.ndarray) -> np.ndarray:
    """
    Calculate pairwise genetic distances for all individuals.

    Args:
        grm: Genomic relationship matrix

    Returns:
        Distance matrix of shape (n_samples, n_samples)
    """
    return 1.0 - grm


def predict_offspring_value(
    parent1_value: float,
    parent2_value: float
) -> float:
    """
    Predict the breeding value of offspring from a cross.

    Under additive genetic model, offspring value is the average of parental values.

    Args:
        parent1_value: Breeding value of parent 1
        parent2_value: Breeding value of parent 2

    Returns:
        Predicted offspring breeding value
    """
    return (parent1_value + parent2_value) / 2.0


def calculate_cross_inbreeding(
    grm: np.ndarray,
    parent1_idx: int,
    parent2_idx: int
) -> float:
    """
    Calculate expected inbreeding coefficient of offspring from a cross.

    The expected inbreeding of offspring equals half the relationship
    between the parents: F_offspring = 0.5 * G_ij

    Args:
        grm: Genomic relationship matrix
        parent1_idx: Index of first parent
        parent2_idx: Index of second parent

    Returns:
        Expected inbreeding coefficient of offspring
    """
    relationship = grm[parent1_idx, parent2_idx]
    return 0.5 * relationship


def format_results_for_export(
    crosses: List[Dict[str, Any]],
    sample_ids: List[str],
    trait_names: List[str]
) -> pd.DataFrame:
    """
    Format optimization results for CSV export.

    Args:
        crosses: List of cross dictionaries from optimizer
        sample_ids: List of sample IDs
        trait_names: List of trait names

    Returns:
        DataFrame formatted for export
    """
    rows = []
    for i, cross in enumerate(crosses):
        row = {
            'Rank': i + 1,
            'Parent_1_ID': sample_ids[cross['parent1_idx']],
            'Parent_2_ID': sample_ids[cross['parent2_idx']],
            'Genetic_Distance': round(cross['genetic_distance'], 4),
            'Expected_Offspring_Inbreeding': round(cross['offspring_inbreeding'], 4),
        }

        # Add trait-specific predicted values
        for j, trait in enumerate(trait_names):
            row[f'Parent_1_{trait}'] = round(cross['parent1_values'][j], 4)
            row[f'Parent_2_{trait}'] = round(cross['parent2_values'][j], 4)
            row[f'Predicted_Offspring_{trait}'] = round(cross['predicted_offspring'][j], 4)

        row['Overall_Score'] = round(cross.get('overall_score', 0), 4)
        rows.append(row)

    return pd.DataFrame(rows)


def generate_synthetic_data(
    n_samples: int = 50,
    n_markers: int = 100,
    n_traits: int = 3,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic genotype and phenotype data for testing.

    Creates realistic data with correlations between markers and traits,
    simulating a breeding population.

    Args:
        n_samples: Number of samples (individuals)
        n_markers: Number of SNP markers
        n_traits: Number of traits
        seed: Random seed for reproducibility

    Returns:
        Tuple of (genotype_df, phenotype_df)
    """
    logger.info(f"Generating synthetic data: {n_samples} samples, {n_markers} markers, {n_traits} traits")

    np.random.seed(seed)

    # Generate sample IDs
    sample_ids = [f"Sample_{i+1:03d}" for i in range(n_samples)]

    # Generate marker names
    marker_names = [f"SNP_{i+1:04d}" for i in range(n_markers)]

    # Generate allele frequencies (uniform between 0.1 and 0.9)
    allele_freqs = np.random.uniform(0.1, 0.9, n_markers)

    # Generate genotypes based on HWE
    genotypes = np.zeros((n_samples, n_markers), dtype=int)
    for j in range(n_markers):
        p = allele_freqs[j]
        # Generate genotypes: 0, 1, 2 based on binomial
        genotypes[:, j] = np.random.binomial(2, p, n_samples)

    # Create genotype DataFrame
    genotype_df = pd.DataFrame(genotypes, columns=marker_names)
    genotype_df.insert(0, 'Sample_ID', sample_ids)

    # Generate phenotypes with genetic effects
    trait_names = ['Yield_kg_ha', 'Plant_Height_cm', 'Days_to_Flower'][:n_traits]

    # Generate marker effects (some markers have larger effects)
    n_qtl = min(20, n_markers)  # Number of QTL
    qtl_indices = np.random.choice(n_markers, n_qtl, replace=False)

    # Base trait parameters (mean, std, heritability)
    trait_params = {
        'Yield_kg_ha': {'mean': 5000, 'std': 800, 'h2': 0.4},
        'Plant_Height_cm': {'mean': 120, 'std': 15, 'h2': 0.6},
        'Days_to_Flower': {'mean': 75, 'std': 8, 'h2': 0.7}
    }

    phenotypes = np.zeros((n_samples, n_traits))

    for t, trait in enumerate(trait_names):
        params = trait_params[trait]

        # Generate QTL effects
        qtl_effects = np.zeros(n_markers)
        qtl_effects[qtl_indices] = np.random.normal(0, params['std'] * 0.1, n_qtl)

        # Genetic value = sum of marker effects
        genetic_value = np.dot(genotypes, qtl_effects)
        genetic_value = (genetic_value - np.mean(genetic_value)) / (np.std(genetic_value) + 1e-6)
        genetic_value = genetic_value * params['std'] * np.sqrt(params['h2'])

        # Environmental effect
        env_std = params['std'] * np.sqrt(1 - params['h2'])
        env_effect = np.random.normal(0, env_std, n_samples)

        # Total phenotype
        phenotypes[:, t] = params['mean'] + genetic_value + env_effect

    # Add some trait correlations (yield negatively correlated with days to flower)
    if n_traits >= 3:
        correlation_factor = -0.3
        phenotypes[:, 0] += correlation_factor * (phenotypes[:, 2] - np.mean(phenotypes[:, 2]))

    # Create phenotype DataFrame
    phenotype_df = pd.DataFrame(phenotypes, columns=trait_names)
    phenotype_df.insert(0, 'Sample_ID', sample_ids)

    # Round phenotype values appropriately
    if 'Yield_kg_ha' in trait_names:
        phenotype_df['Yield_kg_ha'] = phenotype_df['Yield_kg_ha'].round(1)
    if 'Plant_Height_cm' in trait_names:
        phenotype_df['Plant_Height_cm'] = phenotype_df['Plant_Height_cm'].round(1)
    if 'Days_to_Flower' in trait_names:
        phenotype_df['Days_to_Flower'] = phenotype_df['Days_to_Flower'].round(0).astype(int)

    logger.info("Synthetic data generated successfully")

    return genotype_df, phenotype_df


def normalize_breeding_values(values: np.ndarray) -> np.ndarray:
    """
    Normalize breeding values to 0-1 scale for multi-objective optimization.

    Args:
        values: Array of breeding values

    Returns:
        Normalized values between 0 and 1
    """
    min_val = np.min(values)
    max_val = np.max(values)

    if max_val - min_val < 1e-6:
        return np.ones_like(values) * 0.5

    return (values - min_val) / (max_val - min_val)


def validate_numeric_range(
    value: float,
    min_val: float,
    max_val: float,
    name: str
) -> float:
    """
    Validate that a numeric value is within expected range.

    Args:
        value: Value to validate
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        name: Name of the parameter for error messages

    Returns:
        Validated value (clipped if necessary)

    Raises:
        ValueError: If value is not numeric
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a numeric value")

    if value < min_val:
        logger.warning(f"{name} ({value}) below minimum ({min_val}), clipping")
        value = min_val
    elif value > max_val:
        logger.warning(f"{name} ({value}) above maximum ({max_val}), clipping")
        value = max_val

    return value


def get_summary_statistics(df: pd.DataFrame, exclude_cols: List[str] = None) -> pd.DataFrame:
    """
    Calculate summary statistics for numeric columns in a DataFrame.

    Args:
        df: Input DataFrame
        exclude_cols: Columns to exclude from summary

    Returns:
        DataFrame with summary statistics
    """
    if exclude_cols is None:
        exclude_cols = []

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]

    stats = df[numeric_cols].describe()
    stats.loc['missing'] = df[numeric_cols].isna().sum()

    return stats
