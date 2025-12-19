"""
Data Loading Module for Cross Optimizer MVP

This module provides functions to load and validate genotype and phenotype data
from CSV files for use in genomic prediction and cross optimization.
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


def load_genotype_data(
    file_path: str,
    sample_id_col: str = 'Sample_ID'
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Load genotype data from a CSV file.

    Expected format:
    - First column: Sample IDs
    - Remaining columns: SNP markers with genotypes coded as 0, 1, or 2
      (0 = homozygous reference, 1 = heterozygous, 2 = homozygous alternate)

    Args:
        file_path: Path to the CSV file or file-like object
        sample_id_col: Name of the column containing sample IDs

    Returns:
        Tuple of:
        - DataFrame with genotype data
        - List of sample IDs
        - List of marker names

    Raises:
        DataValidationError: If data format is invalid
    """
    logger.info(f"Loading genotype data from {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise DataValidationError(f"Failed to read genotype file: {str(e)}")

    # Identify sample ID column
    if sample_id_col not in df.columns:
        # Try to use the first column as sample IDs
        sample_id_col = df.columns[0]
        logger.warning(f"'Sample_ID' column not found, using '{sample_id_col}' as sample IDs")

    # Extract sample IDs and marker data
    sample_ids = df[sample_id_col].astype(str).tolist()
    marker_cols = [col for col in df.columns if col != sample_id_col]

    if len(marker_cols) == 0:
        raise DataValidationError("No marker columns found in genotype file")

    # Get marker data
    genotype_df = df[marker_cols].copy()

    logger.info(f"Loaded {len(sample_ids)} samples and {len(marker_cols)} markers")

    return genotype_df, sample_ids, marker_cols


def load_phenotype_data(
    file_path: str,
    sample_id_col: str = 'Sample_ID'
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Load phenotype data from a CSV file.

    Expected format:
    - First column: Sample IDs
    - Remaining columns: Trait values (numeric)

    Args:
        file_path: Path to the CSV file or file-like object
        sample_id_col: Name of the column containing sample IDs

    Returns:
        Tuple of:
        - DataFrame with phenotype data
        - List of sample IDs
        - List of trait names

    Raises:
        DataValidationError: If data format is invalid
    """
    logger.info(f"Loading phenotype data from {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise DataValidationError(f"Failed to read phenotype file: {str(e)}")

    # Identify sample ID column
    if sample_id_col not in df.columns:
        sample_id_col = df.columns[0]
        logger.warning(f"'Sample_ID' column not found, using '{sample_id_col}' as sample IDs")

    # Extract sample IDs and trait data
    sample_ids = df[sample_id_col].astype(str).tolist()
    trait_cols = [col for col in df.columns if col != sample_id_col]

    if len(trait_cols) == 0:
        raise DataValidationError("No trait columns found in phenotype file")

    # Get trait data
    phenotype_df = df[trait_cols].copy()

    logger.info(f"Loaded {len(sample_ids)} samples and {len(trait_cols)} traits")

    return phenotype_df, sample_ids, trait_cols


def validate_data(
    genotype_df: pd.DataFrame,
    phenotype_df: pd.DataFrame,
    geno_sample_ids: List[str],
    pheno_sample_ids: List[str]
) -> Dict[str, Any]:
    """
    Validate genotype and phenotype data for compatibility and correctness.

    Performs the following checks:
    1. Sample ID matching between genotype and phenotype files
    2. Genotype values are coded as 0, 1, or 2
    3. Missing value summary
    4. Basic data integrity checks

    Args:
        genotype_df: DataFrame with genotype data
        phenotype_df: DataFrame with phenotype data
        geno_sample_ids: Sample IDs from genotype file
        pheno_sample_ids: Sample IDs from phenotype file

    Returns:
        Dictionary containing validation results and statistics

    Raises:
        DataValidationError: If critical validation fails
    """
    logger.info("Validating data...")

    validation_results = {
        'valid': True,
        'warnings': [],
        'errors': [],
        'statistics': {}
    }

    # Check 1: Sample ID matching
    geno_set = set(geno_sample_ids)
    pheno_set = set(pheno_sample_ids)

    common_samples = geno_set.intersection(pheno_set)
    geno_only = geno_set - pheno_set
    pheno_only = pheno_set - geno_set

    validation_results['statistics']['n_common_samples'] = len(common_samples)
    validation_results['statistics']['n_geno_only'] = len(geno_only)
    validation_results['statistics']['n_pheno_only'] = len(pheno_only)

    if len(common_samples) == 0:
        error_msg = "No common samples found between genotype and phenotype files"
        validation_results['errors'].append(error_msg)
        validation_results['valid'] = False
        raise DataValidationError(error_msg)

    if len(geno_only) > 0:
        validation_results['warnings'].append(
            f"{len(geno_only)} samples in genotype file not in phenotype file"
        )

    if len(pheno_only) > 0:
        validation_results['warnings'].append(
            f"{len(pheno_only)} samples in phenotype file not in genotype file"
        )

    # Check 2: Genotype values
    genotype_values = genotype_df.values.flatten()
    genotype_values = genotype_values[~np.isnan(genotype_values)]
    unique_values = np.unique(genotype_values)

    invalid_values = [v for v in unique_values if v not in [0, 1, 2]]
    if len(invalid_values) > 0:
        validation_results['warnings'].append(
            f"Found non-standard genotype values: {invalid_values}. Expected 0, 1, or 2."
        )

    # Check 3: Missing values in genotype data
    geno_missing = genotype_df.isna().sum().sum()
    geno_missing_pct = (geno_missing / genotype_df.size) * 100
    validation_results['statistics']['genotype_missing_count'] = int(geno_missing)
    validation_results['statistics']['genotype_missing_pct'] = round(geno_missing_pct, 2)

    if geno_missing_pct > 20:
        validation_results['warnings'].append(
            f"High missing rate in genotype data: {geno_missing_pct:.1f}%"
        )

    # Check 4: Missing values in phenotype data
    pheno_missing = phenotype_df.isna().sum().sum()
    pheno_missing_pct = (pheno_missing / phenotype_df.size) * 100
    validation_results['statistics']['phenotype_missing_count'] = int(pheno_missing)
    validation_results['statistics']['phenotype_missing_pct'] = round(pheno_missing_pct, 2)

    if pheno_missing_pct > 20:
        validation_results['warnings'].append(
            f"High missing rate in phenotype data: {pheno_missing_pct:.1f}%"
        )

    # Check 5: Phenotype data is numeric
    non_numeric_traits = []
    for col in phenotype_df.columns:
        if not pd.api.types.is_numeric_dtype(phenotype_df[col]):
            non_numeric_traits.append(col)

    if non_numeric_traits:
        error_msg = f"Non-numeric trait columns found: {non_numeric_traits}"
        validation_results['errors'].append(error_msg)
        validation_results['valid'] = False

    # Check 6: Data dimensions
    validation_results['statistics']['n_samples_geno'] = len(geno_sample_ids)
    validation_results['statistics']['n_samples_pheno'] = len(pheno_sample_ids)
    validation_results['statistics']['n_markers'] = genotype_df.shape[1]
    validation_results['statistics']['n_traits'] = phenotype_df.shape[1]

    # Add marker statistics
    marker_means = genotype_df.mean()
    maf = marker_means / 2
    maf = np.minimum(maf, 1 - maf)  # Minor allele frequency
    validation_results['statistics']['mean_maf'] = round(maf.mean(), 4)
    validation_results['statistics']['monomorphic_markers'] = int((maf < 0.01).sum())

    # Add trait statistics
    trait_stats = {}
    for col in phenotype_df.columns:
        trait_stats[col] = {
            'mean': round(phenotype_df[col].mean(), 2),
            'std': round(phenotype_df[col].std(), 2),
            'min': round(phenotype_df[col].min(), 2),
            'max': round(phenotype_df[col].max(), 2)
        }
    validation_results['statistics']['trait_stats'] = trait_stats

    logger.info(f"Validation complete. Valid: {validation_results['valid']}")

    return validation_results


def align_samples(
    genotype_df: pd.DataFrame,
    phenotype_df: pd.DataFrame,
    geno_sample_ids: List[str],
    pheno_sample_ids: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Align genotype and phenotype data to have matching samples in the same order.

    Args:
        genotype_df: DataFrame with genotype data
        phenotype_df: DataFrame with phenotype data
        geno_sample_ids: Sample IDs from genotype file
        pheno_sample_ids: Sample IDs from phenotype file

    Returns:
        Tuple of:
        - Aligned genotype DataFrame
        - Aligned phenotype DataFrame
        - List of common sample IDs
    """
    # Find common samples
    common_samples = list(set(geno_sample_ids).intersection(set(pheno_sample_ids)))
    common_samples.sort()

    # Create index mappings
    geno_idx_map = {sid: idx for idx, sid in enumerate(geno_sample_ids)}
    pheno_idx_map = {sid: idx for idx, sid in enumerate(pheno_sample_ids)}

    # Align data
    geno_indices = [geno_idx_map[sid] for sid in common_samples]
    pheno_indices = [pheno_idx_map[sid] for sid in common_samples]

    aligned_geno = genotype_df.iloc[geno_indices].reset_index(drop=True)
    aligned_pheno = phenotype_df.iloc[pheno_indices].reset_index(drop=True)

    logger.info(f"Aligned {len(common_samples)} common samples")

    return aligned_geno, aligned_pheno, common_samples


def impute_missing_genotypes(
    genotype_df: pd.DataFrame,
    method: str = 'mean'
) -> pd.DataFrame:
    """
    Impute missing genotype values.

    Args:
        genotype_df: DataFrame with genotype data
        method: Imputation method ('mean', 'mode', or 'zero')

    Returns:
        DataFrame with imputed values
    """
    df = genotype_df.copy()

    n_missing = df.isna().sum().sum()
    if n_missing == 0:
        return df

    logger.info(f"Imputing {n_missing} missing genotype values using {method} method")

    if method == 'mean':
        # Impute with column means (rounded to nearest integer for genotypes)
        for col in df.columns:
            if df[col].isna().any():
                mean_val = round(df[col].mean())
                df[col] = df[col].fillna(mean_val)

    elif method == 'mode':
        # Impute with most frequent value
        for col in df.columns:
            if df[col].isna().any():
                mode_val = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else 1
                df[col] = df[col].fillna(mode_val)

    elif method == 'zero':
        df = df.fillna(0)

    else:
        raise ValueError(f"Unknown imputation method: {method}")

    return df


def get_data_summary(
    genotype_df: pd.DataFrame,
    phenotype_df: pd.DataFrame,
    sample_ids: List[str],
    marker_names: List[str],
    trait_names: List[str]
) -> str:
    """
    Generate a human-readable summary of the loaded data.

    Args:
        genotype_df: DataFrame with genotype data
        phenotype_df: DataFrame with phenotype data
        sample_ids: List of sample IDs
        marker_names: List of marker names
        trait_names: List of trait names

    Returns:
        Formatted string with data summary
    """
    summary_lines = [
        "=" * 50,
        "DATA SUMMARY",
        "=" * 50,
        "",
        f"Number of samples: {len(sample_ids)}",
        f"Number of SNP markers: {len(marker_names)}",
        f"Number of traits: {len(trait_names)}",
        "",
        "Traits:",
    ]

    for trait in trait_names:
        if trait in phenotype_df.columns:
            mean = phenotype_df[trait].mean()
            std = phenotype_df[trait].std()
            summary_lines.append(f"  - {trait}: mean = {mean:.2f}, std = {std:.2f}")

    # Genotype statistics
    summary_lines.extend([
        "",
        "Genotype Statistics:",
        f"  - Missing values: {genotype_df.isna().sum().sum()}",
    ])

    # Calculate MAF
    marker_means = genotype_df.mean()
    maf = marker_means / 2
    maf = np.minimum(maf, 1 - maf)
    summary_lines.append(f"  - Mean MAF: {maf.mean():.4f}")
    summary_lines.append(f"  - Monomorphic markers (MAF < 0.01): {(maf < 0.01).sum()}")

    summary_lines.append("=" * 50)

    return "\n".join(summary_lines)
