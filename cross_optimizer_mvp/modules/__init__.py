"""
Cross Optimizer MVP - Modules Package

This package contains the core modules for the AI-Powered Cross Design Optimizer:
- data_loader: Data loading and validation functions
- genomic_prediction: Machine learning models for breeding value prediction
- cross_optimizer: Multi-objective optimization for cross selection
- visualizations: Interactive plotting functions
- utils: Helper and utility functions
"""

from .data_loader import load_genotype_data, load_phenotype_data, validate_data
from .genomic_prediction import GenomicPredictor
from .cross_optimizer import CrossOptimizer
from .visualizations import (
    plot_pareto_front,
    plot_grm_heatmap,
    plot_top_crosses,
    plot_predicted_vs_observed,
    plot_breeding_value_distribution
)
from .utils import (
    calculate_grm,
    calculate_inbreeding_coefficient,
    calculate_genetic_distance,
    generate_synthetic_data
)

__all__ = [
    'load_genotype_data',
    'load_phenotype_data',
    'validate_data',
    'GenomicPredictor',
    'CrossOptimizer',
    'plot_pareto_front',
    'plot_grm_heatmap',
    'plot_top_crosses',
    'plot_predicted_vs_observed',
    'plot_breeding_value_distribution',
    'calculate_grm',
    'calculate_inbreeding_coefficient',
    'calculate_genetic_distance',
    'generate_synthetic_data'
]
