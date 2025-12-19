"""
Integration Tests for Cross Optimizer Pipeline

This module tests the full pipeline from data loading through optimization,
ensuring all components work together correctly.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.data_loader import (
    load_genotype_data,
    load_phenotype_data,
    validate_data,
    align_samples,
    impute_missing_genotypes
)
from modules.genomic_prediction import GenomicPredictor
from modules.cross_optimizer import CrossOptimizer
from modules.utils import calculate_grm, generate_synthetic_data
from modules.visualizations import (
    plot_pareto_front,
    plot_grm_heatmap,
    plot_top_crosses
)


class TestDataLoader(unittest.TestCase):
    """Test data loading and validation functions."""

    @classmethod
    def setUpClass(cls):
        """Set up test data paths."""
        cls.example_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'example_data'
        )
        cls.geno_path = os.path.join(cls.example_dir, 'genotypes_example.csv')
        cls.pheno_path = os.path.join(cls.example_dir, 'phenotypes_example.csv')

    def test_load_genotype_data(self):
        """Test loading genotype data from CSV."""
        geno_df, sample_ids, marker_names = load_genotype_data(self.geno_path)

        self.assertIsInstance(geno_df, pd.DataFrame)
        self.assertEqual(len(sample_ids), 50)
        self.assertEqual(len(marker_names), 100)
        self.assertEqual(geno_df.shape, (50, 100))

    def test_load_phenotype_data(self):
        """Test loading phenotype data from CSV."""
        pheno_df, sample_ids, trait_names = load_phenotype_data(self.pheno_path)

        self.assertIsInstance(pheno_df, pd.DataFrame)
        self.assertEqual(len(sample_ids), 50)
        self.assertEqual(len(trait_names), 3)
        self.assertIn('Yield_kg_ha', trait_names)

    def test_validate_data(self):
        """Test data validation."""
        geno_df, geno_ids, _ = load_genotype_data(self.geno_path)
        pheno_df, pheno_ids, _ = load_phenotype_data(self.pheno_path)

        validation = validate_data(geno_df, pheno_df, geno_ids, pheno_ids)

        self.assertTrue(validation['valid'])
        self.assertEqual(validation['statistics']['n_common_samples'], 50)

    def test_align_samples(self):
        """Test sample alignment."""
        geno_df, geno_ids, _ = load_genotype_data(self.geno_path)
        pheno_df, pheno_ids, _ = load_phenotype_data(self.pheno_path)

        aligned_geno, aligned_pheno, common_ids = align_samples(
            geno_df, pheno_df, geno_ids, pheno_ids
        )

        self.assertEqual(len(common_ids), 50)
        self.assertEqual(len(aligned_geno), len(aligned_pheno))

    def test_impute_missing_genotypes(self):
        """Test missing genotype imputation."""
        geno_df, _, _ = load_genotype_data(self.geno_path)

        # Add some missing values
        geno_with_na = geno_df.copy()
        geno_with_na.iloc[0, 0] = np.nan

        imputed = impute_missing_genotypes(geno_with_na, method='mean')

        self.assertFalse(imputed.isna().any().any())


class TestGenomicPrediction(unittest.TestCase):
    """Test genomic prediction module."""

    @classmethod
    def setUpClass(cls):
        """Load test data."""
        example_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'example_data'
        )
        geno_path = os.path.join(example_dir, 'genotypes_example.csv')
        pheno_path = os.path.join(example_dir, 'phenotypes_example.csv')

        geno_df, geno_ids, cls.marker_names = load_genotype_data(geno_path)
        pheno_df, pheno_ids, cls.trait_names = load_phenotype_data(pheno_path)

        cls.aligned_geno, cls.aligned_pheno, cls.sample_ids = align_samples(
            geno_df, pheno_df, geno_ids, pheno_ids
        )
        cls.genotypes = cls.aligned_geno.values.astype(float)

    def test_calculate_grm(self):
        """Test genomic relationship matrix calculation."""
        grm = calculate_grm(self.genotypes)

        self.assertEqual(grm.shape, (50, 50))
        self.assertTrue(np.allclose(grm, grm.T))  # Symmetric
        self.assertTrue(np.all(np.diag(grm) > 0))  # Positive diagonal

    def test_genomic_predictor_fit(self):
        """Test genomic predictor training."""
        predictor = GenomicPredictor(alpha=1.0)

        results = predictor.fit(
            self.genotypes,
            self.aligned_pheno,
            self.trait_names,
            n_cv_folds=3  # Use 3 folds for faster testing
        )

        self.assertTrue(predictor.is_fitted)
        self.assertEqual(len(results['cv_accuracies']), 3)
        self.assertEqual(len(results['breeding_values']), 3)

        # Check accuracy is reasonable
        for trait, accuracy in results['cv_accuracies'].items():
            self.assertTrue(-1 <= accuracy <= 1)

    def test_genomic_predictor_breeding_values(self):
        """Test breeding value predictions."""
        predictor = GenomicPredictor()
        predictor.fit(self.genotypes, self.aligned_pheno, self.trait_names)

        bv = predictor.breeding_values

        for trait in self.trait_names:
            self.assertIn(trait, bv)
            self.assertEqual(len(bv[trait]), 50)

    def test_get_top_markers(self):
        """Test retrieving top markers."""
        predictor = GenomicPredictor()
        predictor.fit(self.genotypes, self.aligned_pheno, self.trait_names)

        top_markers = predictor.get_top_markers(
            self.trait_names[0],
            n_markers=10,
            marker_names=self.marker_names
        )

        self.assertEqual(len(top_markers), 10)
        self.assertIn('Marker', top_markers.columns)
        self.assertIn('Effect', top_markers.columns)


class TestCrossOptimizer(unittest.TestCase):
    """Test cross optimization module."""

    @classmethod
    def setUpClass(cls):
        """Set up optimizer with trained model."""
        example_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'example_data'
        )
        geno_path = os.path.join(example_dir, 'genotypes_example.csv')
        pheno_path = os.path.join(example_dir, 'phenotypes_example.csv')

        geno_df, geno_ids, _ = load_genotype_data(geno_path)
        pheno_df, pheno_ids, cls.trait_names = load_phenotype_data(pheno_path)

        aligned_geno, aligned_pheno, cls.sample_ids = align_samples(
            geno_df, pheno_df, geno_ids, pheno_ids
        )
        genotypes = aligned_geno.values.astype(float)

        # Train predictor
        cls.predictor = GenomicPredictor()
        cls.predictor.fit(genotypes, aligned_pheno, cls.trait_names, n_cv_folds=3)

    def test_optimizer_initialization(self):
        """Test optimizer initialization."""
        optimizer = CrossOptimizer(
            breeding_values=self.predictor.breeding_values,
            grm=self.predictor.get_grm(),
            sample_ids=self.sample_ids,
            trait_names=self.trait_names
        )

        self.assertEqual(optimizer.n_samples, 50)
        self.assertEqual(len(optimizer.trait_names), 3)

    def test_optimize_crosses(self):
        """Test cross optimization."""
        optimizer = CrossOptimizer(
            breeding_values=self.predictor.breeding_values,
            grm=self.predictor.get_grm(),
            sample_ids=self.sample_ids,
            trait_names=self.trait_names
        )

        crosses = optimizer.optimize(
            n_crosses=10,
            diversity_weight=0.5,
            min_genetic_distance=0.2,
            max_crosses_per_parent=5,  # Allow more crosses per parent
            n_generations=30,
            pop_size=80
        )

        # May return fewer if constraints limit options
        self.assertGreaterEqual(len(crosses), 1)
        self.assertLessEqual(len(crosses), 10)

        # Check cross structure
        for cross in crosses:
            self.assertIn('parent1_id', cross)
            self.assertIn('parent2_id', cross)
            self.assertIn('genetic_distance', cross)
            self.assertIn('offspring_inbreeding', cross)
            self.assertIn('predicted_offspring', cross)
            self.assertIn('overall_score', cross)

            # Check parents are different
            self.assertNotEqual(cross['parent1_id'], cross['parent2_id'])

            # Check genetic distance constraint
            self.assertGreaterEqual(cross['genetic_distance'], 0.2)

    def test_pareto_front(self):
        """Test Pareto front generation."""
        optimizer = CrossOptimizer(
            breeding_values=self.predictor.breeding_values,
            grm=self.predictor.get_grm(),
            sample_ids=self.sample_ids,
            trait_names=self.trait_names
        )

        pareto = optimizer.get_pareto_front(n_points=50)

        self.assertGreater(len(pareto), 0)
        self.assertIn('performance', pareto[0])
        self.assertIn('diversity', pareto[0])


class TestVisualizations(unittest.TestCase):
    """Test visualization functions."""

    @classmethod
    def setUpClass(cls):
        """Generate test data for visualizations."""
        cls.sample_ids = [f'Sample_{i}' for i in range(10)]
        cls.grm = np.random.rand(10, 10)
        cls.grm = (cls.grm + cls.grm.T) / 2  # Make symmetric

        cls.crosses = [
            {
                'parent1_id': 'Sample_0',
                'parent2_id': 'Sample_1',
                'parent1_values': [100, 50, 70],
                'parent2_values': [110, 55, 65],
                'predicted_offspring': [105, 52.5, 67.5],
                'genetic_distance': 0.5,
                'offspring_inbreeding': 0.1,
                'overall_score': 0.8
            },
            {
                'parent1_id': 'Sample_2',
                'parent2_id': 'Sample_3',
                'parent1_values': [95, 60, 75],
                'parent2_values': [105, 45, 68],
                'predicted_offspring': [100, 52.5, 71.5],
                'genetic_distance': 0.6,
                'offspring_inbreeding': 0.05,
                'overall_score': 0.75
            }
        ]

    def test_plot_grm_heatmap(self):
        """Test GRM heatmap creation."""
        fig = plot_grm_heatmap(self.grm, self.sample_ids)
        self.assertIsNotNone(fig)

    def test_plot_pareto_front(self):
        """Test Pareto front plot."""
        fig = plot_pareto_front(self.crosses)
        self.assertIsNotNone(fig)

    def test_plot_top_crosses(self):
        """Test top crosses bar chart."""
        fig = plot_top_crosses(self.crosses, ['Trait1', 'Trait2', 'Trait3'])
        self.assertIsNotNone(fig)


class TestEndToEnd(unittest.TestCase):
    """End-to-end integration tests."""

    def test_full_pipeline(self):
        """Test complete pipeline from data loading to optimization."""
        # Load data
        example_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'example_data'
        )
        geno_path = os.path.join(example_dir, 'genotypes_example.csv')
        pheno_path = os.path.join(example_dir, 'phenotypes_example.csv')

        geno_df, geno_ids, marker_names = load_genotype_data(geno_path)
        pheno_df, pheno_ids, trait_names = load_phenotype_data(pheno_path)

        # Validate and align
        validation = validate_data(geno_df, pheno_df, geno_ids, pheno_ids)
        self.assertTrue(validation['valid'])

        aligned_geno, aligned_pheno, sample_ids = align_samples(
            geno_df, pheno_df, geno_ids, pheno_ids
        )

        # Prepare genotypes
        genotypes = aligned_geno.values.astype(float)

        # Train model
        predictor = GenomicPredictor()
        results = predictor.fit(genotypes, aligned_pheno, trait_names, n_cv_folds=3)

        self.assertTrue(predictor.is_fitted)
        self.assertIsNotNone(predictor.get_grm())

        # Optimize crosses
        optimizer = CrossOptimizer(
            breeding_values=results['breeding_values'],
            grm=predictor.get_grm(),
            sample_ids=sample_ids,
            trait_names=trait_names
        )

        crosses = optimizer.optimize(
            n_crosses=5,
            max_crosses_per_parent=5,
            n_generations=20,
            pop_size=50
        )

        # May return fewer if constraints limit options
        self.assertGreaterEqual(len(crosses), 1)
        self.assertLessEqual(len(crosses), 5)

        # Verify cross quality
        for cross in crosses:
            # Check all expected fields exist
            self.assertIn('parent1_id', cross)
            self.assertIn('parent2_id', cross)
            self.assertIn('overall_score', cross)

            # Check predicted offspring has all traits
            self.assertEqual(len(cross['predicted_offspring']), len(trait_names))

            # Check offspring value is average of parents
            for i in range(len(trait_names)):
                expected = (cross['parent1_values'][i] + cross['parent2_values'][i]) / 2
                self.assertAlmostEqual(
                    cross['predicted_offspring'][i],
                    expected,
                    places=5
                )

        print("\n✅ Full pipeline test passed!")
        print(f"   - Loaded {len(sample_ids)} samples")
        print(f"   - Trained model with {len(trait_names)} traits")
        print(f"   - Generated {len(crosses)} cross recommendations")

    def test_synthetic_data_generation(self):
        """Test synthetic data generation utility."""
        geno_df, pheno_df = generate_synthetic_data(
            n_samples=30,
            n_markers=50,
            n_traits=2,
            seed=123
        )

        self.assertEqual(len(geno_df), 30)
        self.assertEqual(geno_df.shape[1], 51)  # 50 markers + sample ID
        self.assertEqual(len(pheno_df), 30)
        self.assertEqual(pheno_df.shape[1], 3)  # 2 traits + sample ID

        # Check genotype coding
        geno_values = geno_df.iloc[:, 1:].values
        unique = np.unique(geno_values)
        self.assertTrue(all(v in [0, 1, 2] for v in unique))


if __name__ == '__main__':
    unittest.main(verbosity=2)
