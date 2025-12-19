"""
Cross Optimization Module for Cross Optimizer MVP

This module implements multi-objective optimization using NSGA-II algorithm
to recommend optimal crosses between parent plants based on predicted
breeding values, genetic diversity, and inbreeding avoidance.
"""

import logging
import random
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from deap import base, creator, tools, algorithms

from .utils import (
    calculate_genetic_distance,
    calculate_cross_inbreeding,
    predict_offspring_value,
    normalize_breeding_values
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CrossOptimizer:
    """
    Multi-objective optimizer for recommending plant crosses.

    Uses NSGA-II algorithm to optimize for:
    1. Maximize predicted offspring performance (breeding value)
    2. Maximize genetic diversity between parents
    3. Minimize expected inbreeding in offspring

    Attributes:
        breeding_values: Dictionary of breeding values per trait
        grm: Genomic relationship matrix
        sample_ids: List of sample IDs
        n_samples: Number of samples
        trait_names: List of trait names
    """

    def __init__(
        self,
        breeding_values: Dict[str, np.ndarray],
        grm: np.ndarray,
        sample_ids: List[str],
        trait_names: List[str],
        trait_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the CrossOptimizer.

        Args:
            breeding_values: Dictionary mapping trait names to breeding value arrays
            grm: Genomic relationship matrix (n_samples x n_samples)
            sample_ids: List of sample IDs
            trait_names: List of trait names for optimization
            trait_weights: Optional weights for each trait (default: equal weights)
        """
        self.breeding_values = breeding_values
        self.grm = grm
        self.sample_ids = sample_ids
        self.n_samples = len(sample_ids)
        self.trait_names = trait_names

        # Set trait weights
        if trait_weights is None:
            self.trait_weights = {t: 1.0 / len(trait_names) for t in trait_names}
        else:
            self.trait_weights = trait_weights

        # Pre-compute normalized breeding values for optimization
        self.normalized_bv = {}
        for trait in trait_names:
            self.normalized_bv[trait] = normalize_breeding_values(
                self.breeding_values[trait]
            )

        # Pre-compute combined breeding values
        self.combined_bv = self._compute_combined_bv()

        # Pre-compute genetic distance matrix
        self.distance_matrix = 1.0 - grm

        logger.info(f"CrossOptimizer initialized with {self.n_samples} samples")

    def _compute_combined_bv(self) -> np.ndarray:
        """Compute weighted combined breeding values."""
        combined = np.zeros(self.n_samples)
        for trait in self.trait_names:
            weight = self.trait_weights.get(trait, 1.0 / len(self.trait_names))
            combined += weight * self.normalized_bv[trait]
        return combined

    def optimize(
        self,
        n_crosses: int = 20,
        diversity_weight: float = 0.5,
        min_genetic_distance: float = 0.3,
        max_crosses_per_parent: int = 3,
        pop_size: int = 100,
        n_generations: int = 50,
        mutation_rate: float = 0.2,
        crossover_rate: float = 0.8,
        seed: int = 42,
        progress_callback: Optional[callable] = None
    ) -> List[Dict[str, Any]]:
        """
        Run NSGA-II optimization to find optimal crosses.

        Args:
            n_crosses: Number of crosses to recommend
            diversity_weight: Weight for diversity objective (0-1)
            min_genetic_distance: Minimum distance between parents (0-1)
            max_crosses_per_parent: Maximum times a parent can be used
            pop_size: Population size for genetic algorithm
            n_generations: Number of generations to run
            mutation_rate: Probability of mutation
            crossover_rate: Probability of crossover
            seed: Random seed for reproducibility
            progress_callback: Optional callback for progress updates

        Returns:
            List of dictionaries containing recommended crosses
        """
        logger.info(f"Starting optimization for {n_crosses} crosses")
        random.seed(seed)
        np.random.seed(seed)

        # Generate all valid crosses
        valid_crosses = self._generate_valid_crosses(min_genetic_distance)
        logger.info(f"Found {len(valid_crosses)} valid crosses")

        if len(valid_crosses) < n_crosses:
            logger.warning(
                f"Only {len(valid_crosses)} valid crosses found, "
                f"reducing target from {n_crosses}"
            )
            n_crosses = max(1, len(valid_crosses))

        # Setup DEAP framework
        self._setup_deap(len(valid_crosses), n_crosses, diversity_weight)

        # Create initial population
        toolbox = self._create_toolbox(
            valid_crosses,
            n_crosses,
            max_crosses_per_parent,
            diversity_weight
        )

        # Run NSGA-II
        population = toolbox.population(n=pop_size)

        # Evaluate initial population
        fitnesses = list(map(toolbox.evaluate, population))
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        # Evolution loop
        for gen in range(n_generations):
            if progress_callback:
                progress_callback(
                    (gen + 1) / n_generations,
                    f"Generation {gen + 1}/{n_generations}"
                )

            # Select next generation
            offspring = algorithms.varAnd(
                population, toolbox, crossover_rate, mutation_rate
            )

            # Evaluate offspring
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = list(map(toolbox.evaluate, invalid_ind))
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

            # Select survivors using NSGA-II
            population = toolbox.select(population + offspring, pop_size)

        # Get best solution (from Pareto front)
        best_individual = self._select_best(population)

        # Convert solution to cross recommendations
        recommended_crosses = self._decode_solution(
            best_individual, valid_crosses
        )

        # Sort by overall score
        recommended_crosses.sort(key=lambda x: x['overall_score'], reverse=True)

        logger.info(f"Optimization complete. Returning {len(recommended_crosses)} crosses")

        return recommended_crosses

    def _generate_valid_crosses(
        self,
        min_distance: float
    ) -> List[Tuple[int, int]]:
        """Generate all valid parent pairs that meet distance threshold."""
        valid_crosses = []

        for i in range(self.n_samples):
            for j in range(i + 1, self.n_samples):
                distance = self.distance_matrix[i, j]
                if distance >= min_distance:
                    valid_crosses.append((i, j))

        return valid_crosses

    def _setup_deap(
        self,
        n_valid_crosses: int,
        n_select: int,
        diversity_weight: float
    ):
        """Setup DEAP creator classes."""
        # Clean up any existing classes
        if 'FitnessMulti' in creator.__dict__:
            del creator.FitnessMulti
        if 'Individual' in creator.__dict__:
            del creator.Individual

        # Create fitness class (maximize all objectives)
        # Objectives: (performance, diversity, -inbreeding)
        creator.create("FitnessMulti", base.Fitness, weights=(1.0, diversity_weight, -1.0))
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    def _create_toolbox(
        self,
        valid_crosses: List[Tuple[int, int]],
        n_crosses: int,
        max_per_parent: int,
        diversity_weight: float
    ) -> base.Toolbox:
        """Create DEAP toolbox with operators."""
        toolbox = base.Toolbox()

        # Individual is a binary mask over valid crosses
        n_valid = len(valid_crosses)

        def create_individual():
            """Create random individual with exactly n_crosses selected."""
            ind = [0] * n_valid
            selected = random.sample(range(n_valid), min(n_crosses, n_valid))
            for idx in selected:
                ind[idx] = 1
            return creator.Individual(ind)

        toolbox.register("individual", create_individual)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)

        # Evaluation function
        def evaluate(individual):
            """Evaluate fitness of an individual."""
            selected_indices = [i for i, v in enumerate(individual) if v == 1]

            if len(selected_indices) == 0:
                return (0.0, 0.0, 1.0)  # Bad fitness

            # Count parent usage
            parent_counts = {}
            for idx in selected_indices:
                p1, p2 = valid_crosses[idx]
                parent_counts[p1] = parent_counts.get(p1, 0) + 1
                parent_counts[p2] = parent_counts.get(p2, 0) + 1

            # Penalty for over-using parents
            overuse_penalty = sum(
                max(0, count - max_per_parent)
                for count in parent_counts.values()
            ) * 0.1

            # Calculate objectives
            total_performance = 0
            total_diversity = 0
            total_inbreeding = 0

            for idx in selected_indices:
                p1, p2 = valid_crosses[idx]

                # Performance: average of parent breeding values
                performance = (self.combined_bv[p1] + self.combined_bv[p2]) / 2
                total_performance += performance

                # Diversity: genetic distance
                diversity = self.distance_matrix[p1, p2]
                total_diversity += diversity

                # Inbreeding: relationship between parents
                inbreeding = calculate_cross_inbreeding(self.grm, p1, p2)
                total_inbreeding += inbreeding

            n_selected = len(selected_indices)
            avg_performance = total_performance / n_selected
            avg_diversity = total_diversity / n_selected
            avg_inbreeding = total_inbreeding / n_selected

            # Apply penalty
            avg_performance -= overuse_penalty

            return (avg_performance, avg_diversity, avg_inbreeding)

        toolbox.register("evaluate", evaluate)

        # Genetic operators
        toolbox.register("mate", tools.cxTwoPoint)

        def mutate(individual):
            """Custom mutation that maintains constraint on number of selected."""
            for i in range(len(individual)):
                if random.random() < 0.05:  # Per-bit mutation rate
                    individual[i] = 1 - individual[i]

            # Fix number of selected crosses
            selected = sum(individual)
            if selected > n_crosses:
                # Remove random selections
                selected_indices = [i for i, v in enumerate(individual) if v == 1]
                to_remove = random.sample(selected_indices, selected - n_crosses)
                for idx in to_remove:
                    individual[idx] = 0
            elif selected < n_crosses:
                # Add random selections
                unselected = [i for i, v in enumerate(individual) if v == 0]
                to_add = random.sample(unselected, min(n_crosses - selected, len(unselected)))
                for idx in to_add:
                    individual[idx] = 1

            return (individual,)

        toolbox.register("mutate", mutate)
        toolbox.register("select", tools.selNSGA2)

        return toolbox

    def _select_best(self, population: List) -> List:
        """Select best individual from final population."""
        # Get Pareto front
        pareto_front = tools.sortNondominated(population, len(population), first_front_only=True)[0]

        # From Pareto front, select individual with best combined score
        best = max(pareto_front, key=lambda ind: sum(ind.fitness.values))
        return best

    def _decode_solution(
        self,
        individual: List,
        valid_crosses: List[Tuple[int, int]]
    ) -> List[Dict[str, Any]]:
        """Decode binary solution to list of cross recommendations."""
        selected_indices = [i for i, v in enumerate(individual) if v == 1]

        crosses = []
        for idx in selected_indices:
            p1_idx, p2_idx = valid_crosses[idx]

            # Get breeding values for each trait
            p1_values = [self.breeding_values[t][p1_idx] for t in self.trait_names]
            p2_values = [self.breeding_values[t][p2_idx] for t in self.trait_names]

            # Predicted offspring values (average of parents)
            offspring_values = [
                predict_offspring_value(p1_values[i], p2_values[i])
                for i in range(len(self.trait_names))
            ]

            # Calculate metrics
            genetic_distance = self.distance_matrix[p1_idx, p2_idx]
            offspring_inbreeding = calculate_cross_inbreeding(self.grm, p1_idx, p2_idx)

            # Calculate overall score
            performance_score = (self.combined_bv[p1_idx] + self.combined_bv[p2_idx]) / 2
            overall_score = (
                0.5 * performance_score +
                0.3 * genetic_distance +
                0.2 * (1 - offspring_inbreeding)
            )

            cross_info = {
                'parent1_idx': p1_idx,
                'parent2_idx': p2_idx,
                'parent1_id': self.sample_ids[p1_idx],
                'parent2_id': self.sample_ids[p2_idx],
                'parent1_values': p1_values,
                'parent2_values': p2_values,
                'predicted_offspring': offspring_values,
                'genetic_distance': genetic_distance,
                'offspring_inbreeding': offspring_inbreeding,
                'overall_score': overall_score
            }

            crosses.append(cross_info)

        return crosses

    def get_pareto_front(
        self,
        n_points: int = 100,
        min_genetic_distance: float = 0.3
    ) -> List[Dict[str, float]]:
        """
        Calculate points on the Pareto front for visualization.

        This samples crosses and calculates their objective values
        to show the performance-diversity trade-off.

        Args:
            n_points: Number of points to sample
            min_genetic_distance: Minimum distance threshold

        Returns:
            List of dictionaries with performance and diversity values
        """
        valid_crosses = self._generate_valid_crosses(min_genetic_distance)

        points = []
        for p1_idx, p2_idx in valid_crosses[:n_points]:
            performance = (self.combined_bv[p1_idx] + self.combined_bv[p2_idx]) / 2
            diversity = self.distance_matrix[p1_idx, p2_idx]
            inbreeding = calculate_cross_inbreeding(self.grm, p1_idx, p2_idx)

            points.append({
                'performance': performance,
                'diversity': diversity,
                'inbreeding': inbreeding,
                'parent1': self.sample_ids[p1_idx],
                'parent2': self.sample_ids[p2_idx]
            })

        return points


def run_cross_optimization(
    breeding_values: Dict[str, np.ndarray],
    grm: np.ndarray,
    sample_ids: List[str],
    trait_names: List[str],
    n_crosses: int = 20,
    diversity_weight: float = 0.5,
    min_genetic_distance: float = 0.3,
    trait_weights: Optional[Dict[str, float]] = None,
    progress_callback: Optional[callable] = None
) -> Tuple[CrossOptimizer, List[Dict[str, Any]]]:
    """
    Convenience function to run cross optimization.

    Args:
        breeding_values: Dictionary of breeding values per trait
        grm: Genomic relationship matrix
        sample_ids: List of sample IDs
        trait_names: List of trait names
        n_crosses: Number of crosses to recommend
        diversity_weight: Weight for diversity objective
        min_genetic_distance: Minimum genetic distance threshold
        trait_weights: Optional trait weights
        progress_callback: Optional progress callback

    Returns:
        Tuple of (optimizer, recommended_crosses)
    """
    optimizer = CrossOptimizer(
        breeding_values=breeding_values,
        grm=grm,
        sample_ids=sample_ids,
        trait_names=trait_names,
        trait_weights=trait_weights
    )

    crosses = optimizer.optimize(
        n_crosses=n_crosses,
        diversity_weight=diversity_weight,
        min_genetic_distance=min_genetic_distance,
        progress_callback=progress_callback
    )

    return optimizer, crosses
