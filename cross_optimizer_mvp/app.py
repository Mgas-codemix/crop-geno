"""
AI-Powered Cross Design Optimizer for Crop Breeding Programs

A Streamlit application that helps plant breeders decide which parent plants
to cross to produce the best offspring using genomic prediction and
multi-objective optimization.
"""

import os
import sys
import logging
from io import StringIO

import streamlit as st
import pandas as pd
import numpy as np

# Add modules to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.data_loader import (
    load_genotype_data,
    load_phenotype_data,
    validate_data,
    align_samples,
    impute_missing_genotypes,
    get_data_summary
)
from modules.genomic_prediction import GenomicPredictor
from modules.cross_optimizer import CrossOptimizer
from modules.visualizations import (
    plot_pareto_front,
    plot_grm_heatmap,
    plot_top_crosses,
    plot_predicted_vs_observed,
    plot_breeding_value_distribution,
    create_results_summary_table,
    plot_inbreeding_distribution
)
from modules.utils import format_results_for_export

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Cross Design Optimizer",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'data_loaded': False,
        'model_trained': False,
        'optimization_complete': False,
        'genotype_df': None,
        'phenotype_df': None,
        'sample_ids': None,
        'marker_names': None,
        'trait_names': None,
        'predictor': None,
        'training_results': None,
        'optimizer': None,
        'recommended_crosses': None,
        'validation_results': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_example_data():
    """Load the example datasets."""
    example_dir = os.path.join(os.path.dirname(__file__), 'example_data')
    geno_path = os.path.join(example_dir, 'genotypes_example.csv')
    pheno_path = os.path.join(example_dir, 'phenotypes_example.csv')

    if not os.path.exists(geno_path) or not os.path.exists(pheno_path):
        st.error("Example data files not found. Please ensure the example_data directory exists.")
        return False

    try:
        genotype_df, geno_ids, marker_names = load_genotype_data(geno_path)
        phenotype_df, pheno_ids, trait_names = load_phenotype_data(pheno_path)

        validation = validate_data(genotype_df, phenotype_df, geno_ids, pheno_ids)
        aligned_geno, aligned_pheno, common_ids = align_samples(
            genotype_df, phenotype_df, geno_ids, pheno_ids
        )

        st.session_state.genotype_df = aligned_geno
        st.session_state.phenotype_df = aligned_pheno
        st.session_state.sample_ids = common_ids
        st.session_state.marker_names = marker_names
        st.session_state.trait_names = trait_names
        st.session_state.validation_results = validation
        st.session_state.data_loaded = True

        return True
    except Exception as e:
        st.error(f"Error loading example data: {str(e)}")
        return False


def render_sidebar():
    """Render the sidebar with controls."""
    st.sidebar.title("🌱 Cross Optimizer")
    st.sidebar.markdown("---")

    # Data upload section
    st.sidebar.header("📁 Data Input")

    # Quick start with example data
    if st.sidebar.button("🚀 Load Example Data", help="Load synthetic example data to try the app"):
        if load_example_data():
            st.sidebar.success("Example data loaded!")
            st.rerun()

    st.sidebar.markdown("**Or upload your own data:**")

    # File uploaders
    geno_file = st.sidebar.file_uploader(
        "Genotype Data (CSV)",
        type=['csv'],
        help="CSV file with samples in rows, SNP markers in columns (0/1/2 coding)"
    )

    pheno_file = st.sidebar.file_uploader(
        "Phenotype Data (CSV)",
        type=['csv'],
        help="CSV file with samples in rows, traits in columns"
    )

    if geno_file and pheno_file:
        if st.sidebar.button("📤 Load Uploaded Data"):
            try:
                genotype_df, geno_ids, marker_names = load_genotype_data(geno_file)
                phenotype_df, pheno_ids, trait_names = load_phenotype_data(pheno_file)

                validation = validate_data(genotype_df, phenotype_df, geno_ids, pheno_ids)
                aligned_geno, aligned_pheno, common_ids = align_samples(
                    genotype_df, phenotype_df, geno_ids, pheno_ids
                )

                st.session_state.genotype_df = aligned_geno
                st.session_state.phenotype_df = aligned_pheno
                st.session_state.sample_ids = common_ids
                st.session_state.marker_names = marker_names
                st.session_state.trait_names = trait_names
                st.session_state.validation_results = validation
                st.session_state.data_loaded = True
                st.sidebar.success("Data loaded successfully!")
                st.rerun()

            except Exception as e:
                st.sidebar.error(f"Error loading data: {str(e)}")

    st.sidebar.markdown("---")

    # Trait selection (only if data is loaded)
    if st.session_state.data_loaded:
        st.sidebar.header("🎯 Trait Selection")
        selected_traits = st.sidebar.multiselect(
            "Select traits to optimize",
            options=st.session_state.trait_names,
            default=st.session_state.trait_names,
            help="Choose which traits to include in the optimization"
        )

        st.sidebar.markdown("---")

        # Optimization parameters
        st.sidebar.header("⚙️ Optimization Settings")

        n_crosses = st.sidebar.slider(
            "Number of crosses to recommend",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help="How many cross recommendations to generate"
        )

        diversity_weight = st.sidebar.slider(
            "Diversity weight",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="Higher values prioritize genetic diversity over performance"
        )

        min_distance = st.sidebar.slider(
            "Minimum parent distance",
            min_value=0.1,
            max_value=0.8,
            value=0.3,
            step=0.05,
            help="Minimum genetic distance required between parents"
        )

        st.sidebar.markdown("---")

        # Run button
        run_clicked = st.sidebar.button(
            "🔬 Run Optimization",
            type="primary",
            use_container_width=True
        )

        return {
            'selected_traits': selected_traits,
            'n_crosses': n_crosses,
            'diversity_weight': diversity_weight,
            'min_distance': min_distance,
            'run_clicked': run_clicked
        }

    return None


def render_data_summary():
    """Render the data summary section."""
    st.header("📊 Data Summary")

    if not st.session_state.data_loaded:
        st.info("👆 Load data using the sidebar to get started.")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Samples", len(st.session_state.sample_ids))

    with col2:
        st.metric("SNP Markers", len(st.session_state.marker_names))

    with col3:
        st.metric("Traits", len(st.session_state.trait_names))

    # Validation results
    if st.session_state.validation_results:
        val = st.session_state.validation_results

        if val['warnings']:
            with st.expander("⚠️ Warnings"):
                for warning in val['warnings']:
                    st.warning(warning)

        # Trait statistics
        with st.expander("📈 Trait Statistics"):
            if 'trait_stats' in val['statistics']:
                trait_stats = val['statistics']['trait_stats']
                stats_df = pd.DataFrame(trait_stats).T
                stats_df.index.name = 'Trait'
                st.dataframe(stats_df.style.format("{:.2f}"))

        # Data preview
        with st.expander("🔍 Data Preview"):
            st.markdown("**Phenotype Data (first 5 rows):**")
            preview_df = st.session_state.phenotype_df.head()
            preview_df.insert(0, 'Sample_ID', st.session_state.sample_ids[:5])
            st.dataframe(preview_df)


def render_model_results():
    """Render the model training results section."""
    st.header("🧬 Genomic Prediction Model")

    if not st.session_state.model_trained:
        st.info("Model will be trained when you run optimization.")
        return

    results = st.session_state.training_results

    # CV accuracy metrics
    st.subheader("Cross-Validation Accuracy")

    cv_cols = st.columns(len(results['cv_accuracies']))
    for i, (trait, accuracy) in enumerate(results['cv_accuracies'].items()):
        with cv_cols[i]:
            st.metric(
                trait,
                f"{accuracy:.3f}",
                help="Pearson correlation between predicted and observed values"
            )

    # Prediction plots
    st.subheader("Predicted vs Observed")

    tab_names = list(results['cv_predictions'].keys())
    tabs = st.tabs(tab_names)

    for i, trait in enumerate(tab_names):
        with tabs[i]:
            cv_data = results['cv_predictions'][trait]
            fig = plot_predicted_vs_observed(
                cv_data['observed'],
                cv_data['predicted'],
                trait
            )
            st.plotly_chart(fig, use_container_width=True)

    # Breeding value distributions
    st.subheader("Breeding Value Distributions")
    fig = plot_breeding_value_distribution(
        results['breeding_values'],
        st.session_state.sample_ids
    )
    st.plotly_chart(fig, use_container_width=True)


def render_optimization_results():
    """Render the optimization results section."""
    st.header("🏆 Recommended Crosses")

    if not st.session_state.optimization_complete:
        st.info("Run optimization to see recommendations.")
        return

    crosses = st.session_state.recommended_crosses
    trait_names = st.session_state.trait_names

    # Summary metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        avg_score = np.mean([c['overall_score'] for c in crosses])
        st.metric("Average Score", f"{avg_score:.3f}")
    with col2:
        avg_diversity = np.mean([c['genetic_distance'] for c in crosses])
        st.metric("Average Diversity", f"{avg_diversity:.3f}")
    with col3:
        avg_inbreeding = np.mean([c['offspring_inbreeding'] for c in crosses])
        st.metric("Average Expected Inbreeding", f"{avg_inbreeding:.3f}")

    # Results table
    st.subheader("Top Crosses")
    results_df = create_results_summary_table(crosses, trait_names)
    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # Download button
    export_df = format_results_for_export(
        crosses,
        st.session_state.sample_ids,
        trait_names
    )

    csv_buffer = StringIO()
    export_df.to_csv(csv_buffer, index=False)
    csv_data = csv_buffer.getvalue()

    st.download_button(
        label="📥 Download Results (CSV)",
        data=csv_data,
        file_name="cross_recommendations.csv",
        mime="text/csv"
    )


def render_visualizations():
    """Render visualization tabs."""
    st.header("📈 Visualizations")

    if not st.session_state.optimization_complete:
        st.info("Run optimization to see visualizations.")
        return

    crosses = st.session_state.recommended_crosses
    predictor = st.session_state.predictor
    optimizer = st.session_state.optimizer

    tabs = st.tabs([
        "Pareto Front",
        "Top Crosses",
        "Relationship Matrix",
        "Inbreeding Distribution"
    ])

    with tabs[0]:
        st.subheader("Performance vs Diversity Trade-off")
        pareto_points = optimizer.get_pareto_front(n_points=200)
        fig = plot_pareto_front(crosses, pareto_points)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("""
        **Interpretation:** Each point represents a potential cross.
        The colored markers are your recommended crosses.
        Points in the upper-right corner offer the best balance of high performance and high diversity.
        """)

    with tabs[1]:
        st.subheader("Top Crosses Comparison")
        fig = plot_top_crosses(crosses, st.session_state.trait_names)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("""
        **Interpretation:** Horizontal bars show the overall score and genetic diversity
        for each recommended cross. Longer bars indicate better values.
        """)

    with tabs[2]:
        st.subheader("Genomic Relationship Matrix")
        grm = predictor.get_grm()
        fig = plot_grm_heatmap(grm, st.session_state.sample_ids)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("""
        **Interpretation:** Red indicates closely related individuals, blue indicates
        distantly related individuals. Crosses between distantly related parents
        will have higher genetic diversity.
        """)

    with tabs[3]:
        st.subheader("Expected Offspring Inbreeding")
        fig = plot_inbreeding_distribution(crosses)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("""
        **Interpretation:** Lower inbreeding coefficients are better.
        The recommended crosses have been optimized to minimize inbreeding
        while maintaining good performance.
        """)


def run_pipeline(params):
    """Run the full optimization pipeline."""
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        # Step 1: Prepare data
        status_text.text("Preparing data...")
        progress_bar.progress(0.1)

        genotypes = st.session_state.genotype_df.values.astype(float)
        genotypes = impute_missing_genotypes(
            pd.DataFrame(genotypes)
        ).values

        phenotypes = st.session_state.phenotype_df[params['selected_traits']]

        # Step 2: Train model
        status_text.text("Training genomic prediction model...")
        progress_bar.progress(0.2)

        predictor = GenomicPredictor(alpha=1.0)

        def model_progress(pct, msg):
            progress_bar.progress(0.2 + pct * 0.4)
            status_text.text(msg)

        training_results = predictor.fit(
            genotypes,
            phenotypes,
            params['selected_traits'],
            n_cv_folds=5,
            progress_callback=model_progress
        )

        st.session_state.predictor = predictor
        st.session_state.training_results = training_results
        st.session_state.model_trained = True

        # Step 3: Run optimization
        status_text.text("Running cross optimization...")
        progress_bar.progress(0.6)

        optimizer = CrossOptimizer(
            breeding_values=training_results['breeding_values'],
            grm=predictor.get_grm(),
            sample_ids=st.session_state.sample_ids,
            trait_names=params['selected_traits']
        )

        def opt_progress(pct, msg):
            progress_bar.progress(0.6 + pct * 0.35)
            status_text.text(msg)

        crosses = optimizer.optimize(
            n_crosses=params['n_crosses'],
            diversity_weight=params['diversity_weight'],
            min_genetic_distance=params['min_distance'],
            progress_callback=opt_progress
        )

        st.session_state.optimizer = optimizer
        st.session_state.recommended_crosses = crosses
        st.session_state.optimization_complete = True

        progress_bar.progress(1.0)
        status_text.text("Optimization complete!")

        return True

    except Exception as e:
        st.error(f"Error during optimization: {str(e)}")
        logger.exception("Pipeline error")
        return False


def main():
    """Main application entry point."""
    init_session_state()

    # Render sidebar and get parameters
    params = render_sidebar()

    # Main page content
    st.title("🌱 AI-Powered Cross Design Optimizer")
    st.markdown("""
    **Optimize plant breeding crosses using genomic prediction and multi-objective optimization.**

    This tool helps plant breeders select optimal parent combinations by:
    - Predicting offspring performance using genomic markers
    - Maximizing genetic diversity
    - Minimizing inbreeding

    👈 **Get started by loading the example data or uploading your own data in the sidebar.**
    """)

    st.markdown("---")

    # Data summary section
    render_data_summary()

    # Run optimization if button clicked
    if params and params['run_clicked']:
        if not params['selected_traits']:
            st.error("Please select at least one trait to optimize.")
        else:
            st.markdown("---")
            st.header("🔄 Running Pipeline")
            if run_pipeline(params):
                st.success("✅ Optimization completed successfully!")
                st.rerun()

    st.markdown("---")

    # Model results section
    render_model_results()

    st.markdown("---")

    # Optimization results section
    render_optimization_results()

    st.markdown("---")

    # Visualizations section
    render_visualizations()

    # Help section
    with st.expander("ℹ️ Help & Documentation"):
        st.markdown("""
        ### Input Data Format

        **Genotype File (CSV):**
        - First column: Sample IDs
        - Remaining columns: SNP marker genotypes coded as 0, 1, or 2
          - 0 = Homozygous for reference allele (AA)
          - 1 = Heterozygous (Aa)
          - 2 = Homozygous for alternate allele (aa)

        **Phenotype File (CSV):**
        - First column: Sample IDs (must match genotype file)
        - Remaining columns: Trait values (numeric)

        ### Understanding Results

        **Overall Score:** Combined metric considering performance, diversity, and inbreeding

        **Genetic Distance:** Measure of genetic dissimilarity (0 = identical, 1 = unrelated)

        **Expected Inbreeding:** Predicted inbreeding coefficient of offspring (lower is better)

        **Predicted Offspring Value:** Expected trait value of offspring (average of parents)

        ### Optimization Parameters

        - **Diversity Weight:** How much to prioritize genetic diversity vs performance
        - **Min Parent Distance:** Threshold to exclude crosses between related individuals
        - **Number of Crosses:** How many recommendations to generate
        """)

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Cross Design Optimizer v1.0 | Built with Streamlit"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
