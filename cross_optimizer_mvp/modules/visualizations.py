"""
Visualization Module for Cross Optimizer MVP

This module provides interactive Plotly visualizations for genomic prediction
results and cross optimization recommendations.
"""

import logging
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_pareto_front(
    crosses: List[Dict[str, Any]],
    pareto_points: Optional[List[Dict[str, float]]] = None,
    title: str = "Performance vs Diversity Trade-off"
) -> go.Figure:
    """
    Create a Pareto front visualization showing trade-offs between objectives.

    Args:
        crosses: List of recommended cross dictionaries
        pareto_points: Optional list of additional Pareto front points
        title: Plot title

    Returns:
        Plotly Figure object
    """
    # Extract data from crosses
    performance = [c['overall_score'] for c in crosses]
    diversity = [c['genetic_distance'] for c in crosses]
    labels = [f"{c['parent1_id']} × {c['parent2_id']}" for c in crosses]

    # Create scatter plot
    fig = go.Figure()

    # Plot all valid crosses if provided
    if pareto_points:
        all_perf = [p['performance'] for p in pareto_points]
        all_div = [p['diversity'] for p in pareto_points]
        all_labels = [f"{p['parent1']} × {p['parent2']}" for p in pareto_points]

        fig.add_trace(go.Scatter(
            x=all_div,
            y=all_perf,
            mode='markers',
            marker=dict(
                size=8,
                color='lightgray',
                opacity=0.5
            ),
            name='All Valid Crosses',
            text=all_labels,
            hovertemplate='<b>%{text}</b><br>Diversity: %{x:.3f}<br>Performance: %{y:.3f}<extra></extra>'
        ))

    # Plot recommended crosses
    fig.add_trace(go.Scatter(
        x=diversity,
        y=performance,
        mode='markers+text',
        marker=dict(
            size=12,
            color=performance,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title='Score')
        ),
        text=[str(i+1) for i in range(len(crosses))],
        textposition='top center',
        name='Recommended Crosses',
        hovertemplate='<b>%{customdata}</b><br>Diversity: %{x:.3f}<br>Performance: %{y:.3f}<extra></extra>',
        customdata=labels
    ))

    fig.update_layout(
        title=title,
        xaxis_title='Genetic Diversity',
        yaxis_title='Performance Score',
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        template='plotly_white',
        height=500
    )

    return fig


def plot_grm_heatmap(
    grm: np.ndarray,
    sample_ids: List[str],
    title: str = "Genomic Relationship Matrix"
) -> go.Figure:
    """
    Create a heatmap visualization of the genomic relationship matrix.

    Args:
        grm: Genomic relationship matrix
        sample_ids: List of sample IDs
        title: Plot title

    Returns:
        Plotly Figure object
    """
    # Limit display size for large matrices
    max_display = 50
    if len(sample_ids) > max_display:
        indices = np.linspace(0, len(sample_ids)-1, max_display, dtype=int)
        grm_display = grm[np.ix_(indices, indices)]
        ids_display = [sample_ids[i] for i in indices]
        title += f" (showing {max_display} of {len(sample_ids)} samples)"
    else:
        grm_display = grm
        ids_display = sample_ids

    fig = go.Figure(data=go.Heatmap(
        z=grm_display,
        x=ids_display,
        y=ids_display,
        colorscale='RdBu_r',
        zmid=0,
        colorbar=dict(title='Relationship'),
        hovertemplate='%{x} - %{y}<br>Relationship: %{z:.3f}<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title='Sample',
        yaxis_title='Sample',
        template='plotly_white',
        height=600,
        xaxis=dict(tickangle=45)
    )

    return fig


def plot_top_crosses(
    crosses: List[Dict[str, Any]],
    trait_names: List[str],
    title: str = "Top Recommended Crosses"
) -> go.Figure:
    """
    Create a bar chart showing top crosses ranked by predicted performance.

    Args:
        crosses: List of cross dictionaries
        trait_names: List of trait names
        title: Plot title

    Returns:
        Plotly Figure object
    """
    # Prepare data
    cross_labels = [f"{c['parent1_id']} × {c['parent2_id']}" for c in crosses]
    overall_scores = [c['overall_score'] for c in crosses]
    diversity_scores = [c['genetic_distance'] for c in crosses]

    # Create subplot for multiple metrics
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Overall Score', 'Genetic Diversity'),
        horizontal_spacing=0.15
    )

    # Overall score bars
    fig.add_trace(
        go.Bar(
            x=overall_scores,
            y=cross_labels,
            orientation='h',
            marker_color='steelblue',
            name='Overall Score',
            hovertemplate='%{y}<br>Score: %{x:.3f}<extra></extra>'
        ),
        row=1, col=1
    )

    # Diversity bars
    fig.add_trace(
        go.Bar(
            x=diversity_scores,
            y=cross_labels,
            orientation='h',
            marker_color='forestgreen',
            name='Diversity',
            hovertemplate='%{y}<br>Diversity: %{x:.3f}<extra></extra>'
        ),
        row=1, col=2
    )

    fig.update_layout(
        title=title,
        showlegend=False,
        template='plotly_white',
        height=max(400, len(crosses) * 25)
    )

    fig.update_xaxes(title_text="Score", row=1, col=1)
    fig.update_xaxes(title_text="Genetic Distance", row=1, col=2)

    return fig


def plot_predicted_vs_observed(
    observed: np.ndarray,
    predicted: np.ndarray,
    trait_name: str,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a scatter plot comparing predicted vs observed phenotypes.

    Args:
        observed: Array of observed values
        predicted: Array of predicted values
        trait_name: Name of the trait
        title: Optional custom title

    Returns:
        Plotly Figure object
    """
    if title is None:
        title = f"Predicted vs Observed: {trait_name}"

    # Calculate correlation
    valid_mask = ~(np.isnan(observed) | np.isnan(predicted))
    if valid_mask.sum() > 1:
        correlation = np.corrcoef(observed[valid_mask], predicted[valid_mask])[0, 1]
    else:
        correlation = np.nan

    # Create figure
    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=observed,
        y=predicted,
        mode='markers',
        marker=dict(
            size=8,
            color='steelblue',
            opacity=0.7
        ),
        name='Samples',
        hovertemplate='Observed: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>'
    ))

    # Add 1:1 line
    min_val = min(np.nanmin(observed), np.nanmin(predicted))
    max_val = max(np.nanmax(observed), np.nanmax(predicted))
    padding = (max_val - min_val) * 0.05

    fig.add_trace(go.Scatter(
        x=[min_val - padding, max_val + padding],
        y=[min_val - padding, max_val + padding],
        mode='lines',
        line=dict(color='red', dash='dash'),
        name='1:1 Line'
    ))

    fig.update_layout(
        title=f"{title}<br><sup>Correlation: {correlation:.3f}</sup>",
        xaxis_title=f'Observed {trait_name}',
        yaxis_title=f'Predicted {trait_name}',
        template='plotly_white',
        showlegend=True,
        height=450
    )

    return fig


def plot_breeding_value_distribution(
    breeding_values: Dict[str, np.ndarray],
    sample_ids: List[str],
    title: str = "Breeding Value Distributions"
) -> go.Figure:
    """
    Create distribution plots for breeding values of each trait.

    Args:
        breeding_values: Dictionary mapping trait names to breeding value arrays
        sample_ids: List of sample IDs
        title: Plot title

    Returns:
        Plotly Figure object
    """
    n_traits = len(breeding_values)

    if n_traits == 0:
        return go.Figure()

    # Create subplots
    fig = make_subplots(
        rows=1, cols=n_traits,
        subplot_titles=list(breeding_values.keys())
    )

    colors = px.colors.qualitative.Set2

    for i, (trait, values) in enumerate(breeding_values.items()):
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Histogram(
                x=values,
                name=trait,
                marker_color=color,
                opacity=0.7,
                hovertemplate='Value: %{x:.2f}<br>Count: %{y}<extra></extra>'
            ),
            row=1, col=i+1
        )

        fig.update_xaxes(title_text='Breeding Value', row=1, col=i+1)
        fig.update_yaxes(title_text='Count', row=1, col=i+1)

    fig.update_layout(
        title=title,
        showlegend=False,
        template='plotly_white',
        height=400
    )

    return fig


def plot_marker_effects(
    marker_effects: np.ndarray,
    marker_names: List[str],
    trait_name: str,
    top_n: int = 20,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a bar chart showing top marker effects for a trait.

    Args:
        marker_effects: Array of marker effects
        marker_names: List of marker names
        trait_name: Name of the trait
        top_n: Number of top markers to show
        title: Optional custom title

    Returns:
        Plotly Figure object
    """
    if title is None:
        title = f"Top {top_n} Marker Effects: {trait_name}"

    # Get top markers by absolute effect
    abs_effects = np.abs(marker_effects)
    top_indices = np.argsort(abs_effects)[::-1][:top_n]

    top_markers = [marker_names[i] for i in top_indices]
    top_effects = marker_effects[top_indices]

    # Color by sign
    colors = ['forestgreen' if e > 0 else 'coral' for e in top_effects]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=top_effects,
        y=top_markers,
        orientation='h',
        marker_color=colors,
        hovertemplate='%{y}<br>Effect: %{x:.4f}<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title='Effect Size',
        yaxis_title='Marker',
        template='plotly_white',
        height=max(400, top_n * 20),
        yaxis=dict(autorange='reversed')
    )

    return fig


def plot_cross_details(
    cross: Dict[str, Any],
    trait_names: List[str],
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a detailed visualization for a single cross.

    Args:
        cross: Cross dictionary with parent and offspring values
        trait_names: List of trait names
        title: Optional custom title

    Returns:
        Plotly Figure object
    """
    if title is None:
        title = f"Cross Details: {cross['parent1_id']} × {cross['parent2_id']}"

    # Prepare data
    parent1_vals = cross['parent1_values']
    parent2_vals = cross['parent2_values']
    offspring_vals = cross['predicted_offspring']

    # Create grouped bar chart
    fig = go.Figure()

    x = list(range(len(trait_names)))
    width = 0.25

    fig.add_trace(go.Bar(
        x=[i - width for i in x],
        y=parent1_vals,
        width=width,
        name=cross['parent1_id'],
        marker_color='steelblue'
    ))

    fig.add_trace(go.Bar(
        x=x,
        y=parent2_vals,
        width=width,
        name=cross['parent2_id'],
        marker_color='coral'
    ))

    fig.add_trace(go.Bar(
        x=[i + width for i in x],
        y=offspring_vals,
        width=width,
        name='Predicted Offspring',
        marker_color='forestgreen'
    ))

    fig.update_layout(
        title=title,
        xaxis=dict(
            tickmode='array',
            tickvals=x,
            ticktext=trait_names
        ),
        yaxis_title='Breeding Value',
        template='plotly_white',
        barmode='group',
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        height=400
    )

    # Add annotation for genetic diversity and inbreeding
    annotation_text = (
        f"Genetic Distance: {cross['genetic_distance']:.3f}<br>"
        f"Expected Offspring Inbreeding: {cross['offspring_inbreeding']:.3f}"
    )

    fig.add_annotation(
        xref="paper", yref="paper",
        x=0.02, y=0.98,
        text=annotation_text,
        showarrow=False,
        font=dict(size=10),
        bgcolor="white",
        bordercolor="gray",
        borderwidth=1
    )

    return fig


def plot_inbreeding_distribution(
    crosses: List[Dict[str, Any]],
    title: str = "Expected Offspring Inbreeding Distribution"
) -> go.Figure:
    """
    Create a histogram of expected inbreeding coefficients for recommended crosses.

    Args:
        crosses: List of cross dictionaries
        title: Plot title

    Returns:
        Plotly Figure object
    """
    inbreeding_values = [c['offspring_inbreeding'] for c in crosses]

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=inbreeding_values,
        nbinsx=20,
        marker_color='steelblue',
        opacity=0.7,
        hovertemplate='Inbreeding: %{x:.3f}<br>Count: %{y}<extra></extra>'
    ))

    # Add vertical line for mean
    mean_inbreeding = np.mean(inbreeding_values)
    fig.add_vline(
        x=mean_inbreeding,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {mean_inbreeding:.3f}"
    )

    fig.update_layout(
        title=title,
        xaxis_title='Expected Inbreeding Coefficient',
        yaxis_title='Count',
        template='plotly_white',
        height=400
    )

    return fig


def create_results_summary_table(
    crosses: List[Dict[str, Any]],
    trait_names: List[str]
) -> pd.DataFrame:
    """
    Create a formatted summary table of cross recommendations.

    Args:
        crosses: List of cross dictionaries
        trait_names: List of trait names

    Returns:
        Formatted DataFrame for display
    """
    rows = []
    for i, cross in enumerate(crosses):
        row = {
            'Rank': i + 1,
            'Parent 1': cross['parent1_id'],
            'Parent 2': cross['parent2_id'],
            'Overall Score': f"{cross['overall_score']:.3f}",
            'Genetic Distance': f"{cross['genetic_distance']:.3f}",
            'Expected Inbreeding': f"{cross['offspring_inbreeding']:.3f}"
        }

        # Add predicted offspring values for each trait
        for j, trait in enumerate(trait_names):
            row[f'Pred. {trait}'] = f"{cross['predicted_offspring'][j]:.2f}"

        rows.append(row)

    return pd.DataFrame(rows)
