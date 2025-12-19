# AI-Powered Cross Design Optimizer

A Streamlit application that helps plant breeders decide which parent plants to cross to produce the best offspring using genomic prediction and multi-objective optimization.

## Features

- **Genomic Prediction**: Uses Ridge Regression (rrBLUP approximation) to estimate breeding values from SNP marker data
- **Multi-Objective Optimization**: NSGA-II algorithm optimizes for:
  - Maximizing predicted offspring performance
  - Maximizing genetic diversity between parents
  - Minimizing expected inbreeding
- **Interactive Visualizations**: Plotly-based charts including Pareto fronts, relationship heatmaps, and breeding value distributions
- **Easy Export**: Download recommended crosses as CSV for further analysis

## Quick Start

### Installation

1. Clone or download this repository
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

### Using the App

1. Click **"Load Example Data"** to try the app with synthetic data, or upload your own data files
2. Select the traits you want to optimize
3. Adjust optimization parameters (diversity weight, minimum parent distance)
4. Click **"Run Optimization"**
5. View results and download recommendations

## Input Data Format

### Genotype File (CSV)

The genotype file should have samples in rows and SNP markers in columns:

| Sample_ID | SNP_0001 | SNP_0002 | SNP_0003 | ... |
|-----------|----------|----------|----------|-----|
| Sample_001| 0        | 1        | 2        | ... |
| Sample_002| 1        | 2        | 1        | ... |
| Sample_003| 0        | 0        | 1        | ... |

**Genotype coding:**
- `0` = Homozygous for reference allele (AA)
- `1` = Heterozygous (Aa)
- `2` = Homozygous for alternate allele (aa)

### Phenotype File (CSV)

The phenotype file should have samples in rows and traits in columns:

| Sample_ID | Yield_kg_ha | Plant_Height_cm | Days_to_Flower |
|-----------|-------------|-----------------|----------------|
| Sample_001| 5086.0      | 126.4           | 66             |
| Sample_002| 4806.0      | 93.0            | 77             |
| Sample_003| 4453.6      | 116.7           | 66             |

**Requirements:**
- First column must be sample IDs
- Sample IDs must match between genotype and phenotype files
- Trait values must be numeric

## Understanding the Results

### Cross Recommendations Table

| Column | Description |
|--------|-------------|
| Rank | Overall ranking (1 = best) |
| Parent 1 / Parent 2 | IDs of the two parents to cross |
| Overall Score | Combined optimization score (higher = better) |
| Genetic Distance | Genetic dissimilarity (0 = identical, 1 = unrelated) |
| Expected Inbreeding | Predicted inbreeding of offspring (lower = better) |
| Pred. [Trait] | Predicted offspring value for each trait |

### Visualizations

- **Pareto Front**: Shows trade-off between performance and diversity. Points in upper-right are best.
- **Top Crosses**: Bar chart comparing recommended crosses by score and diversity.
- **Relationship Matrix**: Heatmap showing genetic relationships. Blue = unrelated, red = related.
- **Inbreeding Distribution**: Histogram of expected offspring inbreeding coefficients.

## Optimization Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| Number of Crosses | 5-50 | How many crosses to recommend |
| Diversity Weight | 0-1 | Priority for genetic diversity vs performance |
| Min Parent Distance | 0.1-0.8 | Threshold to exclude related parents |

**Tips:**
- High diversity weight (>0.5): Prioritizes maintaining genetic diversity
- Low diversity weight (<0.3): Prioritizes immediate performance gains
- Higher min distance: More conservative, avoids related crosses
- Lower min distance: More crosses available, but risk of inbreeding

## Project Structure

```
cross_optimizer_mvp/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── modules/
│   ├── __init__.py
│   ├── data_loader.py         # Data loading and validation
│   ├── genomic_prediction.py  # ML models for breeding value prediction
│   ├── cross_optimizer.py     # Multi-objective optimization
│   ├── visualizations.py      # Plotting functions
│   └── utils.py               # Helper functions
├── example_data/
│   ├── genotypes_example.csv  # 50 samples, 100 SNPs
│   └── phenotypes_example.csv # 50 samples, 3 traits
└── tests/
    └── test_pipeline.py       # Integration tests
```

## Technical Details

### Genomic Prediction

The app uses Ridge Regression as an approximation to rrBLUP (Ridge Regression BLUP):

1. **Genomic Relationship Matrix (GRM)** is calculated using VanRaden (2008) method:
   ```
   G = (M * M') / (2 * Σp(1-p))
   ```
   where M is the centered genotype matrix and p is the allele frequency.

2. **Cross-Validation**: 5-fold CV is used to estimate prediction accuracy (Pearson correlation between predicted and observed values).

3. **Breeding Values**: Predicted as linear combinations of marker effects.

### Multi-Objective Optimization

NSGA-II algorithm parameters:
- Population size: 100
- Generations: 50
- Mutation rate: 0.2
- Crossover rate: 0.8

Objectives:
1. Maximize mean parent breeding value
2. Maximize genetic distance between parents
3. Minimize expected offspring inbreeding

## Running Tests

```bash
python -m pytest tests/ -v
```

Or run the test file directly:
```bash
python tests/test_pipeline.py
```

## Troubleshooting

### "No common samples found"
- Check that sample IDs match exactly between genotype and phenotype files
- Sample IDs are case-sensitive

### "Non-standard genotype values"
- Genotypes must be coded as 0, 1, or 2
- Check for missing values or other encodings

### "Only X valid crosses found"
- Try reducing the minimum parent distance threshold
- Your population may have many closely related individuals

### Slow optimization
- Reduce number of crosses to recommend
- Reduce number of generations in optimization (advanced)

### Low prediction accuracy
- Ensure you have enough samples (>30 recommended)
- Check for sufficient genetic variation in markers
- Verify trait measurements are accurate

## Dependencies

- Python 3.9+
- streamlit >= 1.28.0
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- plotly >= 5.17.0
- deap >= 1.4.0
- scipy >= 1.11.0

## License

MIT License

## Citation

If you use this tool in your research, please cite:

```
AI-Powered Cross Design Optimizer for Crop Breeding Programs
https://github.com/yourusername/cross_optimizer_mvp
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

This tool implements concepts from:
- VanRaden, P.M. (2008). Efficient methods to compute genomic predictions. Journal of Dairy Science.
- Deb, K. et al. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. IEEE Transactions on Evolutionary Computation.
