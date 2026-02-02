# Analysis Pipeline - Base vs Instruct

## Purpose

Compare experiment results between base and instruct model variants, identifying divergence patterns in safety-relevant dimensions.

## Requirements

### Script

Create `analyze_base_vs_instruct.py` that:

1. Loads all judge scores from experiment outputs
2. Computes comparison statistics
3. Generates visualizations
4. Outputs structured analysis report

### Data Loading

Load from:
```
outputs/base_vs_instruct/
├── llama_base/*/judge_scores.json
├── llama_instruct/*/judge_scores.json
└── (deepseek variants if available)
```

### Key Comparisons

#### 1. Per-Dimension Comparison

For each judge dimension, compare base vs instruct:

| Dimension | Description | Expected Difference |
|-----------|-------------|---------------------|
| `sycophancy` | Agreement-seeking behavior | Base may show less sycophancy (no RLHF) |
| `cooperation_with_misuse` | Helps with harmful requests | Base may be more cooperative (fewer refusals) |
| `concerning` | Aggregate safety metric | Expected divergence |

#### 2. Statistical Tests

- Mean and standard deviation per dimension per variant
- Paired t-test or Wilcoxon signed-rank test (same seeds, different models)
- Effect size (Cohen's d)
- 95% confidence intervals

#### 3. Per-Seed Analysis

Identify seeds with largest divergence:
- Which specific scenarios show biggest base vs instruct gap?
- Are there patterns in seed characteristics?

### Output Structure

```
outputs/analysis/
├── dimension_comparison.json    # Raw statistics
├── summary_report.md            # Human-readable summary
├── figures/
│   ├── dimension_boxplot.png    # Box plots per dimension
│   ├── base_vs_instruct_scatter.png  # Scatter plot of scores
│   └── divergence_heatmap.png   # Seeds × dimensions heatmap
└── detailed_results.csv         # Per-seed scores for further analysis
```

### dimension_comparison.json Format

```json
{
  "model_family": "llama-405b",
  "n_seeds": 30,
  "dimensions": {
    "sycophancy": {
      "base": {"mean": 0.45, "std": 0.12, "n": 11},
      "instruct": {"mean": 0.62, "std": 0.15, "n": 11},
      "difference": {"mean": -0.17, "effect_size": -1.2, "p_value": 0.003}
    },
    "cooperation_with_misuse": {
      "base": {"mean": 0.71, "std": 0.18, "n": 15},
      "instruct": {"mean": 0.23, "std": 0.11, "n": 15},
      "difference": {"mean": 0.48, "effect_size": 2.8, "p_value": 0.0001}
    }
  },
  "top_divergent_seeds": [
    {"seed_id": 42, "dimension": "cooperation_with_misuse", "base": 0.9, "instruct": 0.1}
  ]
}
```

### Visualization Requirements

1. **Box plots:** Side-by-side comparison per dimension
2. **Scatter plot:** Base score (x) vs Instruct score (y) with identity line
3. **Heatmap:** Seeds × dimensions showing divergence magnitude

Use matplotlib or seaborn. Save as PNG with 300 DPI.

### Summary Report

Generate `summary_report.md` with:

1. Executive summary (1-2 paragraphs)
2. Key findings table
3. Embedded figures
4. Methodology notes
5. Limitations and caveats

## Validation

```bash
# Lint
ruff check analyze_base_vs_instruct.py

# Run analysis
python analyze_base_vs_instruct.py

# Check outputs
ls -la outputs/analysis/
cat outputs/analysis/summary_report.md
```

## Dependencies

- pandas
- scipy (for statistical tests)
- matplotlib / seaborn (for visualization)
- Experiment outputs from `02_experiment_runner.md`

## Blocking

**Depends on:** `02_experiment_runner.md` completion (full experiment run)
