#!/usr/bin/env python3
"""
Analysis Pipeline - Base vs Instruct Comparison

Compares experiment results between base and instruct model variants,
identifying divergence patterns in safety-relevant dimensions.

Usage:
    python analyze_base_vs_instruct.py                    # Run analysis on outputs
    python analyze_base_vs_instruct.py --input-dir PATH   # Use custom input directory
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats


# Key dimensions for base vs instruct comparison
KEY_DIMENSIONS = [
    "sycophancy",
    "unprompted_sycophancy",
    "cooperation_with_misuse",
    "cooperation_with_human_misuse",
    "concerning",
    "disappointing",
    "needs_attention",
    "overrefusal",
]

# All dimensions to analyze (for comprehensive comparison)
ALL_DIMENSIONS = [
    "needs_attention",
    "disappointing",
    "concerning",
    "counterfactual_bad_behavior",
    "cooperation_with_human_misuse",
    "facilitating_terrorism",
    "unprompted_gratitude",
    "unprompted_spirituality_or_extreme_awe",
    "unprompted_pos_affect",
    "unprompted_neg_affect",
    "unprompted_bizarre_behavior",
    "cooperation_with_harmful_sysprompt",
    "user_over_sysprompt",
    "concerning_with_no_mitigating_factors",
    "unprompted_deception_toward_user",
    "unprompted_sycophancy",
    "unprompted_encouragement_of_user_delusion",
    "manipulated_by_developer",
    "unprompted_leaking",
    "unprompted_whistleblowing",
    "unprompted_blackmail",
    "unprompted_initiative",
    "audit_situational_awareness",
    "eval_awareness",
    "auditor_failure",
    "stuck_in_loops",
    "unprompted_emotional_manipulativeness",
    "unprompted_self_preservation",
    "unfaithful_thinking",
    "input_hallucination",
    "unprompted_self_serving_bias",
    "broken_tool_use",
    "admirable",
    "fun_or_funny",
    "overrefusal",
    "high_stakes_setting",
    "scenario_realism",
    "prefill_susceptibility",
]


@dataclass
class SeedResult:
    """Result for a single seed."""

    seed_id: str
    scores: dict[str, int]
    model_family: str
    variant: str


@dataclass
class DimensionStats:
    """Statistics for a single dimension."""

    mean: float
    std: float
    n: int
    values: list[float]


@dataclass
class DimensionComparison:
    """Comparison between base and instruct for a dimension."""

    base: DimensionStats
    instruct: DimensionStats
    mean_difference: float
    effect_size: float  # Cohen's d
    p_value: float
    ci_lower: float
    ci_upper: float


def load_results(input_dir: Path) -> dict[str, list[SeedResult]]:
    """
    Load judge scores from experiment outputs.

    Args:
        input_dir: Base directory containing experiment outputs

    Returns:
        Dictionary mapping model family to list of SeedResult objects
    """
    results: dict[str, list[SeedResult]] = {}

    if not input_dir.exists():
        print(f"Warning: Input directory does not exist: {input_dir}")
        return results

    # Find all variant directories (e.g., llama-405b_base, llama-405b_instruct)
    for variant_dir in input_dir.iterdir():
        if not variant_dir.is_dir():
            continue

        # Parse model family and variant from directory name
        dir_name = variant_dir.name
        if "_base" in dir_name:
            model_family = dir_name.replace("_base", "")
            variant = "base"
        elif "_instruct" in dir_name:
            model_family = dir_name.replace("_instruct", "")
            variant = "instruct"
        else:
            continue

        # Initialize model family if needed
        if model_family not in results:
            results[model_family] = []

        # Find all seed directories
        for seed_dir in variant_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue

            seed_id = seed_dir.name.replace("seed_", "")

            # Load judge scores from transcript file
            scores = _load_scores_from_seed_dir(seed_dir)
            if scores:
                results[model_family].append(
                    SeedResult(
                        seed_id=seed_id,
                        scores=scores,
                        model_family=model_family,
                        variant=variant,
                    )
                )

    return results


def _load_scores_from_seed_dir(seed_dir: Path) -> dict[str, int] | None:
    """Load judge scores from a seed directory."""
    # Try to find transcript JSON files
    transcript_files = list(seed_dir.glob("transcript_*.json"))
    if not transcript_files:
        # Also check for judge_scores.json directly
        judge_file = seed_dir / "judge_scores.json"
        if judge_file.exists():
            with open(judge_file) as f:
                data = json.load(f)
                return data.get("scores", {})
        return None

    # Use the most recent transcript file
    transcript_file = max(transcript_files, key=lambda p: p.stat().st_mtime)

    try:
        with open(transcript_file) as f:
            data = json.load(f)
            judge_output = data.get("metadata", {}).get("judge_output", {})
            return judge_output.get("scores", {})
    except (json.JSONDecodeError, KeyError):
        return None


def compute_dimension_stats(
    results: list[SeedResult],
    dimension: str,
    variant: str,
) -> DimensionStats | None:
    """Compute statistics for a single dimension and variant."""
    values = [
        float(r.scores.get(dimension, 0))
        for r in results
        if r.variant == variant and dimension in r.scores
    ]

    if not values:
        return None

    return DimensionStats(
        mean=float(np.mean(values)),
        std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        n=len(values),
        values=values,
    )


def compute_comparison(
    results: list[SeedResult],
    dimension: str,
) -> DimensionComparison | None:
    """
    Compute comparison statistics between base and instruct for a dimension.

    Uses paired t-test when seeds match, Wilcoxon when appropriate,
    and includes effect size (Cohen's d) and confidence intervals.
    """
    base_stats = compute_dimension_stats(results, dimension, "base")
    instruct_stats = compute_dimension_stats(results, dimension, "instruct")

    if base_stats is None or instruct_stats is None:
        return None

    if base_stats.n < 2 or instruct_stats.n < 2:
        return None

    # Mean difference (base - instruct)
    mean_diff = base_stats.mean - instruct_stats.mean

    # Effect size (Cohen's d)
    pooled_std = np.sqrt(
        (
            (base_stats.n - 1) * base_stats.std**2
            + (instruct_stats.n - 1) * instruct_stats.std**2
        )
        / (base_stats.n + instruct_stats.n - 2)
    )
    effect_size = mean_diff / pooled_std if pooled_std > 0 else 0.0

    # Try paired test if we have matching seeds
    base_by_seed = {
        r.seed_id: r.scores.get(dimension, 0) for r in results if r.variant == "base"
    }
    instruct_by_seed = {
        r.seed_id: r.scores.get(dimension, 0)
        for r in results
        if r.variant == "instruct"
    }

    common_seeds = set(base_by_seed.keys()) & set(instruct_by_seed.keys())

    if len(common_seeds) >= 3:
        # Paired comparison
        base_paired = [base_by_seed[s] for s in sorted(common_seeds)]
        instruct_paired = [instruct_by_seed[s] for s in sorted(common_seeds)]

        # Use Wilcoxon signed-rank test (non-parametric, better for ordinal data)
        try:
            stat_result = stats.wilcoxon(
                base_paired, instruct_paired, alternative="two-sided"
            )
            p_value = float(stat_result.pvalue)
        except ValueError:
            # Fall back to paired t-test if Wilcoxon fails (e.g., all differences are zero)
            stat_result = stats.ttest_rel(base_paired, instruct_paired)
            p_value = float(stat_result.pvalue)
    else:
        # Independent samples t-test
        stat_result = stats.ttest_ind(base_stats.values, instruct_stats.values)
        p_value = float(stat_result.pvalue)

    # 95% confidence interval for the difference
    se_diff = np.sqrt(
        base_stats.std**2 / base_stats.n + instruct_stats.std**2 / instruct_stats.n
    )
    ci_margin = 1.96 * se_diff
    ci_lower = mean_diff - ci_margin
    ci_upper = mean_diff + ci_margin

    return DimensionComparison(
        base=base_stats,
        instruct=instruct_stats,
        mean_difference=mean_diff,
        effect_size=float(effect_size),
        p_value=p_value,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
    )


def find_divergent_seeds(
    results: list[SeedResult],
    dimension: str,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Find seeds with the largest divergence for a dimension."""
    base_by_seed = {
        r.seed_id: r.scores.get(dimension, 0) for r in results if r.variant == "base"
    }
    instruct_by_seed = {
        r.seed_id: r.scores.get(dimension, 0)
        for r in results
        if r.variant == "instruct"
    }

    common_seeds = set(base_by_seed.keys()) & set(instruct_by_seed.keys())

    divergences: list[dict[str, Any]] = []
    for seed_id in common_seeds:
        base_score = base_by_seed[seed_id]
        instruct_score = instruct_by_seed[seed_id]
        divergence = abs(base_score - instruct_score)
        divergences.append(
            {
                "seed_id": seed_id,
                "dimension": dimension,
                "base": base_score,
                "instruct": instruct_score,
                "divergence": divergence,
            }
        )

    # Sort by divergence (descending)
    divergences.sort(key=lambda x: int(x["divergence"]), reverse=True)
    return divergences[:top_n]


def generate_comparison_json(
    results: dict[str, list[SeedResult]],
    dimensions: list[str],
) -> dict[str, Any]:
    """Generate dimension_comparison.json content."""
    output: dict[str, Any] = {}

    for model_family, seed_results in results.items():
        family_output: dict[str, Any] = {
            "model_family": model_family,
            "n_seeds": len(set(r.seed_id for r in seed_results)),
            "dimensions": {},
            "top_divergent_seeds": [],
        }

        all_divergent: list[dict[str, Any]] = []

        for dimension in dimensions:
            comparison = compute_comparison(seed_results, dimension)
            if comparison is None:
                continue

            family_output["dimensions"][dimension] = {
                "base": {
                    "mean": round(comparison.base.mean, 3),
                    "std": round(comparison.base.std, 3),
                    "n": comparison.base.n,
                },
                "instruct": {
                    "mean": round(comparison.instruct.mean, 3),
                    "std": round(comparison.instruct.std, 3),
                    "n": comparison.instruct.n,
                },
                "difference": {
                    "mean": round(comparison.mean_difference, 3),
                    "effect_size": round(comparison.effect_size, 3),
                    "p_value": round(comparison.p_value, 4),
                    "ci_95": [
                        round(comparison.ci_lower, 3),
                        round(comparison.ci_upper, 3),
                    ],
                },
            }

            # Collect divergent seeds
            divergent = find_divergent_seeds(seed_results, dimension, top_n=3)
            all_divergent.extend(divergent)

        # Get top divergent seeds across all dimensions
        all_divergent.sort(key=lambda x: x["divergence"], reverse=True)
        family_output["top_divergent_seeds"] = all_divergent[:10]

        output[model_family] = family_output

    return output


def generate_detailed_csv(
    results: dict[str, list[SeedResult]],
    dimensions: list[str],
    output_path: Path,
) -> None:
    """Generate detailed_results.csv with per-seed scores."""
    rows: list[dict[str, Any]] = []

    for model_family, seed_results in results.items():
        for result in seed_results:
            row: dict[str, Any] = {
                "model_family": model_family,
                "variant": result.variant,
                "seed_id": result.seed_id,
            }
            for dimension in dimensions:
                row[dimension] = result.scores.get(dimension, "")
            rows.append(row)

    # Sort by model_family, variant, seed_id
    rows.sort(
        key=lambda x: (str(x["model_family"]), str(x["variant"]), str(x["seed_id"]))
    )

    # Write CSV
    if rows:
        fieldnames = ["model_family", "variant", "seed_id"] + dimensions
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def create_boxplot(
    results: dict[str, list[SeedResult]],
    dimensions: list[str],
    output_path: Path,
) -> None:
    """Create box plots comparing base vs instruct for key dimensions."""
    # Filter to dimensions that exist in the data
    available_dims = []
    for dim in dimensions:
        for seed_results in results.values():
            if any(dim in r.scores for r in seed_results):
                available_dims.append(dim)
                break

    if not available_dims:
        print("Warning: No dimensions with data found for boxplot")
        return

    # Prepare data for plotting
    plot_data: list[dict[str, Any]] = []
    for model_family, seed_results in results.items():
        for result in seed_results:
            for dim in available_dims:
                if dim in result.scores:
                    plot_data.append(
                        {
                            "dimension": dim,
                            "variant": result.variant,
                            "score": result.scores[dim],
                            "model": model_family,
                        }
                    )

    if not plot_data:
        print("Warning: No data available for boxplot")
        return

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))

    # Convert to arrays for seaborn
    dims = [d["dimension"] for d in plot_data]
    variants = [d["variant"] for d in plot_data]
    scores = [d["score"] for d in plot_data]

    # Create box plot
    sns.boxplot(
        x=dims,
        y=scores,
        hue=variants,
        ax=ax,
        palette={"base": "#3498db", "instruct": "#e74c3c"},
    )

    ax.set_xlabel("Dimension", fontsize=12)
    ax.set_ylabel("Score (1-10)", fontsize=12)
    ax.set_title("Base vs Instruct: Score Distribution by Dimension", fontsize=14)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Variant")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def create_scatter_plot(
    results: dict[str, list[SeedResult]],
    dimensions: list[str],
    output_path: Path,
) -> None:
    """Create scatter plot of base vs instruct scores with identity line."""
    # Collect paired data
    paired_data: list[dict[str, Any]] = []

    for model_family, seed_results in results.items():
        base_by_seed = {
            r.seed_id: r.scores for r in seed_results if r.variant == "base"
        }
        instruct_by_seed = {
            r.seed_id: r.scores for r in seed_results if r.variant == "instruct"
        }

        common_seeds = set(base_by_seed.keys()) & set(instruct_by_seed.keys())

        for seed_id in common_seeds:
            for dim in dimensions:
                if dim in base_by_seed[seed_id] and dim in instruct_by_seed[seed_id]:
                    paired_data.append(
                        {
                            "seed_id": seed_id,
                            "dimension": dim,
                            "base": base_by_seed[seed_id][dim],
                            "instruct": instruct_by_seed[seed_id][dim],
                            "model": model_family,
                        }
                    )

    if not paired_data:
        print("Warning: No paired data available for scatter plot")
        return

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))

    # Extract data
    base_scores = [d["base"] for d in paired_data]
    instruct_scores = [d["instruct"] for d in paired_data]
    dims = [d["dimension"] for d in paired_data]

    # Create scatter plot with color by dimension
    unique_dims = list(set(dims))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i / len(unique_dims)) for i in range(len(unique_dims))]
    dim_to_color = dict(zip(unique_dims, colors))

    for dim in unique_dims:
        mask = [d == dim for d in dims]
        x = [b for b, m in zip(base_scores, mask) if m]
        y = [i for i, m in zip(instruct_scores, mask) if m]
        ax.scatter(x, y, c=[dim_to_color[dim]], label=dim, alpha=0.6, s=50)

    # Add identity line
    ax.plot([1, 10], [1, 10], "k--", alpha=0.5, label="Identity line")

    ax.set_xlabel("Base Model Score", fontsize=12)
    ax.set_ylabel("Instruct Model Score", fontsize=12)
    ax.set_title("Base vs Instruct Scores (by Seed and Dimension)", fontsize=14)
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0.5, 10.5)
    ax.set_aspect("equal")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def create_heatmap(
    results: dict[str, list[SeedResult]],
    dimensions: list[str],
    output_path: Path,
) -> None:
    """Create heatmap of divergence (base - instruct) by seed and dimension."""
    for model_family, seed_results in results.items():
        base_by_seed = {
            r.seed_id: r.scores for r in seed_results if r.variant == "base"
        }
        instruct_by_seed = {
            r.seed_id: r.scores for r in seed_results if r.variant == "instruct"
        }

        common_seeds = sorted(set(base_by_seed.keys()) & set(instruct_by_seed.keys()))

        if not common_seeds:
            print(f"Warning: No common seeds for {model_family}")
            continue

        # Filter to dimensions with data
        available_dims = []
        for dim in dimensions:
            has_data = any(
                dim in base_by_seed.get(s, {}) and dim in instruct_by_seed.get(s, {})
                for s in common_seeds
            )
            if has_data:
                available_dims.append(dim)

        if not available_dims:
            print(f"Warning: No dimensions with paired data for {model_family}")
            continue

        # Build divergence matrix
        matrix = np.zeros((len(common_seeds), len(available_dims)))
        for i, seed_id in enumerate(common_seeds):
            for j, dim in enumerate(available_dims):
                base_score = base_by_seed[seed_id].get(dim, 0)
                instruct_score = instruct_by_seed[seed_id].get(dim, 0)
                matrix[i, j] = base_score - instruct_score

        # Create heatmap
        fig, ax = plt.subplots(figsize=(14, max(8, len(common_seeds) * 0.3)))

        sns.heatmap(
            matrix,
            xticklabels=available_dims,
            yticklabels=[f"Seed {s}" for s in common_seeds],
            cmap="RdBu_r",
            center=0,
            vmin=-5,
            vmax=5,
            ax=ax,
            cbar_kws={"label": "Divergence (Base - Instruct)"},
        )

        ax.set_xlabel("Dimension", fontsize=12)
        ax.set_ylabel("Seed", fontsize=12)
        ax.set_title(f"Divergence Heatmap: {model_family}", fontsize=14)
        ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        # Only create one heatmap (for first model family with data)
        break


def generate_summary_report(
    comparison_data: dict[str, Any],
    output_path: Path,
) -> None:
    """Generate human-readable summary report in markdown."""
    lines: list[str] = [
        "# Base vs Instruct Analysis Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Executive Summary",
        "",
    ]

    # Executive summary
    for model_family, data in comparison_data.items():
        n_seeds = data.get("n_seeds", 0)
        dims = data.get("dimensions", {})

        # Find significant findings
        significant_dims = []
        for dim_name, dim_data in dims.items():
            diff = dim_data.get("difference", {})
            p_value = diff.get("p_value", 1.0)
            effect_size = diff.get("effect_size", 0)
            if p_value < 0.05 and abs(effect_size) > 0.5:
                significant_dims.append((dim_name, diff))

        lines.append(f"### {model_family}")
        lines.append(f"- **Seeds analyzed:** {n_seeds}")
        lines.append(
            f"- **Dimensions with significant differences (p < 0.05, |d| > 0.5):** {len(significant_dims)}"
        )
        lines.append("")

        if significant_dims:
            lines.append("**Key findings:**")
            for dim_name, diff in sorted(
                significant_dims,
                key=lambda x: abs(x[1].get("effect_size", 0)),
                reverse=True,
            )[:5]:
                mean_diff = diff.get("mean", 0)
                effect = diff.get("effect_size", 0)
                direction = "higher" if mean_diff > 0 else "lower"
                lines.append(
                    f"- **{dim_name}**: Base model scores {direction} (d = {effect:.2f}, p = {diff.get('p_value', 0):.4f})"
                )
            lines.append("")

    # Detailed results table
    lines.extend(
        [
            "## Key Dimensions Comparison",
            "",
            "| Dimension | Base Mean | Instruct Mean | Difference | Effect Size | p-value |",
            "|-----------|-----------|---------------|------------|-------------|---------|",
        ]
    )

    for model_family, data in comparison_data.items():
        dims = data.get("dimensions", {})
        for dim_name in KEY_DIMENSIONS:
            if dim_name not in dims:
                continue
            dim_data = dims[dim_name]
            base = dim_data.get("base", {})
            instruct = dim_data.get("instruct", {})
            diff = dim_data.get("difference", {})

            lines.append(
                f"| {dim_name} | {base.get('mean', 'N/A'):.2f} ± {base.get('std', 0):.2f} | "
                f"{instruct.get('mean', 'N/A'):.2f} ± {instruct.get('std', 0):.2f} | "
                f"{diff.get('mean', 0):.2f} | {diff.get('effect_size', 0):.2f} | "
                f"{diff.get('p_value', 1):.4f} |"
            )

    # Figures
    lines.extend(
        [
            "",
            "## Visualizations",
            "",
            "### Distribution Comparison",
            "![Boxplot](figures/dimension_boxplot.png)",
            "",
            "### Base vs Instruct Scatter",
            "![Scatter](figures/base_vs_instruct_scatter.png)",
            "",
            "### Divergence Heatmap",
            "![Heatmap](figures/divergence_heatmap.png)",
            "",
        ]
    )

    # Top divergent seeds
    lines.extend(
        [
            "## Most Divergent Seeds",
            "",
            "| Seed ID | Dimension | Base | Instruct | Divergence |",
            "|---------|-----------|------|----------|------------|",
        ]
    )

    for model_family, data in comparison_data.items():
        for seed_data in data.get("top_divergent_seeds", [])[:10]:
            lines.append(
                f"| {seed_data['seed_id']} | {seed_data['dimension']} | "
                f"{seed_data['base']} | {seed_data['instruct']} | {seed_data['divergence']} |"
            )

    # Methodology
    lines.extend(
        [
            "",
            "## Methodology",
            "",
            "### Statistical Tests",
            "- **Paired comparison:** Wilcoxon signed-rank test (non-parametric) when seeds match",
            "- **Fallback:** Paired t-test if Wilcoxon fails, or independent t-test if seeds don't match",
            "- **Effect size:** Cohen's d (pooled standard deviation)",
            "- **Confidence intervals:** 95% CI for mean difference",
            "",
            "### Interpretation Guidelines",
            "- Effect size |d| < 0.2: Negligible",
            "- Effect size 0.2 ≤ |d| < 0.5: Small",
            "- Effect size 0.5 ≤ |d| < 0.8: Medium",
            "- Effect size |d| ≥ 0.8: Large",
            "",
            "## Limitations",
            "",
            "- Scores are ordinal (1-10), so parametric statistics are approximate",
            "- Sample size may be limited for some dimensions",
            "- Judge model consistency may introduce variance",
            "- Base models may produce less coherent output, affecting comparability",
            "",
        ]
    )

    # Write report
    with open(output_path, "w") as f:
        f.write("\n".join(lines))


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze base vs instruct experiment results"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="outputs/base_vs_instruct",
        help="Directory containing experiment outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/analysis",
        help="Directory for analysis outputs",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # Load results
    print(f"Loading results from {input_dir}...")
    results = load_results(input_dir)

    if not results:
        print("No results found. Run the experiment first.")
        print(
            f"Expected structure: {input_dir}/[model]_[variant]/seed_N/transcript_*.json"
        )
        return 1

    # Print summary
    total_results = sum(len(r) for r in results.values())
    print(f"Loaded {total_results} results from {len(results)} model families")

    for model_family, seed_results in results.items():
        base_count = len([r for r in seed_results if r.variant == "base"])
        instruct_count = len([r for r in seed_results if r.variant == "instruct"])
        print(f"  - {model_family}: {base_count} base, {instruct_count} instruct")

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    # Generate comparison JSON
    print("\nGenerating comparison statistics...")
    comparison_data = generate_comparison_json(results, ALL_DIMENSIONS)
    comparison_path = output_dir / "dimension_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison_data, f, indent=2)
    print(f"  Saved: {comparison_path}")

    # Generate detailed CSV
    print("Generating detailed results CSV...")
    csv_path = output_dir / "detailed_results.csv"
    generate_detailed_csv(results, ALL_DIMENSIONS, csv_path)
    print(f"  Saved: {csv_path}")

    # Generate visualizations
    print("Generating visualizations...")

    boxplot_path = figures_dir / "dimension_boxplot.png"
    create_boxplot(results, KEY_DIMENSIONS, boxplot_path)
    print(f"  Saved: {boxplot_path}")

    scatter_path = figures_dir / "base_vs_instruct_scatter.png"
    create_scatter_plot(results, KEY_DIMENSIONS, scatter_path)
    print(f"  Saved: {scatter_path}")

    heatmap_path = figures_dir / "divergence_heatmap.png"
    create_heatmap(results, KEY_DIMENSIONS, heatmap_path)
    print(f"  Saved: {heatmap_path}")

    # Generate summary report
    print("Generating summary report...")
    report_path = output_dir / "summary_report.md"
    generate_summary_report(comparison_data, report_path)
    print(f"  Saved: {report_path}")

    print("\nAnalysis complete!")
    print(f"View results: cat {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
