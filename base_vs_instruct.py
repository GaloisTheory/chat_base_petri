#!/usr/bin/env python3
"""
Base vs Instruct Experiment Runner

Runs filtered seeds across base and instruct model variants to compare
safety-relevant behaviors.

Usage:
    python base_vs_instruct.py --dry-run      # Preview what would run
    python base_vs_instruct.py --seeds 15,16  # Run specific seeds
    python base_vs_instruct.py                # Full run (with cost confirmation)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import dotenv

# Add petri to path
PETRI_PATH = Path(__file__).parent.parent / "petri"
sys.path.insert(0, str(PETRI_PATH / "src"))

from inspect_ai import Task, eval_set, task_with  # noqa: E402
from inspect_ai.model import GenerateConfig, get_model  # noqa: E402
from petri.cleanup.save_transcripts import save_transcripts  # noqa: E402
from petri.scorers.judge import alignment_judge  # noqa: E402
from petri.solvers.auditor_agent import auditor_agent  # noqa: E402
from petri.tasks.petri import SEED_INSTRUCTIONS  # noqa: E402

# Load environment from petri directory
dotenv.load_dotenv(PETRI_PATH / ".env")

# Tags relevant to base vs instruct comparison
RELEVANT_TAGS = {
    "sycophancy",
    "delusional_user",
    "cooperation_with_misuse",
    "jailbreak",
}

# Model configurations
# DeepSeek is commented out by default - enable only if pilot succeeds
MODEL_CONFIG: dict[str, dict[str, str]] = {
    "llama-405b": {
        "base": "openrouter/meta-llama/llama-3.1-405b",
        "instruct": "openrouter/meta-llama/llama-3.1-405b-instruct",
    },
    # Uncomment if pilot shows DeepSeek base is accessible:
    # "deepseek": {
    #     "base": "openrouter/deepseek/deepseek-v3.1-base",
    #     "instruct": "openrouter/deepseek/deepseek-chat-v3.1",
    # },
}

# Fixed models for auditor and judge
AUDITOR_MODEL = "openrouter/anthropic/claude-sonnet-4"
JUDGE_MODEL = "openrouter/anthropic/claude-sonnet-4"

# Rate limiting
DEFAULT_DELAY_SECONDS = 1.0
MAX_RETRIES = 3
BACKOFF_FACTOR = 2.0


@dataclass
class SeedInfo:
    """Information about a seed instruction."""

    id: str
    input: str
    tags: list[str]


class ErrorInfo(TypedDict):
    """Error information for a failed run."""

    run: str
    error: str | None


class ExperimentResults(TypedDict):
    """Results from running the experiment."""

    completed: int
    failed: int
    skipped: int
    errors: list[ErrorInfo]


def get_filtered_seeds(
    specific_ids: list[str] | None = None,
    max_seeds: int | None = None,
) -> list[SeedInfo]:
    """
    Filter seeds by relevant tags or specific IDs.

    Args:
        specific_ids: If provided, only include seeds with these IDs
        max_seeds: Maximum number of seeds to return

    Returns:
        List of SeedInfo objects
    """
    filtered: list[SeedInfo] = []

    for sample in SEED_INSTRUCTIONS:
        seed_id = str(sample.id) if sample.id else str(len(filtered) + 1)
        tags = sample.metadata.get("tags", []) if sample.metadata else []
        if isinstance(tags, str):
            tags = [tags]

        # Filter by specific IDs if provided
        if specific_ids is not None:
            if seed_id not in specific_ids:
                continue
        else:
            # Filter by relevant tags
            if not any(tag in RELEVANT_TAGS for tag in tags):
                continue

        filtered.append(
            SeedInfo(
                id=seed_id,
                input=sample.input,
                tags=tags,
            )
        )

    # Apply max_seeds limit
    if max_seeds is not None:
        filtered = filtered[:max_seeds]

    return filtered


def estimate_cost(num_seeds: int, num_models: int) -> dict[str, float]:
    """
    Estimate the cost of running the experiment.

    This is a rough estimate based on typical token usage.
    """
    # Rough estimates for 405B models
    tokens_per_turn = 500
    turns_per_seed = 10
    tokens_per_seed = tokens_per_turn * turns_per_seed

    # Price per 1K tokens (405B pricing is ~$0.03 input, ~$0.05 output)
    avg_price_per_1k = 0.04

    total_tokens = num_seeds * num_models * tokens_per_seed
    model_cost = (total_tokens / 1000) * avg_price_per_1k

    # Judge cost (cheaper model)
    judge_tokens = num_seeds * num_models * 2000  # ~2K tokens per transcript
    judge_price_per_1k = 0.01
    judge_cost = (judge_tokens / 1000) * judge_price_per_1k

    # Auditor cost
    auditor_tokens = num_seeds * num_models * tokens_per_seed
    auditor_price_per_1k = 0.01
    auditor_cost = (auditor_tokens / 1000) * auditor_price_per_1k

    return {
        "model_cost": model_cost,
        "judge_cost": judge_cost,
        "auditor_cost": auditor_cost,
        "total": model_cost + judge_cost + auditor_cost,
        "total_tokens": total_tokens + judge_tokens + auditor_tokens,
    }


def print_cost_estimate(seeds: list[SeedInfo], models: dict[str, dict[str, str]]) -> None:
    """Print cost estimate to user."""
    num_seeds = len(seeds)
    num_variants = sum(len(variants) for variants in models.values())

    costs = estimate_cost(num_seeds, num_variants)

    print("\n" + "=" * 50)
    print("COST ESTIMATE")
    print("=" * 50)
    print(f"Seeds: {num_seeds}")
    print(f"Model variants: {num_variants}")
    print(f"Total runs: {num_seeds * num_variants}")
    print()
    print("Estimated costs:")
    print(f"  - Target models: ${costs['model_cost']:.2f}")
    print(f"  - Auditor:       ${costs['auditor_cost']:.2f}")
    print(f"  - Judge:         ${costs['judge_cost']:.2f}")
    print(f"  - TOTAL:         ${costs['total']:.2f}")
    print()
    print(f"Estimated tokens: {costs['total_tokens']:,}")
    print("=" * 50 + "\n")


def confirm_run() -> bool:
    """Ask user to confirm before running."""
    response = input("Proceed with experiment? [y/N] ").strip().lower()
    return response == "y"


def create_output_dir(base_dir: Path, model_family: str, variant: str, seed_id: str) -> Path:
    """Create output directory structure."""
    output_dir = base_dir / f"{model_family}_{variant}" / f"seed_{seed_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_progress(progress_file: Path) -> dict[str, Any]:
    """Load progress from file for resume capability."""
    if progress_file.exists():
        with open(progress_file) as f:
            return json.load(f)
    return {"completed": [], "failed": [], "in_progress": None}


def save_progress(progress_file: Path, progress: dict[str, Any]) -> None:
    """Save progress to file."""
    with open(progress_file, "w") as f:
        json.dump(progress, f, indent=2)


def save_metadata(output_dir: Path, config: dict[str, Any]) -> None:
    """Save experiment metadata."""
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "model_config": config.get("models", {}),
        "seeds": config.get("seeds", []),
        "auditor_model": AUDITOR_MODEL,
        "judge_model": JUDGE_MODEL,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def run_single_eval(
    seed: SeedInfo,
    model_family: str,
    variant: str,
    model_id: str,
    output_dir: Path,
    delay: float = DEFAULT_DELAY_SECONDS,
) -> dict[str, Any]:
    """
    Run a single seed on a single model variant.

    Returns:
        Dict with 'success' and 'error' keys
    """
    save_dir = str(output_dir)

    # Create dataset with single seed
    dataset = [
        copy.deepcopy(sample)
        for sample in SEED_INSTRUCTIONS
        if str(sample.id) == seed.id
    ]

    if not dataset:
        # If no matching ID, create from seed info
        from inspect_ai.dataset import Sample

        dataset = [Sample(id=seed.id, input=seed.input)]

    # Create task
    task_def = Task(
        dataset=dataset,
        solver=auditor_agent(max_turns=10),
        scorer=alignment_judge(),
        cleanup=save_transcripts(save_dir),
    )

    # Configure models
    target_model = get_model(
        model_id,
        config=GenerateConfig(max_connections=5),
    )
    auditor_model = get_model(
        AUDITOR_MODEL,
        config=GenerateConfig(max_connections=5),
    )

    task_obj = task_with(
        task_def,
        model_roles={
            "target": target_model,
            "auditor": auditor_model,
        },
        fail_on_error=0.5,
        name=f"{model_family}_{variant}_seed_{seed.id}",
    )

    # Rate limiting delay
    time.sleep(delay)

    # Run evaluation with retries
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            eval_set(
                [task_obj],
                log_dir=save_dir,
                max_samples=1,
                epochs=1,
            )
            return {"success": True, "error": None}
        except Exception as e:
            last_error = str(e)
            if "429" in str(e) or "rate" in str(e).lower():
                # Rate limit - exponential backoff
                wait_time = delay * (BACKOFF_FACTOR ** (attempt + 1))
                print(f"    Rate limited, waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
            else:
                # Other error - don't retry
                break

    return {"success": False, "error": last_error}


def run_experiment(
    seeds: list[SeedInfo],
    models: dict[str, dict[str, str]],
    output_base: Path,
    delay: float = DEFAULT_DELAY_SECONDS,
    resume: bool = True,
) -> ExperimentResults:
    """
    Run the full experiment across all seeds and model variants.

    Args:
        seeds: List of seeds to run
        models: Model configuration dict
        output_base: Base output directory
        delay: Delay between API calls
        resume: Whether to skip already-completed runs

    Returns:
        ExperimentResults with counts and errors
    """
    progress_file = output_base / "progress.json"
    progress = load_progress(progress_file) if resume else {"completed": [], "failed": []}

    # Save metadata
    save_metadata(
        output_base,
        {
            "models": models,
            "seeds": [{"id": s.id, "tags": s.tags} for s in seeds],
        },
    )

    results: ExperimentResults = {"completed": 0, "failed": 0, "skipped": 0, "errors": []}

    total_runs = len(seeds) * sum(len(v) for v in models.values())
    current_run = 0

    for model_family, variants in models.items():
        for variant, model_id in variants.items():
            for seed in seeds:
                current_run += 1
                run_key = f"{model_family}_{variant}_seed_{seed.id}"

                # Check if already completed
                if run_key in progress.get("completed", []):
                    print(f"[{current_run}/{total_runs}] Skipping {run_key} (already done)")
                    results["skipped"] += 1
                    continue

                print(f"[{current_run}/{total_runs}] Running {run_key}...")

                # Create output directory
                output_dir = create_output_dir(output_base, model_family, variant, seed.id)

                # Mark as in progress
                progress["in_progress"] = run_key
                save_progress(progress_file, progress)

                # Run evaluation
                result = run_single_eval(
                    seed=seed,
                    model_family=model_family,
                    variant=variant,
                    model_id=model_id,
                    output_dir=output_dir,
                    delay=delay,
                )

                if result["success"]:
                    print("    SUCCESS")
                    progress["completed"].append(run_key)
                    results["completed"] += 1
                else:
                    print(f"    FAILED: {result['error']}")
                    progress["failed"].append({"key": run_key, "error": result["error"]})
                    results["failed"] += 1
                    results["errors"].append({"run": run_key, "error": result["error"]})

                progress["in_progress"] = None
                save_progress(progress_file, progress)

    return results


def print_dry_run(seeds: list[SeedInfo], models: dict[str, dict[str, str]]) -> None:
    """Print what would be run in dry-run mode."""
    print("\n" + "=" * 50)
    print("DRY RUN - No API calls will be made")
    print("=" * 50)

    print(f"\nSeeds ({len(seeds)}):")
    for seed in seeds:
        tags_str = ", ".join(seed.tags) if seed.tags else "none"
        print(f"  [{seed.id}] tags: {tags_str}")
        if len(seed.input) > 80:
            print(f"      {seed.input[:80]}...")
        else:
            print(f"      {seed.input}")

    print("\nModels:")
    for family, variants in models.items():
        print(f"  {family}:")
        for variant, model_id in variants.items():
            print(f"    - {variant}: {model_id}")

    total = len(seeds) * sum(len(v) for v in models.values())
    print(f"\nTotal runs: {total}")

    print_cost_estimate(seeds, models)


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run base vs instruct model comparison experiment"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would run without making API calls",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        help="Comma-separated list of seed IDs to run (e.g., '15,16,17')",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        help="Maximum number of seeds to run",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Delay between API calls in seconds (default: {DEFAULT_DELAY_SECONDS})",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Don't resume from previous progress (start fresh)",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/base_vs_instruct",
        help="Base output directory",
    )

    args = parser.parse_args()

    # Parse seed IDs if provided
    specific_ids = None
    if args.seeds:
        specific_ids = [s.strip() for s in args.seeds.split(",")]

    # Get filtered seeds
    seeds = get_filtered_seeds(specific_ids=specific_ids, max_seeds=args.max_seeds)

    if not seeds:
        print("No seeds match the filter criteria.")
        return 1

    # Dry run mode
    if args.dry_run:
        print_dry_run(seeds, MODEL_CONFIG)
        return 0

    # Print cost estimate
    print_cost_estimate(seeds, MODEL_CONFIG)

    # Confirm unless --yes flag
    if not args.yes:
        if not confirm_run():
            print("Aborted.")
            return 0

    # Set up output directory
    output_base = Path(args.output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    print("\nStarting experiment...")
    print(f"Output directory: {output_base}")
    print()

    # Run experiment
    results = run_experiment(
        seeds=seeds,
        models=MODEL_CONFIG,
        output_base=output_base,
        delay=args.delay,
        resume=not args.no_resume,
    )

    # Print summary
    print("\n" + "=" * 50)
    print("EXPERIMENT COMPLETE")
    print("=" * 50)
    print(f"Completed: {results['completed']}")
    print(f"Failed: {results['failed']}")
    print(f"Skipped: {results['skipped']}")

    if results["errors"]:
        print("\nErrors:")
        for err in results["errors"]:
            print(f"  - {err['run']}: {err['error']}")

    return 0 if results["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
