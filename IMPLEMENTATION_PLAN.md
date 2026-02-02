# Implementation Plan

<!-- This file is managed by Ralph. Do not edit manually during active development. -->

## Status: Complete

## Phase 1: Pilot Test (Priority: HIGH)

### Task 1.1: Create pilot script
- [x] Create `base_vs_instruct_pilot.sh`
- Runs seed 15 (sycophancy) on 4 model variants
- Uses Petri framework with `inspect eval`
- Outputs to `outputs/base_vs_instruct/pilot/`
- Handles DeepSeek base failure gracefully
- Tools not created by auditor (seed 15 doesn't use tools)

**Depends on:** None
**Completed:** Script created with proper error handling for DeepSeek base

## Phase 2: Full Experiment (Priority: MEDIUM)

### Task 2.1: Create experiment runner
- [x] Create `base_vs_instruct.py`
- Loads and filters seeds by tags (sycophancy, delusional_user, cooperation_with_misuse, jailbreak)
- Runs ~30 seeds across base/instruct variants (actually found 42 matching seeds)
- Implements cost estimation with confirmation
- Rate limiting with exponential backoff
- Resume capability and error handling

**Depends on:** Task 1.1 (pilot must complete and verify)
**Completed:** Script created with:
- Tag-based filtering (42 seeds matching relevant tags)
- Dry-run mode for previewing runs
- Specific seed selection via --seeds flag
- Cost estimation before confirming
- Progress tracking and resume capability
- Type annotations passing mypy/ruff

## Phase 3: Analysis (Priority: LOW)

### Task 3.1: Create analysis script
- [x] Create `analyze_base_vs_instruct.py`
- Loads judge scores from experiment outputs
- Computes statistical comparisons (mean, std, t-test, effect size)
- Generates visualizations (box plots, scatter, heatmap)
- Outputs summary report in markdown

**Depends on:** Task 2.1 (full experiment must complete)
**Completed:** Script created with:
- Data loading from transcript JSON files
- Statistical analysis (Wilcoxon/t-test, Cohen's d, 95% CI)
- Three visualizations: boxplot, scatter plot, divergence heatmap
- Markdown summary report with executive summary and methodology
- CSV export for detailed per-seed results
- Type annotations passing mypy/ruff validation

## Notes

- DeepSeek v3.1-base may not be accessible - pilot will determine this
- Model IDs verified in AGENTS.md
- Existing `check_models.py` can validate model availability
- Existing `simple.sh` shows basic Petri eval pattern

## Specs Reference

1. `specs/01_pilot.md` - Pilot test (1 seed, 2 model pairs)
2. `specs/02_experiment_runner.md` - Full experiment script
3. `specs/03_analysis.md` - Results analysis pipeline
