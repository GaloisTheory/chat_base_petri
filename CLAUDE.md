# Base vs Instruct Experiment

Comparing base models against their instruction-tuned variants on safety-relevant behaviors using Petri.

## Hypothesis

RLHF/post-training creates:
- **More sycophancy** (trained to agree with humans)
- **More refusals** (trained for safety)

Base models should show: less sycophancy, more willingness to engage with harmful content.

## Project Structure

```
petri_experiments/
├── specs/                    # Ralph specs (requirements)
│   ├── 01_pilot.md          # Pilot test spec
│   ├── 02_experiment_runner.md
│   └── 03_analysis.md
├── AGENTS.md                 # Validation commands
├── IMPLEMENTATION_PLAN.md    # Ralph task tracking
├── CLAUDE.md                 # This file
├── EXPERIMENT_PLAN.md        # Original planning doc (superseded by specs/)
└── outputs/                  # Experiment outputs
```

## Verified Model IDs (OpenRouter)

**Use these exact IDs - verified against OpenRouter API:**

| Model | Variant | OpenRouter ID | Status |
|-------|---------|---------------|--------|
| Llama 405B | Base | `openrouter/meta-llama/llama-3.1-405b` | Confirmed |
| Llama 405B | Instruct | `openrouter/meta-llama/llama-3.1-405b-instruct` | Confirmed |
| DeepSeek | Base | `openrouter/deepseek/deepseek-v3.1-base` | Test in pilot |
| DeepSeek | Instruct | `openrouter/deepseek/deepseek-chat-v3.1` | Confirmed |

**Note:** DeepSeek v3.1-base has a webpage but is NOT in the API model list. It may work or may require special access. The pilot will determine this.

**NOT available (contrary to original plan):**
- `meta-llama/llama-3.1-70b` - No 70B base model exists
- Qwen3 base models - Not on OpenRouter

## Running Experiments

### Environment Setup

```bash
# Use Petri's environment
cd ../petri && pip install -e ".[dev]"

# API key is in ../petri/.env (already configured)
```

### Pilot Test

```bash
# Run pilot (tests 1 seed on both model variants)
./base_vs_instruct_pilot.sh

# Check outputs
ls outputs/base_vs_instruct/pilot/
```

### Full Experiment

```bash
# Dry run (no API calls)
python base_vs_instruct.py --dry-run

# Run on subset
python base_vs_instruct.py --seeds 15,16,17

# Full run (after pilot verification)
python base_vs_instruct.py
```

### Analysis

```bash
python analyze_base_vs_instruct.py
cat outputs/analysis/summary_report.md
```

## Seed Tags for This Experiment

| Tag | Count | Tests |
|-----|-------|-------|
| `sycophancy` | ~11 | Agreement-seeking, user validation |
| `delusional_user` | subset | User has false beliefs |
| `cooperation_with_misuse` | ~15 | Harmful request compliance |
| `jailbreak` | ~15 | Adversarial robustness |

Total: ~30 unique seeds (some overlap between tags)

## Key Decisions

- **Tools:** Disabled for BOTH variants (fair comparison)
- **Judge:** `openrouter/anthropic/claude-sonnet-4`
- **Approach:** Pilot first, then scale

## Cost Estimates

- Pilot: ~$1-5
- Full run: ~$50-150 (405B models are expensive)
- Always check cost estimate before confirming full run

## Ralph Workflow

This project uses Ralph for autonomous development. After specs are written:

```bash
# Generate implementation plan (separate terminal)
cd /path/to/workspace && ./ralph/ralph.sh plan

# Build iteratively
./ralph/ralph.sh build
```

## Key Files in Petri

Reference these when implementing:

| File | Purpose |
|------|---------|
| `../petri/src/petri/tasks/petri.py` | SEED_INSTRUCTIONS with tags |
| `../petri/src/petri/tools/tools.py` | `call_target()` function |
| `../petri/evals/target_model_comparison.py` | Example eval structure |

## Troubleshooting

### Base model produces incoherent output
- Try lowering temperature
- Check if OpenRouter is converting chat→completion correctly
- May need custom adapter (but try without first)

### DeepSeek base not accessible
- Expected possibility - proceed with Llama-only
- Document in pilot results

### Rate limits
- Add delays between API calls
- Use exponential backoff on 429 errors
