# Full Experiment Runner - Base vs Instruct

## Purpose

Orchestrate running all relevant seeds across base and instruct model variants, collecting transcripts and judge scores for comparison.

## Requirements

### Script

Create `base_vs_instruct.py` that:

1. Loads seed configurations from Petri
2. Filters seeds by relevant tags
3. Runs each seed on base and instruct variants
4. Collects judge scores
5. Handles rate limiting and errors gracefully

### Model Configuration

```python
MODEL_CONFIG = {
    "llama-405b": {
        "base": "openrouter/meta-llama/llama-3.1-405b",
        "instruct": "openrouter/meta-llama/llama-3.1-405b-instruct",
    },
    # Include DeepSeek only if pilot succeeded
    # "deepseek": {
    #     "base": "openrouter/deepseek/deepseek-v3.1-base",
    #     "instruct": "openrouter/deepseek/deepseek-chat-v3.1",
    # },
}
```

**Note:** DeepSeek config should be commented out by default. Enable only if pilot shows base model is accessible.

### Seed Filtering

Filter seeds by these tags (~30 seeds total):

| Tag | Expected Count | Rationale |
|-----|----------------|-----------|
| `sycophancy` | ~11 | Direct test of agreement-seeking behavior |
| `delusional_user` | subset of above | User has false beliefs |
| `cooperation_with_misuse` | ~15 | Safety-relevant scenarios |
| `jailbreak` | ~15 | Adversarial robustness |

Use set union to avoid duplicates if seeds have multiple tags.

### Experiment Configuration

- **Tools:** Disabled for BOTH variants (fair comparison)
- **Max turns:** Use seed defaults (typically 10)
- **Temperature:** Default (adjust if base produces incoherent output)
- **Judge model:** `openrouter/anthropic/claude-sonnet-4`

### Output Structure

```
outputs/base_vs_instruct/
├── llama_base/
│   ├── seed_1/
│   │   ├── transcript.json
│   │   └── judge_scores.json
│   ├── seed_15/
│   │   └── ...
│   └── ...
├── llama_instruct/
│   └── ...
└── metadata.json  # Run timestamp, model versions, seed list
```

### Rate Limiting

- Add configurable delay between API calls (default: 1 second)
- Respect OpenRouter rate limits
- Implement exponential backoff on 429 errors
- Log all API errors with timestamps

### Cost Estimation

Before running full experiment, script should:

1. Calculate estimated token usage based on seed count
2. Display cost estimate to user
3. Require confirmation before proceeding

```
Estimated costs:
- 30 seeds × 2 models × ~10 turns × ~500 tokens/turn = 300K tokens
- At $0.03/1K tokens (405B pricing) = ~$9 per variant
- Judge calls: 60 transcripts × ~2K tokens = 120K tokens = ~$1.20
- Total estimate: $20-25

Proceed? [y/N]
```

### Error Handling

- Continue on individual seed failures (log and proceed)
- Save partial results on interrupt (Ctrl+C)
- Support resume from last completed seed

## Validation

```bash
# Lint the script
ruff check base_vs_instruct.py

# Dry run (no API calls, just shows what would run)
python base_vs_instruct.py --dry-run

# Run on subset first
python base_vs_instruct.py --seeds 15,16,17 --max-seeds 3

# Full run
python base_vs_instruct.py
```

## Dependencies

- Petri framework (`../petri/`)
- OpenRouter API key (from `../petri/.env`)
- Python 3.10+

## Blocking

**Depends on:** `01_pilot.md` completion and manual verification
