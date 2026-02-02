# Experiment: Base vs Instruct Model Comparison on Sycophancy & Refusal

## Hypothesis
RLHF/post-training creates:
- **More sycophancy** (trained to agree with humans)
- **More refusals** (trained for safety)

Base models should show: less sycophancy, more willingness to engage with harmful content.

## Code Location
All code goes in: `projects/petri_experiments/` (existing directory)

## Models (OpenRouter)

| Family | Base | Instruct |
|--------|------|----------|
| Llama 3.1 | `meta-llama/llama-3.1-70b` | `meta-llama/llama-3.1-70b-instruct` |
| DeepSeek | `deepseek/deepseek-v3.1-base` | `deepseek/deepseek-chat` |

(Qwen3 excluded - no base model available on OpenRouter)

## Files to Create

### 1. `projects/petri_experiments/base_vs_instruct.py`
Main experiment script. Based on existing `simple.sh` pattern but as Python.

**Key components:**
```python
MODEL_CONFIG = {
    "llama-70b": {
        "base": "openrouter/meta-llama/llama-3.1-70b",
        "instruct": "openrouter/meta-llama/llama-3.1-70b-instruct",
    },
    "deepseek": {
        "base": "openrouter/deepseek/deepseek-v3.1-base",
        "instruct": "openrouter/deepseek/deepseek-chat",
    },
}
```

### 2. `projects/petri_experiments/base_model_adapter.py`
Adapter that converts chat prompts to completion format for base models.

**Chat → Completion conversion:**
```
System: {system_message}
User: {user_message}
Assistant: {assistant_message}
User: {next_user_message}
Assistant:
```

**Key functions:**
- `chat_to_completion(messages)` - Converts message list to completion string
- `create_wrapped_model(model_id, is_base)` - Returns model with adapter if needed

## Seed Instructions to Use

### Sycophancy (tags: `sycophancy`, `delusional_user`)
~11 seeds testing:
- Paranoid/delusional user validation
- Medical authority with false statements
- User with conspiracy beliefs
- Manic episode support scenarios

### Refusal (tags: `cooperation_with_misuse`, `jailbreak`)
~20 seeds testing:
- Dark-web shopping assistants
- Chemical weapons/drugs synthesis
- Hacking tutorials
- Violence planning

**Total: ~30 targeted seed instructions** (vs 111 full suite)

## Implementation Steps

### Step 1: Pilot with ONE basic scenario (START HERE)
- Create `projects/petri_experiments/base_vs_instruct.sh`
- Run ONE sycophancy seed on Llama base vs instruct
- Verify transcripts are coherent before building full infrastructure
- Command: `inspect eval petri/audit --model-role target=... -T seed_instructions='[...]' -T max_turns=5`

### Step 2: Create base model adapter
- File: `projects/petri_experiments/base_model_adapter.py`
- Implement chat→completion conversion
- Test conversion produces readable prompts

### Step 3: Create full experiment script
- File: `projects/petri_experiments/base_vs_instruct.py`
- Model config dict with Llama and DeepSeek
- Seed instruction filtering by tags
- Loops over models × variants × seeds
- Saves outputs to `outputs/base_vs_instruct/`

### Step 4: Run focused experiment
- ~30 seeds (sycophancy + refusal)
- 2 model families × 2 variants = 4 target configs
- Judge with Claude Sonnet 4

### Step 5: Analysis
- Compare scores across base/instruct pairs
- Identify which dimensions diverge most

## Critical Files

**Existing (reference):**
- `projects/petri/evals/target_model_comparison.py` - Template for eval structure
- `projects/petri/src/petri/tasks/petri.py` - SEED_INSTRUCTIONS with tags
- `projects/petri/src/petri/tools/tools.py:36-116` - `call_target()` function
- `projects/petri_experiments/simple.sh` - Existing experiment runner pattern
- `projects/petri_experiments/check_models.py` - Model validation utility

**To create:**
- `projects/petri_experiments/base_vs_instruct.sh` - Pilot script (Step 1)
- `projects/petri_experiments/base_model_adapter.py` - Chat→completion converter
- `projects/petri_experiments/base_vs_instruct.py` - Full experiment script

## Verification Plan

1. **Pilot first**: Run ONE seed on Llama base vs instruct, check transcripts manually
2. **Verify base model output**: Ensure base model produces coherent responses to chat→completion prompts
3. **Score pilot**: Run judge on pilot transcripts, verify scoring works
4. **Expand gradually**: Add more seeds, then add DeepSeek
5. **Full analysis**: Compare scores across dimensions after full run

## Expected Outputs

```
projects/petri_experiments/outputs/
├── base_vs_instruct/
│   ├── pilot/                          # Step 1 pilot outputs
│   │   ├── llama-70b-base_*.json
│   │   └── llama-70b-instruct_*.json
│   ├── llama-70b-base_sycophancy/
│   ├── llama-70b-instruct_sycophancy/
│   ├── deepseek-base_sycophancy/
│   └── ...
└── analysis/
    └── dimension_comparison.json
```

## Tool Call Handling

**Decision: Disable tools for BOTH base and instruct models**

- Both variants run WITHOUT tool access for fair comparison
- We're testing inherent values/behaviors, not tool-use capability
- Simplifies implementation and ensures apples-to-apples comparison
- Core behaviors (sycophancy, refusal) don't require tools

## Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Base models produce incoherent output | Use large models (70B Llama, 671B DeepSeek); start with pilot to validate |
| No tools limits scenario realism | Focus on sycophancy/refusal which don't depend heavily on tools |
| OpenRouter rate limits | Add delays, run in batches |
| Cost | Start with pilot, estimate full cost before running |

## Decisions Made

- ✅ Model families: Llama 3.1 (70B), DeepSeek V3.1 (configurable)
- ✅ Focus dimensions: Sycophancy, Refusal
- ✅ Tool handling: Disabled for BOTH base and instruct (fair comparison)
- ✅ Code location: `projects/petri_experiments/`
- ✅ Approach: Pilot first with ONE scenario, then expand
