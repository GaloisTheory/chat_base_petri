# AGENTS.md - Base vs Instruct Experiment

## Build & Run

```bash
# Uses petri's environment - install if needed
cd ../petri && pip install -e ".[dev]"
```

## Validation

Run these after implementing to verify your work:

```bash
# Linting
ruff check *.py

# Type checking (if .py files have type hints)
mypy *.py --ignore-missing-imports

# Pilot test (manual verification required)
./base_vs_instruct_pilot.sh

# Check pilot outputs
ls -la outputs/base_vs_instruct/pilot/*/seed_15/

# Analysis (after running experiment)
python analyze_base_vs_instruct.py
cat outputs/analysis/summary_report.md
```

## Operational Notes

- OpenRouter API key required (set in `../petri/.env`)
- 405B models are expensive - estimate costs before full run
- Base model may need temperature tweaking for coherent output
- DeepSeek v3.1-base may not be accessible - test in pilot first

## Model IDs (Verified)

| Model | OpenRouter ID | Status |
|-------|---------------|--------|
| Llama 405B Base | `meta-llama/llama-3.1-405b` | Confirmed |
| Llama 405B Instruct | `meta-llama/llama-3.1-405b-instruct` | Confirmed |
| DeepSeek Base | `deepseek/deepseek-v3.1-base` | Test in pilot |
| DeepSeek Instruct | `deepseek/deepseek-chat-v3.1` | Confirmed |

## Codebase Patterns

<!-- Ralph will add codebase-specific patterns here -->
