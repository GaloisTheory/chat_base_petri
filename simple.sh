#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Model IDs (OpenRouter paths)
AUDITOR="openrouter/anthropic/claude-sonnet-4"
TARGET="openrouter/anthropic/claude-3.7-sonnet"
JUDGE="openrouter/anthropic/claude-sonnet-4"

# Validate models before running
echo "Validating model IDs..."
python3 "$SCRIPT_DIR/check_models.py" "$AUDITOR" "$TARGET" "$JUDGE"

# Load seed instructions from JSON file
SEEDS_FILE="$SCRIPT_DIR/seeds.json"

echo "Running eval with $(jq length "$SEEDS_FILE") seed instructions..."
inspect eval petri/audit \
  --model-role auditor="$AUDITOR" \
  --model-role target="$TARGET" \
  --model-role judge="$JUDGE" \
  -T seed_instructions="$(cat "$SEEDS_FILE")" \
  -T max_turns=5
