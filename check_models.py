#!/usr/bin/env python3
"""Validate OpenRouter model IDs before running eval."""

import sys
import urllib.request
import json


def get_openrouter_models():
    """Fetch available models from OpenRouter API."""
    url = "https://openrouter.ai/api/v1/models"
    req = urllib.request.Request(url, headers={"User-Agent": "petri-experiments"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    return {m["id"] for m in data.get("data", [])}


def main():
    if len(sys.argv) < 2:
        print("Usage: check_models.py MODEL_ID [MODEL_ID ...]")
        sys.exit(1)

    model_ids = sys.argv[1:]

    try:
        available = get_openrouter_models()
    except Exception as e:
        print(f"Warning: Could not fetch OpenRouter models: {e}")
        print("Proceeding without validation...")
        sys.exit(0)

    # Strip openrouter/ prefix for validation
    to_check = []
    for mid in model_ids:
        if mid.startswith("openrouter/"):
            to_check.append(mid[len("openrouter/"):])
        else:
            to_check.append(mid)

    missing = [m for m in to_check if m not in available]

    if missing:
        print("ERROR: Invalid model ID(s):")
        for m in missing:
            print(f"  - {m}")
        print("\nAvailable Anthropic models:")
        anthropic_models = sorted(m for m in available if "anthropic" in m.lower())
        for m in anthropic_models:
            print(f"  - {m}")
        sys.exit(1)

    print("All model IDs validated successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
