#!/bin/bash
./scripts/setup.sh

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 uv run python -m src.generate_data
