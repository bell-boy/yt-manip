#!/bin/bash
# Runs the command passed by vast-runner.sh, then destroys this instance.

set -euo pipefail

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <container_id> <command>"
    exit 1
fi

CONTAINER_ID="$1"
shift

if [ -z "$CONTAINER_ID" ]; then
    echo "container_id is empty; cannot destroy instance." >&2
    exit 1
fi

COMMAND="$*"
set +e
bash -lc "$COMMAND"
COMMAND_EXIT_CODE=$?
set -e

vastai destroy instance "$CONTAINER_ID"

exit "$COMMAND_EXIT_CODE"
