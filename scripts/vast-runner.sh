#!/bin/bash
# Generic Vast AI runner script.
# It launches a matching instance, waits for `running`, discovers SSH endpoint
# from `vastai show instances`, syncs the current directory over rsync, then runs
# scripts/on-instance.sh with the command passed to this script.

set -euo pipefail

GPU_NAME="RTX_4090"
NUM_GPUS=1
DISK_SIZE=500
POLL_INTERVAL=5
REMOTE_BASE_DIR="/workspace"
REMOTE_ON_INSTANCE_RELATIVE_PATH="scripts/on-instance.sh"
SSH_USER="${SSH_USER:-root}"
SSH_IDENTITY="${SSH_IDENTITY:-$HOME/.ssh/id_ed25519}"

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <command>"
    exit 1
fi

COMMAND_ARGS=("$@")
LOCAL_DIR="$(pwd)"
PROJECT_NAME="$(basename "$LOCAL_DIR")"
REMOTE_PROJECT_DIR="${REMOTE_BASE_DIR}/${PROJECT_NAME}"
REMOTE_ON_INSTANCE_PATH="${REMOTE_PROJECT_DIR}/${REMOTE_ON_INSTANCE_RELATIVE_PATH}"
LOCAL_LOG_DIR="${LOCAL_DIR}/logs"

mkdir -p "$LOCAL_LOG_DIR"

# Look for the cheapest available machine that matches the criteria.
OFFER_ID=$(vastai search offers "gpu_name=$GPU_NAME num_gpus=$NUM_GPUS" -o "dph" | awk 'NR==2 {print $1}')

if [ -z "$OFFER_ID" ]; then
    echo "No available machines found that match the criteria."
    exit 1
fi

echo "Found offer: $OFFER_ID"

# Start instance from the selected offer.
CREATE_OUTPUT=$(vastai create instance "$OFFER_ID" --image vastai/pytorch --disk "$DISK_SIZE" --ssh --direct --raw)
INSTANCE_ID=$(echo "$CREATE_OUTPUT" | sed -n 's/.*new_contract[^0-9]*\([0-9][0-9]*\).*/\1/p' | head -n 1)

if [ -z "$INSTANCE_ID" ]; then
    echo "Failed to parse created instance ID from:"
    echo "$CREATE_OUTPUT"
    exit 1
fi

echo "Created instance: $INSTANCE_ID"

# Wait for instance row to report status `running`.
echo "Waiting for instance $INSTANCE_ID to reach status 'running'..."
while true; do
    STATUS=$(vastai show instances | awk -v id="$INSTANCE_ID" '$1 == id {print $3; exit}')
    STATUS_LOWER=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
    if [ "$STATUS_LOWER" = "running" ]; then
        echo "Instance $INSTANCE_ID is running."
        break
    fi

    if [ -n "$STATUS" ]; then
        echo "Current status for $INSTANCE_ID: $STATUS"
    else
        echo "Instance $INSTANCE_ID not listed yet."
    fi

    sleep "$POLL_INTERVAL"
done

# Parse SSH endpoint from columns shown by `vastai show instances`.
# Expected row format:
# ID Machine Status ... SSH Addr SSH Port ...
INSTANCE_CONN=$(vastai show instances | awk -v id="$INSTANCE_ID" '$1 == id {print $10, $11; exit}')
SSH_ADDR=$(echo "$INSTANCE_CONN" | awk '{print $1}')
SSH_PORT=$(echo "$INSTANCE_CONN" | awk '{print $2}')

if [ -z "$SSH_ADDR" ] || [ -z "$SSH_PORT" ]; then
    echo "Failed to parse SSH addr/port for instance $INSTANCE_ID from 'vastai show instances'."
    exit 1
fi

REMOTE_HOST="${SSH_USER}@${SSH_ADDR}"
SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$SSH_PORT")
if [ -f "$SSH_IDENTITY" ]; then
    SSH_OPTS=(-i "$SSH_IDENTITY" "${SSH_OPTS[@]}")
fi

printf -v RSYNC_SSH_CMD "%q " ssh "${SSH_OPTS[@]}"

echo "Instance SSH endpoint: $SSH_ADDR:$SSH_PORT"
echo "Waiting for SSH on $REMOTE_HOST ..."
until ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "echo ssh-ready" >/dev/null 2>&1; do
    sleep "$POLL_INTERVAL"
done

echo "Syncing $LOCAL_DIR to $REMOTE_HOST:$REMOTE_PROJECT_DIR via rsync ..."
ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "mkdir -p '$REMOTE_PROJECT_DIR'"
rsync -az --exclude ".git/" --filter=':- .gitignore' -e "$RSYNC_SSH_CMD" "$LOCAL_DIR/" "$REMOTE_HOST:$REMOTE_PROJECT_DIR/"

if ! ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "test -f '$REMOTE_ON_INSTANCE_PATH'"; then
    echo "Remote script not found: $REMOTE_ON_INSTANCE_PATH"
    exit 1
fi

printf -v COMMAND_ESCAPED "%q " "${COMMAND_ARGS[@]}"
printf -v INSTANCE_ID_ESCAPED "%q" "$INSTANCE_ID"
REMOTE_COMMAND="cd '$REMOTE_PROJECT_DIR' && bash '$REMOTE_ON_INSTANCE_PATH' $INSTANCE_ID_ESCAPED $COMMAND_ESCAPED"

LOG_OUT="${LOCAL_LOG_DIR}/${INSTANCE_ID}.out"
LOG_ERR="${LOCAL_LOG_DIR}/${INSTANCE_ID}.err"

echo "Running remote command via ssh and $REMOTE_ON_INSTANCE_PATH ..."
echo "stdout -> $LOG_OUT"
echo "stderr -> $LOG_ERR"
ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "$REMOTE_COMMAND" >"$LOG_OUT" 2>"$LOG_ERR"
