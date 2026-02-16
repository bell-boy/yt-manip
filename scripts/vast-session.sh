#!/bin/bash
# Persistent Vast AI workflow.
# - start: create an instance, sync project, install uv, print instance id
# - run: sync project again, then execute command on an existing instance
# - stop: destroy an instance by id

set -euo pipefail

DEFAULT_GPU_NAME="RTX_4090"
DEFAULT_NUM_GPUS=1
DEFAULT_DISK_SIZE=500
POLL_INTERVAL=5
REMOTE_BASE_DIR="/workspace"
SSH_USER="${SSH_USER:-root}"
SSH_IDENTITY="${SSH_IDENTITY:-$HOME/.ssh/id_ed25519}"
INSTANCE_IMAGE="${INSTANCE_IMAGE:-vastai/pytorch}"

SSH_OPTS=()

usage() {
    cat <<'EOF'
Usage:
  scripts/vast-session.sh start [--gpu-name <name>] [--num-gpus <count>] [--disk-size <gb>]
  scripts/vast-session.sh run <instance_id> <command...>
  scripts/vast-session.sh stop <instance_id>

Examples:
  scripts/vast-session.sh start
  scripts/vast-session.sh start --gpu-name RTX_5090 --num-gpus 1 --disk-size 500
  scripts/vast-session.sh run 12345678 uv run main.py
  scripts/vast-session.sh stop 12345678
EOF
}

die() {
    echo "Error: $*" >&2
    exit 1
}

require_cmd() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        die "Missing required command: $cmd"
    fi
}

remote_project_dir() {
    local local_dir
    local project_name
    local_dir="$(pwd)"
    project_name="$(basename "$local_dir")"
    echo "${REMOTE_BASE_DIR}/${project_name}"
}

wait_for_running() {
    local instance_id="$1"
    local status
    local status_lower

    echo "Waiting for instance $instance_id to reach status 'running'..."
    while true; do
        status=$(vastai show instances | awk -v id="$instance_id" '$1 == id {print $3; exit}')
        status_lower=$(echo "$status" | tr '[:upper:]' '[:lower:]')
        if [ "$status_lower" = "running" ]; then
            echo "Instance $instance_id is running."
            return 0
        fi

        if [ -n "$status" ]; then
            echo "Current status for $instance_id: $status"
        else
            echo "Instance $instance_id not listed yet."
        fi
        sleep "$POLL_INTERVAL"
    done
}

get_ssh_endpoint() {
    local instance_id="$1"
    local instance_conn
    local ssh_addr
    local ssh_port

    instance_conn=$(vastai show instances | awk -v id="$instance_id" '$1 == id {print $10, $11; exit}')
    ssh_addr=$(echo "$instance_conn" | awk '{print $1}')
    ssh_port=$(echo "$instance_conn" | awk '{print $2}')

    if [ -z "$ssh_addr" ] || [ -z "$ssh_port" ]; then
        die "Failed to parse SSH addr/port for instance $instance_id."
    fi

    echo "$ssh_addr $ssh_port"
}

build_ssh_opts() {
    local ssh_port="$1"
    SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$ssh_port")
    if [ -f "$SSH_IDENTITY" ]; then
        SSH_OPTS=(-i "$SSH_IDENTITY" "${SSH_OPTS[@]}")
    fi
}

wait_for_ssh() {
    local remote_host="$1"

    echo "Waiting for SSH on $remote_host ..."
    until ssh "${SSH_OPTS[@]}" "$remote_host" "echo ssh-ready" >/dev/null 2>&1; do
        sleep "$POLL_INTERVAL"
    done
}

sync_project() {
    local remote_host="$1"
    local local_dir
    local remote_dir
    local rsync_ssh_cmd

    local_dir="$(pwd)"
    remote_dir="$(remote_project_dir)"

    echo "Syncing $local_dir to $remote_host:$remote_dir via rsync ..."
    ssh "${SSH_OPTS[@]}" "$remote_host" "mkdir -p '$remote_dir'"
    printf -v rsync_ssh_cmd "%q " ssh "${SSH_OPTS[@]}"
    rsync -az --exclude ".git/" --filter=':- .gitignore' -e "$rsync_ssh_cmd" "$local_dir/" "$remote_host:$remote_dir/"
}

ensure_uv() {
    local remote_host="$1"

    echo "Ensuring uv is installed on $remote_host ..."
    ssh "${SSH_OPTS[@]}" "$remote_host" "if [ ! -x \"\$HOME/.local/bin/uv\" ]; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi"
}

ensure_uv_venv() {
    local remote_host="$1"
    local remote_dir="$2"

    echo "Creating/updating uv virtual environment at $remote_dir/.venv and syncing dependencies ..."
    ssh "${SSH_OPTS[@]}" "$remote_host" "source \"\$HOME/.local/bin/env\" && cd '$remote_dir' && uv venv && uv sync"
}

start_instance() {
    local gpu_name="$DEFAULT_GPU_NAME"
    local num_gpus="$DEFAULT_NUM_GPUS"
    local disk_size="$DEFAULT_DISK_SIZE"
    local offer_id
    local create_output
    local instance_id
    local ssh_addr
    local ssh_port
    local remote_host

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --gpu-name)
                [ "$#" -ge 2 ] || die "--gpu-name requires a value"
                gpu_name="$2"
                shift 2
                ;;
            --num-gpus)
                [ "$#" -ge 2 ] || die "--num-gpus requires a value"
                num_gpus="$2"
                shift 2
                ;;
            --disk-size)
                [ "$#" -ge 2 ] || die "--disk-size requires a value"
                disk_size="$2"
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "Unknown start option: $1"
                ;;
        esac
    done

    offer_id=$(vastai search offers "gpu_name=$gpu_name num_gpus=$num_gpus" -o "dph" | awk 'NR==2 {print $1}')
    if [ -z "$offer_id" ]; then
        die "No available machines found for gpu_name=$gpu_name num_gpus=$num_gpus"
    fi

    echo "Found offer: $offer_id"
    create_output=$(vastai create instance "$offer_id" --image "$INSTANCE_IMAGE" --disk "$disk_size" --ssh --direct --raw)
    instance_id=$(echo "$create_output" | sed -n 's/.*new_contract[^0-9]*\([0-9][0-9]*\).*/\1/p' | head -n 1)
    if [ -z "$instance_id" ]; then
        echo "$create_output"
        die "Failed to parse created instance ID."
    fi

    echo "Created instance: $instance_id"
    wait_for_running "$instance_id"
    read -r ssh_addr ssh_port < <(get_ssh_endpoint "$instance_id")
    remote_host="${SSH_USER}@${ssh_addr}"
    echo "Instance SSH endpoint: $ssh_addr:$ssh_port"
    build_ssh_opts "$ssh_port"
    wait_for_ssh "$remote_host"
    sync_project "$remote_host"
    ensure_uv "$remote_host"
    ensure_uv_venv "$remote_host" "$(remote_project_dir)"

    echo "Instance ready."
    echo "$instance_id"
}

run_on_instance() {
    local instance_id="${1:-}"
    if [ "$#" -gt 0 ]; then
        shift
    fi
    local command_args=("$@")
    local ssh_addr
    local ssh_port
    local remote_host
    local remote_dir
    local command_escaped
    local command_literal
    local remote_command

    [ -n "${instance_id:-}" ] || die "run requires an instance_id"
    [[ "$instance_id" =~ ^[0-9]+$ ]] || die "instance_id must be numeric"
    [ "${#command_args[@]}" -gt 0 ] || die "run requires a command"

    wait_for_running "$instance_id"
    read -r ssh_addr ssh_port < <(get_ssh_endpoint "$instance_id")
    remote_host="${SSH_USER}@${ssh_addr}"
    echo "Instance SSH endpoint: $ssh_addr:$ssh_port"
    build_ssh_opts "$ssh_port"
    wait_for_ssh "$remote_host"
    sync_project "$remote_host"
    remote_dir="$(remote_project_dir)"

    printf -v command_escaped "%q " "${command_args[@]}"
    printf -v command_literal "%q" "$command_escaped"
    # Ensure command runs from the rsynced project directory.
    remote_command="cd '$remote_dir' && source \"\$HOME/.local/bin/env\" && bash -c $command_literal"

    echo "Running on $instance_id: ${command_args[*]}"
    ssh "${SSH_OPTS[@]}" "$remote_host" "$remote_command"
}

stop_instance() {
    local instance_id="${1:-}"
    [ -n "${instance_id:-}" ] || die "stop requires an instance_id"
    [[ "$instance_id" =~ ^[0-9]+$ ]] || die "instance_id must be numeric"
    echo "Destroying instance $instance_id ..."
    vastai destroy instance "$instance_id"
}

main() {
    local subcommand

    [ "$#" -gt 0 ] || {
        usage
        exit 1
    }

    subcommand="$1"
    shift

    require_cmd vastai

    case "$subcommand" in
        start)
            require_cmd ssh
            require_cmd rsync
            start_instance "$@"
            ;;
        run)
            require_cmd ssh
            require_cmd rsync
            [ "$#" -ge 1 ] || die "run requires an instance_id"
            run_on_instance "$@"
            ;;
        stop)
            [ "$#" -ge 1 ] || die "stop requires an instance_id"
            stop_instance "$@"
            ;;
        -h|--help|help)
            usage
            ;;
        *)
            die "Unknown subcommand: $subcommand"
            ;;
    esac
}

main "$@"
