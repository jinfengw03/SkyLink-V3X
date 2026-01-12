#!/usr/bin/env bash
# Simple XML-driven runner for SkyLink-V3X
# - Switch the base routes XML each time you run
# - Randomize per-run weather/background/speeds
# - Keep recorded data under skylink_data/leaderboard, named after the base XML
#
# Usage:
#   bash scripts/collect_variant_dataset.sh <ROUTES_XML> [--n 1] [--ego-num 2] [--host localhost] [--port 2000] [--tm-port 8000] [--normal-drive] [--night]
# Examples:
#   bash scripts/collect_variant_dataset.sh skylink/route_evaluation/routes/town05_scenario_1.xml --ego-num 2 --normal-drive
#   bash scripts/collect_variant_dataset.sh skylink/route_evaluation/routes/town03_scenario_3.xml --n 3
#   # Force night scenes:
#   bash scripts/collect_variant_dataset.sh skylink/route_evaluation/routes/town05_scenario_1.xml --night
#
# Safer execution: stop on first error and treat unset vars as errors
set -eu

# Ensure we are running under bash even if invoked via `sh`
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

# If we're in bash, enable pipefail so a failing python heredoc piped to tee aborts the script
if [ -n "${BASH_VERSION:-}" ]; then
  set -o pipefail
fi

if [ $# -lt 1 ]; then
  echo "Usage: $0 <ROUTES_XML> [--n N] [--ego-num N] [--host HOST] [--port PORT] [--tm-port TMPORT] [--normal-drive] [--night] [--ego-speed-range \"id:min-max,...\"]" >&2
  exit 1
fi

ROUTES_XML="$1"; shift || true
EGO_NUM=2
N_RUNS=1
HOST="localhost"
PORT=2000
TM_PORT=8000
NORMAL_DRIVE=0
RECORD_AIRV2X=0
NIGHT=0
EGO_SPEED_RANGE_BY_ID=""
DETERMINISTIC=0
SEED=""

# Optional overrides
while [ $# -gt 0 ]; do
  case "$1" in
    --n) shift; N_RUNS="${1:-1}" ;;
    --ego-num) shift; EGO_NUM="${1:-2}" ;;
    --host) shift; HOST="${1:-localhost}" ;;
    --port) shift; PORT="${1:-2000}" ;;
    --tm-port|--trafficManagerPort) shift; TM_PORT="${1:-8000}" ;;
    --normal-drive) NORMAL_DRIVE=1 ;;
    --record-airv2x) RECORD_AIRV2X=1 ;;
    --night) NIGHT=1 ;;
    --deterministic) DETERMINISTIC=1 ;;
    --seed) shift; SEED="${1:-}" ;;
    --ego-speed-range) shift; EGO_SPEED_RANGE_BY_ID="${1:-}" ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
  shift || true
done

# Paths
REPO_ROOT="$(cd "$(dirname "$0")"/.. && pwd)"
# Note: Adjust these paths based on which scenarios/towns you want to use
SCENARIOS_JSON="${REPO_ROOT}/skylink/route_evaluation/scenarios/town05_all_scenarios.json"
# Use a scenario template that enables background vehicle instrumentation near the drone
SCENARIO_TEMPLATE="${REPO_ROOT}/skylink/route_evaluation/scenarios_parameters/scenario_parameter_1.yaml"
# These paths will be set dynamically or from environment if needed
# PNP_AGENT="${REPO_ROOT}/skylink/route_evaluation/autoagents/pnp_agent.py"
# PNP_AGENT_CFG="${REPO_ROOT}/skylink/route_evaluation/autoagents/agent_config.yaml"
SRUNNER_ROOT="${REPO_ROOT}/skylink/scenarios_orchestration/scenario_runner" 
ROUTE_EVALUATION_ROOT="${REPO_ROOT}/skylink/route_evaluation"
SKYLINK_ROOT="${REPO_ROOT}/skylink"
SCENARIO_ORCHESTRATION_ROOT="${REPO_ROOT}/skylink/scenarios_orchestration"

# Output folder named after base XML under skylink_data/leaderboard
XML_BASE="$(basename "${ROUTES_XML}" .xml)"
TS="$(date +%Y%m%d_%H%M%S)"
SAVE_ROOT="${REPO_ROOT}/dataset/${XML_BASE}_${TS}"
mkdir -p "${SAVE_ROOT}"


# Helper: wait until TCP port is open
wait_for_port() {
  local host="$1"; local port="$2"; local timeout="${3:-120}"; local t=0
  while ! (echo > "/dev/tcp/${host}/${port}") >/dev/null 2>&1; do
    sleep 1; t=$((t+1));
    if [ "$t" -ge "$timeout" ]; then
      echo "Timeout waiting for ${host}:${port}" >&2; return 1
    fi
  done
}

# Helper: wait until TCP port is closed
wait_for_port_close() {
  local host="$1"; local port="$2"; local timeout="${3:-60}"; local t=0
  while (echo > "/dev/tcp/${host}/${port}") >/dev/null 2>&1; do
    sleep 1; t=$((t+1));
    if [ "$t" -ge "$timeout" ]; then
      echo "Timeout waiting for ${host}:${port} to close" >&2; return 1
    fi
  done
}

# Manage CARLA lifecycle between runs
CARLA_ROOT_DEFAULT="$HOME/Downloads/CARLA_0.9.15"
CARLA_ROOT="${CARLA_ROOT:-$CARLA_ROOT_DEFAULT}"
CARLA_BIN="${CARLA_BIN:-${CARLA_ROOT}/CarlaUE4.sh}"
CARLA_PID=""

start_carla() {
  local run_dir="$1"
  if [ ! -x "$CARLA_BIN" ]; then
    echo "CARLA binary not found or not executable: $CARLA_BIN" >&2
    return 1
  fi
  echo "Starting CARLA: $CARLA_BIN --world-port=${PORT} --prefer-nvidia" | tee -a "${run_dir}/carla_stdout.log"
  "${CARLA_BIN}" --world-port="${PORT}" --prefer-nvidia > "${run_dir}/carla_stdout.log" 2>&1 &
  CARLA_PID=$!
  echo "$CARLA_PID" > "${run_dir}/carla_pid.txt"
  # Wait for port to be ready
  wait_for_port "${HOST}" "${PORT}" 20
}

stop_carla() {
  local run_dir="$1"
  if [ -n "${CARLA_PID}" ] && kill -0 "${CARLA_PID}" >/dev/null 2>&1; then
    echo "Stopping CARLA (pid=${CARLA_PID})" | tee -a "${run_dir}/carla_stdout.log"
    kill -TERM "${CARLA_PID}" 2>/dev/null || true
    # Wait up to 30s, then force kill
    for i in $(seq 1 30); do
      if kill -0 "${CARLA_PID}" >/dev/null 2>&1; then sleep 1; else break; fi
    done
    if kill -0 "${CARLA_PID}" >/dev/null 2>&1; then
      echo "CARLA still running; sending KILL" | tee -a "${run_dir}/carla_stdout.log"
      kill -KILL "${CARLA_PID}" 2>/dev/null || true
    fi
  fi
  # Ensure port is released
  wait_for_port_close "${HOST}" "${PORT}" 60 || true
  CARLA_PID=""
}

# Ensure we stop CARLA on exit
cleanup() {
  # If a run dir is active, try to stop
  if [ -n "${RUN_DIR:-}" ]; then
    stop_carla "${RUN_DIR}" || true
  fi
}
trap cleanup EXIT INT TERM

# Perform N randomized runs with CARLA restart between runs
for i in $(seq 1 ${N_RUNS}); do
  RUN_DIR="${SAVE_ROOT}/run_${i}"
  CONFIG_DIR="${RUN_DIR}/configs"
  LOG_DIR="${RUN_DIR}/logs"
  mkdir -p "${CONFIG_DIR}" "${LOG_DIR}"

  # Randomize per-run configs using existing Python helpers
  # Export deterministic flags into environment for the helper Python snippet
  export DETERMINISTIC="${DETERMINISTIC}"
  export SEED="${SEED}"
  python - << PY | tee "${RUN_DIR}/randomize_out.json"
import json, random, re, sys, traceback
import os
from pathlib import Path
from scripts.sweep_runner import sample_weather, mutate_routes_xml, mutate_scenario_yaml

try:
  base_routes = Path(r"${ROUTES_XML}").resolve()
  out_routes = Path(r"${CONFIG_DIR}")/"routes.xml"
  out_yaml = Path(r"${CONFIG_DIR}")/"scenario_parameter.yaml"

  # Parse ego speed ranges mapping string like "1:50-80,2:35-55"
  raw_map = r"${EGO_SPEED_RANGE_BY_ID}"
  speed_ranges_by_id = {}
  if raw_map.strip():
    for part in raw_map.split(','):
      part = part.strip()
      if not part:
        continue
      m = re.match(r"^([^:]+):\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)$", part)
      if not m:
        raise ValueError(f"Invalid --ego-speed-range entry: '{part}' (expected id:min-max)")
      vid, vmin, vmax = m.group(1).strip(), float(m.group(2)), float(m.group(3))
      if vmax < vmin:
        vmin, vmax = vmax, vmin
      speed_ranges_by_id[vid] = (vmin, vmax)

  DETERMINISTIC = int(os.environ.get('DETERMINISTIC', '0')) == 1

  # Deterministic mode: always copy the current XML/template verbatim to ensure edits take effect
  if DETERMINISTIC:
    import shutil
    shutil.copyfile(str(base_routes), str(out_routes))
    shutil.copyfile(r"${SCENARIO_TEMPLATE}", str(out_yaml))
    # No random weather or speed injection; use whatever the XML/YAML already contains
    ego_speeds_kmh = None
  else:
    rng = random.Random()

    weather = sample_weather(rng, allow_night=False, force_night=bool(${NIGHT}))

    # Apply weather and optional per-vehicle speed injection
    mutate_routes_xml(base_routes, out_routes, weather, rng, speed_ranges_by_id=speed_ranges_by_id or None)

    # If per-id mapping provided, don't override with YAML constant speeds
    if speed_ranges_by_id:
      ego_speeds_kmh = None
    else:
      ego_speeds_kmh = [rng.uniform(30, 70) for _ in range(int(${EGO_NUM}))]

    # Normal-drive means calm background + FreeRide only
    cfg = mutate_scenario_yaml(Path(r"${SCENARIO_TEMPLATE}"), out_yaml, rng,
                   ego_speed_kmh=ego_speeds_kmh, normal_drive=bool(${NORMAL_DRIVE}))

  print(json.dumps({
    "routes": str(out_routes),
    "scenario_param": str(out_yaml),
    "ego_speeds_kmh": ego_speeds_kmh,
    "ego_speed_ranges_by_id": speed_ranges_by_id
  }, indent=2))
except Exception:
  traceback.print_exc()
  sys.exit(1)
PY

  MUTATED_ROUTES="${CONFIG_DIR}/routes.xml"

  # Start CARLA fresh for this run (do this after configs are created so failures are visible)
  start_carla "${RUN_DIR}"
  MUTATED_YAML="${CONFIG_DIR}/scenario_parameter.yaml"

  # Environment for the run so the agent records under our folder and finds srunner
  export SAVE_PATH="${RUN_DIR}"
  export ROUTES="${MUTATED_ROUTES}"
  export SCENARIO_RUNNER_ROOT="${SRUNNER_ROOT}"
  # Ensure V3X route_evaluation and V2X ScenarioRunner are importable
  export PYTHONPATH="${SCENARIO_ORCHESTRATION_ROOT}:${SKYLINK_ROOT}:${ROUTE_EVALUATION_ROOT}:${SRUNNER_ROOT}:${PYTHONPATH-}"
  # Some evaluator utilities expect these to exist
  export DATA_ROOT="${RUN_DIR}"
  export RESULT_ROOT="${SAVE_ROOT}"

  # Launch the V3X evaluator
  CHECKPOINT="${RUN_DIR}/results.json"
  export CHECKPOINT_ENDPOINT="${CHECKPOINT}"
  set -x

  # Record the exact routes file contents used for this run (debug aid)
  md5sum "${MUTATED_ROUTES}" | tee "${RUN_DIR}/routes.md5"
  head -n 40 "${MUTATED_ROUTES}" > "${RUN_DIR}/routes_head.txt"

  python -m skylink.skylink_v3x \
    --routes "${MUTATED_ROUTES}" \
    --scenarios "${SCENARIOS_JSON}" \
    --scenario_parameter "${MUTATED_YAML}" \
    --checkpoint "${CHECKPOINT}" \
    --ego-num "${EGO_NUM}" \
  $( [ "${RECORD_AIRV2X}" -eq 1 ] && echo --record_airv2x ) \
    --host "${HOST}" \
    --port "${PORT}" \
    --trafficManagerPort "${TM_PORT}" \
    --trafficManagerSeed "2000" \
    --carlaProviderSeed "2000" \
    --timeout 600 \
    --game_timeout 300 \
    | tee "${RUN_DIR}/leaderboard_stdout.log"
  set +x

  # Stop CARLA to avoid crash accumulation and free resources
  stop_carla "${RUN_DIR}"
done

echo "Run(s) complete. Data recorded under: ${SAVE_ROOT}"