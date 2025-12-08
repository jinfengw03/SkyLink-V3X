#!/bin/bash

# $1, route id
# $2, Carla port
# $3, exp_name
# $4, repeat
# $5, agent config
# $6, scenario config

export CARLA_ROOT=/home/jinfengwang/Downloads/CARLA_0.9.15
export ROUTE_EVALUATION_ROOT=skylink/route_evaluation
export SCENARIO_RUNNER_ROOT=skylink/scenario_orchestration/scenario_runner
export DATA_ROOT=external_paths/data_root
export SAVE_DIR=results

export CARLA_SERVER=${CARLA_ROOT}/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:${ROUTE_EVALUATION_ROOT}
# export PYTHONPATH=$PYTHONPATH:${ROUTE_EVALUATION_ROOT}/team_code
export PYTHONPATH=$PYTHONPATH:${SCENARIO_RUNNER_ROOT}

export CHALLENGE_TRACK_CODENAME=SENSORS
export PORT=2000 # IMPORTANT: same as the carla server port
export TM_PORT=`expr $PORT + 5` # port for traffic manager, required when spawning multiple servers/clients
export DEBUG_CHALLENGE=0
export TRAFFIC_SEED=2000
export CARLA_SEED=2000
export REPETITIONS=1 # multiple evaluation runs
export ROUTES=${ROUTE_EVALUATION_ROOT}/routes/town03_scenario_3.xml
# verify the evaluation route, including start point and end point.
export SCENARIOS=${ROUTE_EVALUATION_ROOT}/scenarios/town03_all_scenarios.json
export SCENARIOS_PARAMETER=${ROUTE_EVALUATION_ROOT}/scenarios/scenario_parameter_$6.yaml
export RESULT_ROOT=${SAVE_DIR}/results_driving_${3:-debug}
# export EVAL_SETTING=v2x_final/town03_collab_gpt4_1_mini/r${1:-0}_repeat${4:-0}
export CHECKPOINT_ENDPOINT=${RESULT_ROOT}/${EVAL_SETTING}/results.json
# path to save the result json file
export SAVE_PATH=${RESULT_ROOT}/image/${EVAL_SETTING}
# path to save the images.

# export TEAM_AGENT=skylink_v2x/scenario_manager/leaderboard/team_code/vlm_agent.py
# # V2X agent with BEV input to indicate the drivable area.
# export TEAM_CONFIG=vlmdrive/agent/hypes_yaml/$5.yaml
# # model config file!

export RESUME=0
export EGO_NUM=4
export SKIP_EXISTED=1

# mkdir -p $SAVE_PATH
# mkdir -p ${RESULT_ROOT}/${EVAL_SETTING}

python skylink_v3x.py \
--scenarios=${SCENARIOS}  \
--scenario_parameter=${SCENARIOS_PARAMETER}  \
--routes=${ROUTES} \
--repetitions=${REPETITIONS} \
--track=${CHALLENGE_TRACK_CODENAME} \
--checkpoint=${CHECKPOINT_ENDPOINT} \
--debug=${DEBUG_CHALLENGE} \
--record=${RECORD_PATH} \
--resume=${RESUME} \
--port=${PORT} \
--trafficManagerPort=${TM_PORT} \
--carlaProviderSeed=${CARLA_SEED} \
--trafficManagerSeed=${TRAFFIC_SEED} \
--ego-num=${EGO_NUM} \
--timeout 600 \
--game_timeout 300 \
--skip_existed=${SKIP_EXISTED} \
--record_airv2x
# --agent=${TEAM_AGENT} \
# --agent-config=${TEAM_CONFIG} \
