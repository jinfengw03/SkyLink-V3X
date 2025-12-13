
#!/usr/bin/env python
# Copyright (c) 2018-2019 Intel Corporation.
# authors: German Ros (german.ros@intel.com), Felipe Codevilla (felipe.alcm@gmail.com)
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
CARLA Challenge Evaluator Routes

Provisional code to evaluate Autonomous Agents for the CARLA Autonomous Driving challenge
"""
from __future__ import print_function

import traceback
import argparse
from argparse import RawTextHelpFormatter
from datetime import datetime
from distutils.version import LooseVersion
import importlib
import os
import sys
import gc
import pkg_resources
import sys
import carla
import copy
import signal
import torch
import time
import json
import yaml
import numpy as np
import random
import shutil

sys.path.append("/home/jinfengwang/Downloads/CARLA_0.9.15/PythonAPI/carla")
sys.path.append("/home/jinfengwang/Downloads/CARLA_0.9.15/PythonAPI/carla/agents")

from srunner.scenariomanager.carla_data_provider import *
from srunner.scenariomanager.timer import GameTime
from srunner.scenariomanager.watchdog import Watchdog
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from route_evaluation.utils.statistics_manager import StatisticsManager
from route_evaluation.route_evaluator.route_evaluator import RouteEvaluator, check_log_file
from omegaconf import OmegaConf


def main():
    description = "CARLA AD Leaderboard Evaluation: evaluate your Agent in CARLA scenarios\n"

    # general parameters
    parser = argparse.ArgumentParser(description=description, formatter_class=RawTextHelpFormatter)
    parser.add_argument('--host', default='localhost',
                        help='IP of the host server (default: localhost)')
    parser.add_argument('--port', default='50010', help='TCP port to listen to (default: 2000)')
    parser.add_argument('--trafficManagerPort', default='50050',
                        help='Port to use for the TrafficManager (default: 8000)')
    parser.add_argument('--trafficManagerSeed', default='1',
                        help='Seed used by the TrafficManager (default: 0)')
    parser.add_argument('--carlaProviderSeed', default='2000',
                        help='Seed used by the CarlaProvider (default: 2000)')
    parser.add_argument('--debug', type=int, help='Run with debug output', default=0)
    parser.add_argument('--record', type=str, default='',
                        help='Use CARLA recording feature to create a recording of the scenario')
    parser.add_argument('--timeout', default="600.0",
                        help='Set the CARLA client timeout value in seconds')
    parser.add_argument('--game_timeout', default=50.0, type=float,
                        help='Set the CARLA client timeout value in seconds')

    # simulation setup
    parser.add_argument('--routes',
                        default='simulation/leaderboard/data/evaluation_routes/demo/town05_short_r2.xml',
                        help='Name of the route to be executed. Point to the route_xml_file to be executed.')
    parser.add_argument('--scenarios',
                        default='simulation/leaderboard/data/scenarios/town05_all_scenarios_2.json',
                        help='Name of the scenario annotation file to be mixed with the route.')
    parser.add_argument('--scenario_parameter', 
                        default='simulation/leaderboard/leaderboard/scenarios/scenario_parameter_demo_0.yaml',
                        help='Defination of the scenario parameters.')
    parser.add_argument('--repetitions',
                        type=int,
                        default=1,
                        help='Number of repetitions per route.')

    # agent-related options
    # parser.add_argument("-a", "--agent", type=str, default='simulation/leaderboard/team_code/pnp_agent_e2e_demo.py', help="Path to Agent's py file to evaluate")
    # parser.add_argument("--agent-config", type=str, default='simulation/leaderboard/team_code/agent_config_e2e/pnp_config_codriving_5_10.yaml', help="Path to Agent's configuration file")

    parser.add_argument("--track", type=str, default='SENSORS', help="Participation track: SENSORS, MAP")
    parser.add_argument('--resume', type=int, default=0, help='Resume execution from last checkpoint?')
    parser.add_argument("--checkpoint", type=str,
                        default='/GPFS/data/gjliu-1/Auto-driving/V2Xverse/out_dir/demo/results.json',
                        help="Path to checkpoint used for saving statistics and resuming")
    parser.add_argument('--ego-num', type=int, default=1, help='The number of ego vehicles')
    parser.add_argument('--skip_existed', type=int, default=0, help='If the result exist, return')
    # crazy level: 0-5, the probability of ignoring front car.
    # crazy proportion: the probability of a car is crazy 
    
    
    parser.add_argument('--record_airv2x', action='store_true')
    

    
    
    arguments = parser.parse_args()
    check_result = False
    
        
    
    ########## Agent Configuration ##########
    default_yaml = config_yaml = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        'config/default.yaml')
    # # set the yaml file for the specific testing scenario
    # config_yaml = os.path.join(os.path.dirname(os.path.realpath(__file__)),
    #                            'skylink_v2x/skylink_configs/%s.yaml' % arguments.test_scenario)
    # load the default yaml file and the scenario yaml file as dictionaries
    default_dict = OmegaConf.load(default_yaml)
    # scene_dict = OmegaConf.load(config_yaml)
    # merge the dictionaries
    # scene_dict = OmegaConf.merge(default_dict, scene_dict)
    # args.scene_dict = scene_dict
    arguments.scene_dict = default_dict
    
    

    if arguments.skip_existed:
        if os.path.exists(os.path.join(os.path.dirname(arguments.checkpoint), "ego_vehicle_{}".format(0), os.path.basename(arguments.checkpoint))):
            image_save_path = os.environ['SAVE_PATH']
            route_list = os.listdir(image_save_path)
            route_list.sort()
            log_dir = route_list[-1]
            log_file_path = "{}/{}/log/log.log".format(image_save_path, log_dir)
            
            for invalid_str in ['Traceback','No space']:
                if check_log_file(log_file_path, invalid_str):
                    check_result = True
                    break

            if not check_log_file(log_file_path, 'RouteCompletionTest'):
                check_result = True

            if check_result:
                print('Invalid results, rerun!')
            else:
                # @TODO(XG): comment out this line.
                # print('Valid results, skip!')
                # return
                pass
        else:
            print('{} do not exists, continue!'.format(os.path.join(os.path.dirname(arguments.checkpoint), "ego_vehicle_{}".format(0), os.path.basename(arguments.checkpoint))))
    if not os.path.exists(os.environ["SAVE_PATH"]):
        os.makedirs(os.environ["SAVE_PATH"])
    if not os.path.exists(os.path.dirname(os.environ["CHECKPOINT_ENDPOINT"])):
        os.makedirs(os.path.dirname(os.environ["CHECKPOINT_ENDPOINT"]))
        
    if not "RESULT_ROOT" in os.environ:
        os.environ["RESULT_ROOT"] = os.environ["DATA_ROOT"]

    statistics_manager_all = []
    for i in range(arguments.ego_num):
        statistics_manager = StatisticsManager(ego_car_id=i)
        statistics_manager_all.append(statistics_manager)

    try:
        route_evaluator = RouteEvaluator(arguments, statistics_manager_all)
        route_evaluator.run(arguments)

    except Exception as e:
        traceback.print_exc()
    finally:
        del route_evaluator


if __name__ == '__main__':
    main()
