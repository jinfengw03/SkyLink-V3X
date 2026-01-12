#!/usr/bin/env python

# Copyright (c) 2019 Intel Corporation
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
This module provides Challenge routes as standalone scenarios
"""

from __future__ import print_function

import math
import os
import xml.etree.ElementTree as ET
import numpy.random as random
import torch
import py_trees
import matplotlib.pyplot as plt
import numpy as np
from typing import List
from copy import deepcopy
import carla
import datetime

# === Added for agent managers (vehicle/rsu/drone) ===
from omegaconf import OmegaConf
try:
    import airsim  # optional, only used if available
except Exception:
    airsim = None

from skylink.agents.vehicle_manager import VehicleManager
from skylink.agents.drone_manager import DroneManager
from skylink.agents.rsu_manager import RSUManager
from skylink.agents.passive_vehicle_manager import PassiveVehicleSensorManager
from skylink.communication.communication_manager import CommunicationManager
from skylink.utils.utils import convert_carla_to_airsim

from agents.navigation.local_planner import RoadOption

# pylint: disable=line-too-long
from srunner.scenarioconfigs.scenario_configuration import ScenarioConfiguration, ActorConfigurationData
# pylint: enable=line-too-long
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import Idle, ScenarioTriggerer
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.scenarios.control_loss import ControlLoss
from srunner.scenarios.follow_leading_vehicle import FollowLeadingVehicle
from srunner.scenarios.object_crash_vehicle import DynamicObjectCrossing
from srunner.scenarios.object_crash_intersection import VehicleTurningRoute
from srunner.scenarios.other_leading_vehicle import OtherLeadingVehicle
from srunner.scenarios.maneuver_opposite_direction import ManeuverOppositeDirection
from srunner.scenarios.junction_crossing_route import SignalJunctionCrossingRoute, NoSignalJunctionCrossingRoute

from srunner.scenariomanager.scenarioatomics.atomic_criteria import (CollisionTest,
                                                                     InRouteTest,
                                                                     RouteCompletionTest,
                                                                     OutsideRouteLanesTest,
                                                                     RunningRedLightTest,
                                                                     RunningStopTest,
                                                                     ActorSpeedAboveThresholdTest)
from srunner.tools.scenario_helper import get_location_in_distance_from_wp

from skylink.route_evaluation.utils.route_parser import RouteParser, TRIGGER_THRESHOLD, TRIGGER_ANGLE_THRESHOLD
from skylink.route_evaluation.utils.route_manipulation import interpolate_trajectory
from skylink.route_evaluation.sensors.fixed_sensors import TrafficLightSensor
from srunner.scenarios import ScenarioClassRegistry

from skylink.scenarios_orchestration.airv2x_agent import AirV2XAgent
from skylink.data_collection.data_collector import DataCollector
from skylink.data_collection.data_logger import DataLogger


ROUTESCENARIO = ["RouteScenario"]

SECONDS_GIVEN_PER_METERS = 0.8 # for timeout
INITIAL_SECONDS_DELAY = 8.0

NUMBER_CLASS_TRANSLATION = {
    "Scenario1": ControlLoss,
    "Scenario2": FollowLeadingVehicle,
    "Scenario3": DynamicObjectCrossing,
    "Scenario4": VehicleTurningRoute,
    "Scenario5": OtherLeadingVehicle,
    "Scenario6": ManeuverOppositeDirection,
    "Scenario7": SignalJunctionCrossingRoute,
    "Scenario8": SignalJunctionCrossingRoute,
    "Scenario9": SignalJunctionCrossingRoute,
    "Scenario10": NoSignalJunctionCrossingRoute
}


def oneshot_behavior(name, variable_name, behaviour):
    """
    This is taken from py_trees.idiom.oneshot.
    """
    # Initialize the variables
    blackboard = py_trees.blackboard.Blackboard()
    _ = blackboard.set(variable_name, False)

    # Wait until the scenario has ended
    subtree_root = py_trees.composites.Selector(name=name)
    check_flag = py_trees.blackboard.CheckBlackboardVariable(
        name=variable_name + " Done?",
        variable_name=variable_name,
        expected_value=True,
        clearing_policy=py_trees.common.ClearingPolicy.ON_INITIALISE
    )
    set_flag = py_trees.blackboard.SetBlackboardVariable(
        name="Mark Done",
        variable_name=variable_name,
        variable_value=True
    )
    # If it's a sequence, don't double-nest it in a redundant manner
    if isinstance(behaviour, py_trees.composites.Sequence):
        behaviour.add_child(set_flag)
        sequence = behaviour
    else:
        sequence = py_trees.composites.Sequence(name="OneShot")
        sequence.add_children([behaviour, set_flag])

    subtree_root.add_children([check_flag, sequence])
    return subtree_root


def convert_json_to_transform(actor_dict):
    """
    Convert a JSON string to a CARLA transform
    """
    return carla.Transform(location=carla.Location(x=float(actor_dict['x']), y=float(actor_dict['y']),
                                                   z=float(actor_dict['z'])),
                           rotation=carla.Rotation(roll=0.0, pitch=0.0, yaw=float(actor_dict['yaw'])))

# NOTE（GJH): Select the scenario according to the proportion of each scenario
def selScenario(scenario_config: dict) -> str:
    """
    
    Select a scenario according to the proportion of each scenario

    Args:
        scenario_config: a dict of scenario definition config containing proportion in this Scenario

    Returns:
        selected_scenario: a string of selected scenario

    """
    try:
        scenarios = list(scenario_config.keys())
        scenario_proportion = []
        for scenario_name in scenarios:
            scenario_proportion.append(scenario_config[scenario_name]["proportion"])
        return np.random.choice(scenarios, 1, p=scenario_proportion).tolist()[0]
    except Exception as e:
        print("Select Scenario Error: ", e, "Using the first scenario in the config file.")
        scenarios = list(scenario_config.keys())
        print(scenarios)
        return scenarios[0]


def convert_json_to_actor(actor_dict):
    """
    Convert a JSON string to an ActorConfigurationData dictionary
    """
    node = ET.Element('waypoint')
    node.set('x', actor_dict['x'])
    node.set('y', actor_dict['y'])
    node.set('z', actor_dict['z'])
    node.set('yaw', actor_dict['yaw'])

    return ActorConfigurationData.parse_from_node(node, 'simulation')


def convert_transform_to_location(transform_vec):
    """
    Convert a vector of transforms to a vector of locations
    """
    location_vec = []
    for transform_tuple in transform_vec:
        location_vec.append((transform_tuple[0].location, transform_tuple[1]))

    return location_vec


def compare_scenarios(scenario_choice, existent_scenario):
    """
    Compare function for scenarios based on distance of the scenario start position
    """
    def transform_to_pos_vec(scenario):
        """
        Convert left/right/front to a meaningful CARLA position
        """
        position_vec = [scenario['trigger_position']]
        if scenario['other_actors'] is not None:
            if 'left' in scenario['other_actors']:
                position_vec += scenario['other_actors']['left']
            if 'front' in scenario['other_actors']:
                position_vec += scenario['other_actors']['front']
            if 'right' in scenario['other_actors']:
                position_vec += scenario['other_actors']['right']

        return position_vec

    # put the positions of the scenario choice into a vec of positions to be able to compare

    choice_vec = transform_to_pos_vec(scenario_choice)
    existent_vec = transform_to_pos_vec(existent_scenario)
    for pos_choice in choice_vec:
        for pos_existent in existent_vec:

            dx = float(pos_choice['x']) - float(pos_existent['x'])
            dy = float(pos_choice['y']) - float(pos_existent['y'])
            dz = float(pos_choice['z']) - float(pos_existent['z'])
            dist_position = math.sqrt(dx * dx + dy * dy + dz * dz)
            dyaw = float(pos_choice['yaw']) - float(pos_choice['yaw'])
            dist_angle = math.sqrt(dyaw * dyaw)
            if dist_position < TRIGGER_THRESHOLD and dist_angle < TRIGGER_ANGLE_THRESHOLD:
                return True

    return False


class Scenario(BasicScenario):

    """
    Implementation of a RouteScenario, i.e. a scenario that consists of driving along a pre-defined route,
    along which several smaller scenarios are triggered
    """

    category = "RouteScenario"

    def __init__(self, 
                 world, 
                 config, 
                 debug_mode=0, 
                 criteria_enable=True, 
                 ego_vehicles_num=1,
                 log_dir=None, 
                 scenario_parameter=None, 
                 trigger_distance=10, 
                 self_id=None):
        """
        Setup all relevant parameters and create scenarios along route

        Args:
            world: carla.libcarla.World
            config: srunner.scenarioconfigs.route_scenario_configuration.RouteScenarioConfiguration,
                    route information(name, town, trajectory, weather)
            ego_vehicles_num: int, number of communicating vehicles
            log_dir: str, directory to save log
            scenario information:
                {crazy_level,
                crazy_propotion,
                trigger_distance
                }

        """

        # load or initialize params
        self.config = config
        self.route = None
        self.sampled_scenarios_definitions = None
        self.ego_vehicles_num=ego_vehicles_num
        self.new_config_trajectory=None
        self.crazy_level = 0
        self.crazy_proportion = 0
        self.trigger_distance = trigger_distance
        self.sensor_tf_num = 0
        self.sensor_tf_list = []
        self.log_dir = log_dir
        self.self_id = self_id
        self.debug_mode = debug_mode
        
        self.scenario_parameter = scenario_parameter
        self.background_params = scenario_parameter.get('Background',{})

        self.route_scenario_dic = {}
        # update waypoints and scenarios along the routes
        self._update_route(world, config, debug_mode>0)

        # Parse constant speeds from routes.xml if available so we can honor
        # <vehicle><speed kmh="..."/></vehicle> entries. YAML overrides still
        # take precedence when present.
        try:
            self._load_vehicle_constant_speeds_from_routes()
        except Exception:
            pass

        # set traffic sensors
        for j in range(self.sensor_tf_num):
            tf_sensor=TrafficLightSensor(config.save_path_root,j)
            self.sensor_tf_list.append(tf_sensor)
        self._init_tf_sensors()

    # spawn ego vehicles
        # ego_vehicles = self._update_ego_vehicle(world)
        # update ego_num, for some ego may fail to spawn
        # self.ego_vehicles_num = len(ego_vehicles)

        # === Added: create agent managers (vehicle / rsu / drone) ===
        # try:
        self._init_agent_system(config)
        self.create_agent_managers(config)

        # === New: initialize data collection and logging (only when enabled) ===
        self._record_airv2x = False
        self._log_start_time = None
        self._log_output_root = None
        self._log_frame_start = None
        self._log_first_log_frame = None
        self._log_warmup_frames = 0
        self.data_collector = None
        self.data_logger = None
        self._agent_types = {}

        comm_cfg = getattr(config, "comm_config", {}) if hasattr(config, "comm_config") else {}
        try:
            # DictConfig behaves like dict; ensure standard dict for downstream use
            comm_cfg = OmegaConf.to_container(comm_cfg, resolve=True)
        except Exception:
            pass

        if isinstance(comm_cfg, dict):
            self._record_airv2x = bool(comm_cfg.get("enable_recording", False))
            self._log_warmup_frames = int(comm_cfg.get("log_warmup_frames", 0) or 0)
        else:
            self._record_airv2x = bool(getattr(comm_cfg, "enable_recording", False))
            self._log_warmup_frames = int(getattr(comm_cfg, "log_warmup_frames", 0) or 0)

        if self._log_warmup_frames < 0:
            self._log_warmup_frames = 0

        if self._record_airv2x:
            self.data_collector = DataCollector()
            start_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._log_start_time = start_time

            scenario_config = {
                "name": config.name,
                "town": config.town,
                "ego_vehicles_num": self.ego_vehicles_num,
                "route_index": getattr(config, "index", None),
                "scenario_parameter": self.scenario_parameter,
            }

            raw_logger_cfg = comm_cfg.get("data_logger", {}) if isinstance(comm_cfg, dict) else {}
            try:
                logger_cfg = deepcopy(raw_logger_cfg)
            except Exception:
                logger_cfg = dict(raw_logger_cfg)

            use_save_root = logger_cfg.pop("use_save_path_root", True)
            subdir = logger_cfg.pop("subdir", "") or ""
            data_path = logger_cfg.get("data_path")
            save_path_root = getattr(config, "save_path_root", None)

            if use_save_root and save_path_root:
                data_path = os.path.join(save_path_root, subdir) if subdir else save_path_root
            elif not data_path:
                data_path = os.path.join(os.getcwd(), "dataset")

            self._log_output_root = data_path
            logger_cfg["data_path"] = data_path

            self.data_logger = DataLogger(logger_cfg, scenario_config, start_time)

            # Register all existing agent managers for logging
            for agent_key, agent_manager in getattr(self, "agent_dict", {}).items():
                self._register_agent_for_logging(agent_key, agent_manager)
        # except Exception as e:
        #     print("create_agent_managers failed:", e)

        # (moved) Spawn static parked vehicles after BaseScenario init (self.other_actors exists)
        
        if self.scenario_parameter is not None:
            self.list_scenarios = self._build_scenario_parameter_instances(world,
                                                             self.ego_vehicles,
                                                             self.sampled_scenarios_definitions,
                                                             scenarios_per_tick=10,
                                                             timeout=self.timeout,
                                                             debug_mode=debug_mode>1,
                                                             scenario_parameter=self.scenario_parameter)
        else:
            self.list_scenarios = self._build_scenario_instances(world,
                                                                self.ego_vehicles,
                                                                self.sampled_scenarios_definitions,
                                                                scenarios_per_tick=10,
                                                                timeout=self.timeout,
                                                                debug_mode=debug_mode>1)
            
        super(Scenario, self).__init__(name=config.name,
                                        ego_vehicles=self.ego_vehicles,
                                        config=config,
                                        world=world,
                                        debug_mode=debug_mode>1,
                                        terminate_on_failure=False,
                                        criteria_enable=criteria_enable)
        # After base scenario init, self.other_actors exists; now spawn any parked vehicles
        try:
            # Parked items provided via vehicle list (speed 0 or parked=true)
            self._spawn_parked_from_vehicle_list()
        except Exception as e:
            print(f"[RouteScenarioLeaderboard] Parked-from-vehicle-list spawn failed: {e}")
        try:
            # Backward compatible: explicit <static_vehicles> block
            self._spawn_static_vehicles(config)
        except Exception as e:
            print(f"[RouteScenarioLeaderboard] Static vehicle spawn failed: {e}")
        print('route_scenarios:',self.route_scenario_dic)

    def _get_multi_tf(self, trajectory, tf_num=1) -> List:
        """
        calculate the closest tfs and return them
        """
        decay_factor=0.5
        tf_list = []
        world = CarlaDataProvider.get_world()
        # lights_list is a list of all tfs
        lights_list = world.get_actors().filter("*traffic_light*")
        tf_tensor = torch.tensor([[light.get_transform().location.x,
                       light.get_transform().location.y,
                       light.get_transform().location.z 
                    ] for light in lights_list],dtype=float)
        # Find top k closest tfs
        dist_tensor=torch.zeros(tf_tensor.shape[0],dtype=float)
        for waypoint in trajectory[0]:
            waypoint_tensor=torch.tensor([waypoint.x,waypoint.y,waypoint.z] 
                                ,dtype=float).reshape(1,3).repeat(tf_tensor.shape[0],1)
            dist_tensor += ((tf_tensor-waypoint_tensor)**2).sum(dim=1,keepdim=False)*decay_factor
            decay_factor = decay_factor ** 2
        # get the idx of top k closest tfs
        _,idx=dist_tensor.topk(tf_num,
                                    largest=False,
                                    sorted=False)
        [tf_list.append(lights_list[idx[j].item()]) for j in range(tf_num)]
        return tf_list

    def _init_tf_sensors(self) -> None:
        """
        This function is to find the proper tf and set up sensors on it.
        """
        tf_list = self._get_multi_tf(self.get_new_config_trajectory().copy(), 
                                          tf_num=self.sensor_tf_num)
        for j in range(self.sensor_tf_num):
            self.sensor_tf_list[j].setup_sensors(tf_list[j])
        return

    def get_sensor_tf(self) -> List:
        return self.sensor_tf_list

    def _spawn_static_vehicles(self, config):
        """
        Spawn statically parked vehicles defined in the route xml and register them into self.other_actors.
        Expected config.static_vehicle_spawns: List[{'loc': carla.Location, 'yaw': float, 'name': str}]
        """
        static_spawns = getattr(config, 'static_vehicle_spawns', None)
        if not static_spawns:
            return

        world = CarlaDataProvider.get_world()
        bp_lib = world.get_blueprint_library()
        # A small pool of common 4-wheeled vehicles; fallback if a specific blueprint is not requested
        candidate_ids = [
            'vehicle.tesla.model3',
            'vehicle.audi.tt',
            'vehicle.nissan.patrol',
            'vehicle.mini.cooperst',
            'vehicle.bmw.grandtourer',
        ]

        map_api = CarlaDataProvider.get_map()

        def snap_to_road(loc: carla.Location) -> carla.Location:
            try:
                wp = map_api.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Any)
                if wp is not None:
                    snapped = carla.Location(loc.x, loc.y, wp.transform.location.z + 0.02)
                    return snapped
            except Exception:
                pass
            return loc

        spawned = []
        for spec in static_spawns:
            loc: carla.Location = deepcopy(spec['loc']) if isinstance(spec['loc'], carla.Location) else carla.Location(x=float(spec['loc'].x), y=float(spec['loc'].y), z=float(spec['loc'].z))
            yaw: float = float(spec.get('yaw', 0.0))
            name: str = spec.get('name', 'static_vehicle')

            # Align z to road surface slightly above to avoid interpenetration
            loc = snap_to_road(loc)
            tf = carla.Transform(location=loc, rotation=carla.Rotation(yaw=yaw))

            # Pick a blueprint; prefer four-wheeler vehicles
            bp = None
            for bp_id in candidate_ids:
                try:
                    bp = bp_lib.find(bp_id)
                    if bp is not None:
                        break
                except Exception:
                    bp = None
            if bp is None:
                # Last resort: any vehicle
                try:
                    bp = random.choice(bp_lib.filter('vehicle.*'))
                except Exception:
                    bp = None
            if bp is None:
                print(f"[RouteScenarioLeaderboard] Skip static '{name}': no valid vehicle blueprint found")
                continue

            # Set role name for easier filtering; keep color default unless specified by bp
            try:
                bp.set_attribute('role_name', 'static')
            except Exception:
                pass

            actor = world.try_spawn_actor(bp, tf)
            if actor is None:
                # Nudge z upwards slightly and retry once to avoid ground collision
                tf_retry = carla.Transform(location=carla.Location(x=tf.location.x, y=tf.location.y, z=tf.location.z + 0.25), rotation=tf.rotation)
                actor = world.try_spawn_actor(bp, tf_retry)

            if actor is None:
                print(f"[RouteScenarioLeaderboard] WARNING: static vehicle '{name}' spawn failed at ({loc.x:.2f},{loc.y:.2f},{loc.z:.2f})")
                continue

            # Park the vehicle: no autopilot, engage brake/handbrake
            try:
                if hasattr(actor, 'set_autopilot'):
                    actor.set_autopilot(False)
                if hasattr(actor, 'set_simulate_physics'):
                    actor.set_simulate_physics(True)
                if hasattr(carla, 'VehicleControl'):
                    actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
            except Exception:
                pass

            try:
                actor.attributes['role_name'] = 'static'
            except Exception:
                pass

            self.other_actors.append(actor)
            spawned.append(actor)
            print(f"[RouteScenarioLeaderboard] Spawned static vehicle '{name}' @ ({actor.get_location().x:.2f},{actor.get_location().y:.2f},{actor.get_location().z:.2f}), yaw={yaw:.1f}")

        if spawned:
            # Optional: small world tick to settle physics
            try:
                world.tick()
            except Exception:
                pass

    def _spawn_parked_from_vehicle_list(self):
        """
        Spawn parked vehicles that were defined inside the <vehicles> list with
        speed=0 or parked=true. Their first waypoint was extracted and converted
        to a Transform in _update_route().
        """
        parked_tfs = getattr(self, '_parked_from_vehicle_list', None)
        if not parked_tfs:
            return

        world = CarlaDataProvider.get_world()
        bp_lib = world.get_blueprint_library()
        candidate_ids = [
            'vehicle.tesla.model3',
            'vehicle.audi.tt',
            'vehicle.nissan.patrol',
            'vehicle.mini.cooperst',
            'vehicle.bmw.grandtourer',
        ]

        spawned = []
        for k, tf in enumerate(parked_tfs):
            # pick a blueprint
            bp = None
            # use configured blueprint if present
            veh_bp_list = getattr(self.config, 'vehicle_blueprints', None)
            orig_idx = None
            try:
                if isinstance(self._parked_index_list, list) and k < len(self._parked_index_list):
                    orig_idx = self._parked_index_list[k]
            except Exception:
                orig_idx = None
            chosen_bp_id = None
            if orig_idx is not None and isinstance(veh_bp_list, list) and orig_idx < len(veh_bp_list):
                chosen_bp_id = veh_bp_list[orig_idx]
            if chosen_bp_id:
                try:
                    bp = bp_lib.find(chosen_bp_id)
                except Exception:
                    bp = None
            # fallback to defaults if not provided or invalid
            for bp_id in (candidate_ids if bp is None else []):
                try:
                    bp = bp_lib.find(bp_id)
                    if bp is not None:
                        break
                except Exception:
                    bp = None
            if bp is None:
                try:
                    bp = random.choice(bp_lib.filter('vehicle.*'))
                except Exception:
                    bp = None
            if bp is None:
                print("[RouteScenarioLeaderboard] Skip parked-from-vehicles: no blueprint found")
                continue
            try:
                bp.set_attribute('role_name', 'static')
            except Exception:
                pass

            actor = world.try_spawn_actor(bp, tf)
            if actor is None:
                tf_retry = carla.Transform(location=carla.Location(x=tf.location.x, y=tf.location.y, z=tf.location.z + 0.25), rotation=tf.rotation)
                actor = world.try_spawn_actor(bp, tf_retry)
            if actor is None:
                print(f"[RouteScenarioLeaderboard] WARNING: parked vehicle spawn failed at ({tf.location.x:.2f},{tf.location.y:.2f},{tf.location.z:.2f})")
                continue

            try:
                if hasattr(actor, 'set_autopilot'):
                    actor.set_autopilot(False)
                if hasattr(actor, 'set_simulate_physics'):
                    actor.set_simulate_physics(True)
                if hasattr(carla, 'VehicleControl'):
                    actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
            except Exception:
                pass

            # optional color
            try:
                veh_color_list = getattr(self.config, 'vehicle_colors', None)
                color_val = None
                if orig_idx is not None and isinstance(veh_color_list, list) and orig_idx < len(veh_color_list):
                    color_val = veh_color_list[orig_idx]
                if color_val and hasattr(actor, 'attributes') and actor.attributes.get('color', None) is not None:
                    actor.set_attribute('color', str(color_val))
            except Exception:
                pass

            self.other_actors.append(actor)
            spawned.append(actor)

        if spawned:
            try:
                world.tick()
            except Exception:
                pass

    def _cal_multi_routes(self, world: carla.libcarla.World, config) -> List:
        """
        Given the waypoints of one route as anchors, computes waypoints that those ego vehicles will pass by around those anchors.
        Args:
            world: Carla world
            config:
                config.trajectory: list of carla.libcarla.Location, sparse waypoints list
        Returns:
            trajectory: trajectory[i] represents waypoints of the ith ego vehicle, trajectory[i] is list of carla.libcarla.Location
        
        Given config.trajectory[A(start point), B, C, ..., L(end point)]
        ego 0, ego 1, ego 2 will reach B, C, ..., L individually, but start at different location around A, like
        ////////////////////////////
        //      |       ||[ego 1]|        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |[ego 3]||[ego 0]|        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||       |        //
        //      |       ||[ego 2]|        //
        //      |       ||       |        //
            

        """
        trajectory=[]
        distance_gap_straight = 12
        distance_gap_left = 0
        distance_gap_right = 0
        distance_gap_rear = 0

        # trajectory's element is a list of waypoint, a carla.Location object
        trajectory.append(config.trajectory) 
        # initialize trajectory
        trajectory.extend([[] for _ in range(1,self.ego_vehicles_num)])

        # spawn_points is a list of carla.Transform
        spawn_points=world.get_map().get_spawn_points()
        spawn_tensor=torch.tensor([[spawn_point.location.x,
                       spawn_point.location.y,
                       spawn_point.location.z 
                    ] for spawn_point in spawn_points],dtype=float)

        # calculate waypoints via knn
        for point, waypoint in enumerate(trajectory[0]):
            waypoint_tensor=torch.tensor([waypoint.x,waypoint.y,waypoint.z] 
                                ,dtype=float).reshape(1,3).repeat(spawn_tensor.shape[0],1)
            dist_tensor=((spawn_tensor-waypoint_tensor)**2).sum(dim=1,keepdim=False)
            val,idx=dist_tensor.topk(7*self.ego_vehicles_num,
                                        largest=False,
                                        sorted=True
                                        )
            curk=0
            travel_distance_start = 12
            travel_distance_start_pre = 0
            travel_distance_start_rear = 12
            travel_distance_start_rear_pre = 0
            travel_distance_start_right = 10
            travel_distance_start_right_pre = 0
            travel_distance_start_left = 10
            travel_distance_start_left_pre = 0
            waypoint_start = None
            for k in range(1,self.ego_vehicles_num):
                if point == 0:
                    # curk+=1
                    for _ in range(curk, len(val)):
                        waypoint_carla = CarlaDataProvider.get_map().get_waypoint(waypoint)
                        location, travel_distance_start = get_location_in_distance_from_wp(waypoint_carla, travel_distance_start, direction='foward')
                        if abs(travel_distance_start_pre - travel_distance_start)<5.0:
                            waypoint_start_right = waypoint_carla.get_right_lane()
                            if waypoint_start_right:
                                location_right, travel_distance_start_right = get_location_in_distance_from_wp(waypoint_start_right, travel_distance_start_right, direction='foward')
                            
                            waypoint_start_left = waypoint_carla.get_left_lane()
                            if waypoint_start_left:
                                location_left, travel_distance_start_left = get_location_in_distance_from_wp(waypoint_start_left, travel_distance_start_left, direction='rear')
                            
                            location_rear, travel_distance_start_rear = get_location_in_distance_from_wp(waypoint_carla, travel_distance_start_rear, direction='rear')

                            if abs(travel_distance_start_right-travel_distance_start_right_pre)>7.0 \
                                and (not(waypoint_start_right is None or waypoint_start_right.lane_type == carla.LaneType.Sidewalk\
                                    or waypoint_start_right.lane_type == carla.LaneType.Shoulder)):
                                trajectory[k].append(location_right)
                                print("ego{} located at right".format(k))
                                travel_distance_start_right_pre = travel_distance_start_right
                                travel_distance_start_right += distance_gap_right
                                break

                            elif abs(travel_distance_start_rear-travel_distance_start_rear_pre)>8.0:
                                trajectory[k].append(location_rear)
                                print("ego{} located at rear".format(k))
                                travel_distance_start_rear_pre = travel_distance_start_rear
                                travel_distance_start_rear += distance_gap_rear
                                break                                    
                            elif abs(travel_distance_start_left-travel_distance_start_left_pre)>3.0 \
                                and (not(waypoint_start_left is None or waypoint_start_left.lane_type == carla.LaneType.Sidewalk\
                                    or waypoint_start_left.lane_type == carla.LaneType.Shoulder)):                         
                                trajectory[k].append(location_left)
                                print("ego{} located at left".format(k))
                                travel_distance_start_left_pre = travel_distance_start_left
                                travel_distance_start_left += distance_gap_left
                                break
                            else :
                                while min([spawn_points[idx[curk]].location.distance(trajectory[kk-1][0]) for kk in range(1,k+1)]) <20 and curk<len(idx)-2:
                                        curk += 1
                                trajectory[k].append(spawn_points[idx[curk]].location)
                                curk = (curk + 1)%len(idx)
                                print("ego{} located at the closest spawn point".format(k))
                                break
                        else:
                            trajectory[k].append(location)
                            print("ego{} located at forward".format(k))
                            travel_distance_start_pre = travel_distance_start 
                            travel_distance_start  += distance_gap_straight
                            break 
                else:
                    if val[curk]>5.0:
                        trajectory[k].append(waypoint)
                    else:
                        trajectory[k].append(spawn_points[idx[curk]].location)
                        curk = (curk + 1)%len(idx)
        self.new_config_trajectory=trajectory.copy()
        return trajectory

    def _cal_multi_routes_for_parallel_driving(self, world, config):
        """
        Make cars drive in parallel from the start
        """
        trajectory=[]
        # trajectory's element is a list of waypoint, a carla.Location object
        trajectory.append(config.trajectory) 
        # initialize trajectory
        trajectory.extend([[] for _ in range(1,self.ego_vehicles_num)])

        # spawn_points is a list of carla.Transform
        spawn_points=world.get_map().get_spawn_points()
        spawn_tensor=torch.tensor([[spawn_point.location.x,
                       spawn_point.location.y,
                       spawn_point.location.z 
                    ] for spawn_point in spawn_points],dtype=float)

        # calculate waypoints via knn
        for point, waypoint in enumerate(trajectory[0]):
            waypoint_tensor=torch.tensor([waypoint.x,waypoint.y,waypoint.z] 
                                ,dtype=float).reshape(1,3).repeat(spawn_tensor.shape[0],1)
            dist_tensor=((spawn_tensor-waypoint_tensor)**2).sum(dim=1,keepdim=False)
            val,idx=dist_tensor.topk(7*self.ego_vehicles_num,
                                        largest=False,
                                        sorted=True
                                        )
            curk=0

            waypoint_carla = CarlaDataProvider.get_map().get_waypoint(waypoint)
            waypoint_start_right = waypoint_carla.get_right_lane()

            # record lane in this row
            lane_list = []
            lane_list.append(waypoint)
            max_lane_num = 20
            # record lane on the right
            for lane in range(max_lane_num):
                waypoint_lane_changed = waypoint_carla.get_right_lane()
                if waypoint_lane_changed.lane_type == carla.LaneType.Driving:
                    lane_list.insert(0,waypoint_lane_changed)
                else:
                    break
            # record lane on the left
            for lane in range(max_lane_num):
                waypoint_lane_changed = waypoint_carla.get_left_lane()
                if waypoint_lane_changed.lane_type == carla.LaneType.Driving:
                    lane_list.append(waypoint_lane_changed)
                else:
                    break

            print('initial lane num:', len(lane_list))


            for k in range(1,self.ego_vehicles_num):
                if point == 0:
                    trajectory[k].append(lane_list[k].transform.location)

                else:
                    if val[curk]>5.0:
                        trajectory[k].append(waypoint)
                    else:
                        # _route_distance += travel_distance_route
                        # location, travel_distance_route = get_location_in_distance_from_wp(waypoint_carla, _start_distance)
                        trajectory[k].append(spawn_points[idx[curk]].location)
                        curk = (curk + 1)%len(idx)
        # route = open("route.txt",'w')
        # route.write(str(trajectory))
        self.new_config_trajectory=trajectory.copy()
        return trajectory

    def _cal_multi_routes_smooth(self, world: carla.libcarla.World, config) -> List:
        """
        Generate per-ego trajectories that stay on-road, keep lane continuity, and avoid
        spawn-point fallbacks. Each ego is bound to a lane at the start; subsequent
        points advance along that lane by the same arc-length increments as the base
        route (trajectory[0]).

        Key properties:
        - No spawn-point usage after initialization.
        - Per-ego lane continuity (each ego progresses along its assigned lane).
        - Stepwise forward propagation with small steps to cap local curvature.
        - Gentle near-turn handling by reducing step size on large heading changes.

        Returns:
            trajectory: list where trajectory[i] is a list of carla.Location for ego i.
        """
        # base anchor route (sparse waypoints as carla.Location)
        trajectory  = []
        trajectory.append(config.trajectory)
        trajectory.extend([[] for _ in range(1, self.ego_vehicles_num)])

        # Parameters (tunable, kept local to avoid changing global behavior)
        max_heading_deg = 40.0   # clamp local heading change (between consecutive points)
        max_step_m = 2.0         # forward marching step in meters
        min_step_m = 0.5         # minimum marching step when curvature is high
        rear_stagger_m = 10.0    # longitudinal stagger when lanes are fewer than egos

        m = CarlaDataProvider.get_map()

        # Helper: collect a row of drivable lanes at a given base waypoint
        def collect_lane_row(wp_base: carla.Waypoint, max_hops: int = 20) -> List[carla.Waypoint]:
            row: List[carla.Waypoint] = [wp_base]
            # go rightwards to lane 0-side
            wp = wp_base
            for _ in range(max_hops):
                nxt = wp.get_right_lane() if wp is not None else None
                if nxt and nxt.lane_type == carla.LaneType.Driving:
                    row.insert(0, nxt)
                    wp = nxt
                else:
                    break
            # go leftwards
            wp = wp_base
            for _ in range(max_hops):
                nxt = wp.get_left_lane() if wp is not None else None
                if nxt and nxt.lane_type == carla.LaneType.Driving:
                    row.append(nxt)
                    wp = nxt
                else:
                    break
            return row

        # Helper: forward-march along the lane of a waypoint by distance ds (possibly in substeps)
        def advance_along_lane(wp_curr: carla.Waypoint, ds: float,
                               prev_loc):
            # march in small steps; adapt step size on sharp heading changes
            remaining = max(ds, 0.0)
            step = min(max_step_m, max(ds, min_step_m))
            last_loc = wp_curr.transform.location

            def heading(loc_a: carla.Location, loc_b: carla.Location) -> float:
                # returns heading (deg) from a->b
                dx, dy = float(loc_b.x - loc_a.x), float(loc_b.y - loc_a.y)
                return math.degrees(math.atan2(dy, dx))

            while remaining > 1e-3:
                # advance `step` meters forward along current lane
                next_loc, _ = get_location_in_distance_from_wp(wp_curr, step, direction='foward')
                wp_next = m.get_waypoint(next_loc)
                if wp_next is None:
                    # if map returns None (edge cases), break to keep continuity
                    break

                # adapt step if heading change is too large relative to previous anchor
                ref_prev = prev_loc if prev_loc is not None else last_loc
                hd_prev = heading(ref_prev, last_loc)
                hd_next = heading(last_loc, next_loc)
                d_hd = abs((hd_next - hd_prev + 180.0) % 360.0 - 180.0)
                if d_hd > max_heading_deg and step > min_step_m + 1e-6:
                    step = max(min_step_m, step * 0.5)
                    continue  # recompute with smaller step

                # accept this step
                wp_curr = wp_next
                last_loc = next_loc
                remaining -= step

            return wp_curr, last_loc

        # Initialize per-ego lane handles at point 0
        base_wp0 = m.get_waypoint(trajectory[0][0])
        lane_row = collect_lane_row(base_wp0)

        # current lane waypoint handle per ego (for marching)
        ego_wp: List[carla.Waypoint] = [None] * self.ego_vehicles_num  # type: ignore

        # ego 0 keeps the provided base anchor list as-is
        # For other egos, choose lane or stagger behind if not enough lanes
        for k in range(1, self.ego_vehicles_num):
            if k < len(lane_row):
                start_wp = lane_row[k]
                start_loc = start_wp.transform.location
            else:
                # fall back: use the last available lane, stagger to the rear by k*rear_stagger_m
                start_wp = lane_row[-1]
                start_loc, _ = get_location_in_distance_from_wp(start_wp, float(k) * rear_stagger_m, direction='rear')
            ego_wp[k] = m.get_waypoint(start_loc)
            trajectory[k].append(start_loc)

        # March along base anchors for points >= 1
        for point in range(1, len(trajectory[0])):
            base_prev = trajectory[0][point - 1]
            base_curr = trajectory[0][point]
            ds = float(base_curr.distance(base_prev))
            ds = max(ds, min_step_m)  # ensure positive progress

            for k in range(1, self.ego_vehicles_num):
                if ego_wp[k] is None:
                    # shouldn't happen, but keep safe
                    ego_wp[k] = m.get_waypoint(trajectory[k][-1])
                prev_loc_k = trajectory[k][-1] if len(trajectory[k]) > 0 else None
                ego_wp[k], loc_k = advance_along_lane(ego_wp[k], ds, prev_loc_k)
                trajectory[k].append(loc_k)

        # store for external uses (e.g., sensors init)
        self.new_config_trajectory = trajectory.copy()
        return trajectory

    def get_new_config_trajectory(self):
        return self.new_config_trajectory

    def _load_vehicle_constant_speeds_from_routes(self):
        """Populate config.vehicle_constant_speeds_kmh from the current ROUTES file.

        We parse the active routes XML (ROUTES env set by runner) and collect
        <vehicle id="X"><speed kmh="V"/></vehicle> entries in declaration order.
        These are stored as a list aligned to the vehicle order produced by
        the RouteParser (active vehicles first; parked vehicles are skipped
        downstream via _vehicle_active_index_map).
        """
        routes_path = os.environ.get("ROUTES", None)
        if not routes_path or not os.path.exists(routes_path):
            return

        import xml.etree.ElementTree as ET
        tree = ET.parse(routes_path)
        root = tree.getroot()
        speeds = []
        # assume single <route> for our runs
        route = next(iter(root.findall('route')), None)
        if route is None:
            return
        vehicles_container = route.find('vehicles')
        vehicle_elems = list(vehicles_container.findall('vehicle')) if vehicles_container is not None else list(route.findall('vehicle'))
        for veh in vehicle_elems:
            speed_node = veh.find('speed')
            kmh = None
            if speed_node is not None:
                kmh = speed_node.attrib.get('kmh')
            if kmh is None:
                speeds.append(None)
                continue
            try:
                speeds.append(float(kmh))
            except Exception:
                speeds.append(None)

        # Attach to config so downstream lookup can use it
        if len(speeds) > 0:
            try:
                self.config.vehicle_constant_speeds_kmh = speeds
            except Exception:
                # config may be frozen (OmegaConf); fallback to attribute set
                setattr(self.config, 'vehicle_constant_speeds_kmh', speeds)

    def draw_route(self):
        """
        draw waypoints coordinates from self.route
        """
        fig = plt.figure(dpi=400)
        colors = ['tab:red','tab:blue','tab:orange', 'tab:purple','tab:green']
        center_x = self.route[0][0][0].location.x
        center_y = self.route[0][0][0].location.y
        for i in range(len(self.route)):
            for j in range(len(self.route[i])):
                point_x = self.route[i][j][0].location.x - center_x + 1*i
                point_y = self.route[i][j][0].location.y - center_y + 1*i
                if j==0:
                    plt.scatter(point_x, point_y, s=50, c=colors[i], label='ego{}'.format(i))
                    plt.text(point_x+0.1, point_y+0.1, 'ego{} start'.format(i))
                elif j==(len(self.route[i])-1):
                    plt.scatter(point_x, point_y, s=50, c=colors[i])
                    plt.text(point_x+0.1, point_y+2*(i+1), 'ego{} end'.format(i))
                else:
                    plt.scatter(point_x, point_y, s=20, c=colors[i])
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(self.log_dir,'point_coordinates.png'))
        plt.close()

    def _update_route(self, world, config, debug_mode):
        """
        Update the input route, i.e. refine waypoint list, and extract possible scenario locations

        Parameters:
            world: CARLA world
            config: Scenario configuration (RouteConfiguration)
        Main target variable:
            self.route: trajectory plan to reach for each ego vehicle
            self.sampled_scenarios_definitions: scenarios will be triggered on each ego vehicle's route
        """

        # Transform the scenario file into a dictionary, defines possible trigger position for each type of scenario 
        world_annotations = RouteParser.parse_annotations_file(config.scenario_file)

        # generate trajectory for ego-vehicles
        # If explicit multiple vehicle trajectories are provided by the route file,
        # honor them verbatim. Otherwise, derive multiple routes from the base.
        if hasattr(config, 'vehicle_trajectories') and isinstance(config.vehicle_trajectories, list) and len(config.vehicle_trajectories) > 0:
            # vehicle_trajectories is a list[List[carla.Location]]
            # If vehicle_parked_flags present, split into active vs parked
            parked_flags = getattr(config, 'vehicle_parked_flags', [False] * len(config.vehicle_trajectories))
            parked_flags = list(parked_flags) if isinstance(parked_flags, (list, tuple)) else [False] * len(config.vehicle_trajectories)

            active_traj = []
            active_index_map = []  # mapping active order -> original index
            parked_tr = []  # store first waypoint (as Transform later)
            parked_indices = []  # original indices of parked vehicles
            self._parked_from_vehicle_list = []  # as transforms

            for idx, traj in enumerate(config.vehicle_trajectories):
                if idx < len(parked_flags) and parked_flags[idx]:
                    # Keep the parked vehicle's first pose for later spawning as static
                    if traj and len(traj) > 0:
                        parked_tr.append(traj[0])
                        parked_indices.append(idx)
                else:
                    active_traj.append(traj)
                    active_index_map.append(idx)

            # Convert parked first locations to lane-aligned transforms once the map is available
            m = CarlaDataProvider.get_map()
            self._parked_from_vehicle_list = []
            self._parked_index_list = parked_indices
            for loc in parked_tr:
                try:
                    wp = m.get_waypoint(loc)
                    if wp is not None:
                        tf = carla.Transform(wp.transform.location + carla.Location(z=0.02), carla.Rotation(yaw=wp.transform.rotation.yaw))
                    else:
                        tf = carla.Transform(loc + carla.Location(z=0.02), carla.Rotation(yaw=0.0))
                    self._parked_from_vehicle_list.append(tf)
                except Exception:
                    self._parked_from_vehicle_list.append(carla.Transform(loc + carla.Location(z=0.02), carla.Rotation(yaw=0.0)))

            # If all vehicles were parked, keep one dummy active to avoid empty route errors
            trajectory = active_traj if len(active_traj) > 0 else [config.vehicle_trajectories[0]]

            # Save index map so we can align speed arrays later
            self._vehicle_active_index_map = active_index_map
            # Update ego vehicles num to match the provided active trajectories if needed
            self.ego_vehicles_num = len(trajectory)
            # Preserve new_config_trajectory for downstream users (e.g., TF sensors)
            self.new_config_trajectory = trajectory.copy()
        else:
            # trajectory's element is a list of waypoint(carla.Location object)
            trajectory = self._cal_multi_routes(world, config)
        gps_route=[]
        route=[]
        potential_scenarios_definitions=[]

        # prepare route's trajectory (interpolate and add the GPS route)
        for i, tr in enumerate(trajectory):
            # tr is a list of waypoint, each a carla.Location object
            gps, r = interpolate_trajectory(tr)
            gps_route.append(gps)
            route.append(r)
            print('load scenarios for ego{}'.format(i))
            potential_scenarios_definition, _ = RouteParser.scan_route_for_scenarios(
                config.town, r, world_annotations)
            potential_scenarios_definitions.append(potential_scenarios_definition)
        # print(potential_scenarios_definitions)
        # self.route is a list of ego_vehicles' routes
        self.route = route
        self.gps_route = gps_route
        if self.log_dir is not None:
            # plot waypoints coordinates
            self.draw_route()
        CarlaDataProvider.set_ego_vehicle_route([convert_transform_to_location(self.route[j]) for j in range(self.ego_vehicles_num)])
        # config.agent.set_global_plan(gps_route, self.route)

        # Sample the scenarios to be used for this route instance. A list for ego_vehicles.
        self.sampled_scenarios_definitions = [self._scenario_sampling(potential_scenarios_definition) 
                                                for potential_scenarios_definition in potential_scenarios_definitions]
        # Optionally restrict scenarios to a single ego to avoid multiplying actors
        self._restrict_scenarios_to_self()
        
        
    def _restrict_scenarios_to_self(self):
        """
        If `self.self_id` is set, keep scenarios only for that ego and disable
        scenarios for all other egos. This prevents per-ego duplication of scenario
        actors when increasing `ego_vehicles_num`.
        """
        # Timeout of each ego_vehicle in scenario in seconds
        self.timeout = self._estimate_route_timeout()
        
        if self.self_id is None:
            return
        # Ensure we keep the list shape (one list per ego), but clear others
        for j in range(len(self.sampled_scenarios_definitions)):
            if j != self.self_id:
                self.sampled_scenarios_definitions[j] = []

        # Print route in debug mode
        if self.debug_mode:
            world_dbg = CarlaDataProvider.get_world()
            [self._draw_waypoints(world_dbg, self.route[j], vertical_shift=1.0, persistency=50000.0) for j in range(self.ego_vehicles_num)]

    def _update_ego_vehicle(self, world) -> List:
        """
        Set/Update the start position of the ego_vehicles with robust spawning.
        Tries multiple candidate transforms along the lane if the first spawn fails,
        and sanitizes rotations to avoid pitch=360 issues.
        Returns:
            ego_vehicles (list): list of ego_vehicles.
        """
        def _sanitize_rotation(rot: carla.Rotation) -> carla.Rotation:
            # Wrap yaw to [-180, 180], zero-out pitch/roll to avoid invalid 360 values
            yaw = ((rot.yaw + 180.0) % 360.0) - 180.0
            return carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)

        def _candidate_transforms_from_route_start(start_tf: carla.Transform, max_ahead: float = 12.0,
                                                   step: float = 2.0) -> List[carla.Transform]:
            """Generate a list of candidate transforms along the lane from the route start."""
            m = CarlaDataProvider.get_map()
            start_wp = m.get_waypoint(start_tf.location)
            if start_wp is None:
                # fallback: use the incoming transform but sanitize rotation
                return [carla.Transform(start_tf.location + carla.Location(z=0.5), _sanitize_rotation(start_tf.rotation))]

            # base transform
            tf0 = carla.Transform(start_wp.transform.location + carla.Location(z=0.5),
                                  _sanitize_rotation(start_wp.transform.rotation))
            candidates = [tf0]

            # march forward to find free space
            ahead = step
            while ahead <= max_ahead + 1e-3:
                loc_next, _ = get_location_in_distance_from_wp(start_wp, ahead, direction='foward')
                wp_next = m.get_waypoint(loc_next)
                if wp_next is not None:
                    candidates.append(carla.Transform(wp_next.transform.location + carla.Location(z=0.5),
                                                      _sanitize_rotation(wp_next.transform.rotation)))
                ahead += step

            # try a small rear offset as a last resort
            loc_prev, _ = get_location_in_distance_from_wp(start_wp, step, direction='rear')
            wp_prev = m.get_waypoint(loc_prev)
            if wp_prev is not None:
                candidates.append(carla.Transform(wp_prev.transform.location + carla.Location(z=0.7),
                                                  _sanitize_rotation(wp_prev.transform.rotation)))
            return candidates

        ego_vehicles = []
        m = CarlaDataProvider.get_map()
        for j in range(self.ego_vehicles_num):
            # The route stores (Transform, RoadOption). Use the transform and rebuild a clean lane-aligned TF.
            route_start_tf: carla.Transform = self.route[j][0][0]
            candidates = _candidate_transforms_from_route_start(route_start_tf)

            ego_vehicle = None
            last_err = None
            for tf in candidates:
                try:
                    ego_vehicle = CarlaDataProvider.request_new_actor('vehicle.lincoln.mkz2017', tf, rolename='hero_{}'.format(j))
                    if ego_vehicle is not None:
                        break
                except Exception as e:
                    last_err = e
                    continue

            if ego_vehicle is None:
                # As an extreme fallback, bump Z slightly and try once more at the original XY
                tf_fallback = carla.Transform(carla.Location(x=route_start_tf.location.x,
                                                             y=route_start_tf.location.y,
                                                             z=max(route_start_tf.location.z, 0.5) + 0.5),
                                              _sanitize_rotation(route_start_tf.rotation))
                try:
                    ego_vehicle = CarlaDataProvider.request_new_actor('vehicle.lincoln.mkz2017', tf_fallback, rolename='hero_{}'.format(j))
                except Exception as e:
                    last_err = e

            if ego_vehicle is None:
                raise RuntimeError(f"Unable to spawn ego_{j} after trying {len(candidates)+1} positions. Last error: {last_err}")

            ego_vehicles.append(ego_vehicle)

            # set the spectator location above the first ego vehicle
            if j == 0:
                spectator = CarlaDataProvider.get_world().get_spectator()
                ego_trans = ego_vehicle.get_transform()
                spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=50), carla.Rotation(pitch=-90)))

        return ego_vehicles

    def _estimate_route_timeout(self):
        """
        Estimate the duration of the route
        """
        route_length = 0.0  # in meters

        prev_point = self.route[0][0][0]
        for current_point, _ in self.route[0][1:]:
            dist = current_point.location.distance(prev_point.location)
            route_length += dist
            prev_point = current_point

        return int(SECONDS_GIVEN_PER_METERS * route_length + INITIAL_SECONDS_DELAY)

    # pylint: disable=no-self-use
    def _draw_waypoints(self, world, waypoints, vertical_shift, persistency=-1):
        """
        Draw a list of waypoints at a certain height given in vertical_shift.
        """
        for w in waypoints:
            wp = w[0].location + carla.Location(z=vertical_shift)

            size = 0.2
            if w[1] == RoadOption.LEFT:  # Yellow
                color = carla.Color(255, 255, 0)
            elif w[1] == RoadOption.RIGHT:  # Cyan
                color = carla.Color(0, 255, 255)
            elif w[1] == RoadOption.CHANGELANELEFT:  # Orange
                color = carla.Color(255, 64, 0)
            elif w[1] == RoadOption.CHANGELANERIGHT:  # Dark Cyan
                color = carla.Color(0, 64, 255)
            elif w[1] == RoadOption.STRAIGHT:  # Gray
                color = carla.Color(128, 128, 128)
            else:  # LANEFOLLOW
                color = carla.Color(0, 255, 0) # Green
                size = 0.1

            world.debug.draw_point(wp, size=size, color=color, life_time=persistency)

        world.debug.draw_point(waypoints[0][0].location + carla.Location(z=vertical_shift), size=0.2,
                               color=carla.Color(0, 0, 255), life_time=persistency)
        world.debug.draw_point(waypoints[-1][0].location + carla.Location(z=vertical_shift), size=0.2,
                               color=carla.Color(255, 0, 0), life_time=persistency)

    def _scenario_sampling(self, potential_scenarios_definitions, random_seed=0):
        """
        The function used to sample the scenarios that are going to happen for this route.
        Args:
            potential_scenarios_definitions: OrderedDict, len(possible_scenarios) is the number of position that is possible to trigger scenarios along this route, 
                                and possible_scenarios[i] is a list of scenarios that is possible to be triggered at the ith position
        Returns:
            sampled_scenarios: list of Dict(), sampled from possible scenarios, sampled_scenarios[i] represents the ith scenario to be triggered along this route
        """

        # fix the random seed for reproducibility
        rgn = random.RandomState(random_seed)

        def position_sampled(scenario_choice, sampled_scenarios):
            """
            Check if a position was already sampled, i.e. used for another scenario
            """
            for existent_scenario in sampled_scenarios:
                # If the scenarios have equal positions then it is true.
                if compare_scenarios(scenario_choice, existent_scenario):
                    return True

            return False

        def select_scenario(list_scenarios):
            # priority to the scenarios with higher number: 10 has priority over 9, etc.
            higher_id = -1
            selected_scenario = None
            for scenario in list_scenarios:
                try:
                    scenario_number = int(scenario['name'].split('Scenario')[1])
                except:
                    scenario_number = -1

                if scenario_number >= higher_id:
                    higher_id = scenario_number
                    selected_scenario = scenario
            if not selected_scenario['name'] in self.route_scenario_dic:
                self.route_scenario_dic[selected_scenario['name']] = 1
                if selected_scenario['name'] == 'Scenario3':
                    return None
            else:
                self.route_scenario_dic[selected_scenario['name']] += 1
                if selected_scenario['name'] == 'Scenario3' and self.route_scenario_dic[selected_scenario['name']]!=5:
                    return None


            return selected_scenario

        def select_scenario_randomly(list_scenarios):
            # randomly select a scenario
            # if scenario3 in select list, select it with a probability, if not select randomly
            selected_scenario = None
            # for scenario in list_scenarios:
            #     if scenario['name'] == 'Scenario3':
            #         if rgn.random()>0.0:
            #             selected_scenario = rgn.choice(list_scenarios)
            #         selected_scenario = scenario
            selected_scenario = rgn.choice(list_scenarios)
            # if selected_scenario == None:
            #     selected_scenario = rgn.choice(list_scenarios)
            # record number of each type of scenario along this route
            if not selected_scenario['name'] in self.route_scenario_dic:
                self.route_scenario_dic[selected_scenario['name']] = 1
            else:
                self.route_scenario_dic[selected_scenario['name']] += 1

            # if selected_scenario['name'] != 'Scenario3':
            #     print(selected_scenario['name'])
            return selected_scenario

        # The idea is to randomly sample a scenario per trigger position.
        sampled_scenarios = []
        for trigger in potential_scenarios_definitions.keys():
            possible_scenarios = potential_scenarios_definitions[trigger]

            scenario_choice = select_scenario(possible_scenarios) # original prioritized sampling
            # scenario_choice = select_scenario_randomly(possible_scenarios) # random sampling
            if scenario_choice == None:
                continue
            print('load {} at (x={}, y={})'.format(scenario_choice['name'], scenario_choice['trigger_position']['x'], scenario_choice['trigger_position']['y']))
            del possible_scenarios[possible_scenarios.index(scenario_choice)]
            # Keep sampling and testing if this position is present on any of the scenarios.
            while position_sampled(scenario_choice, sampled_scenarios):
                if possible_scenarios is None or not possible_scenarios:
                    scenario_choice = None
                    break
                scenario_choice = rgn.choice(possible_scenarios)
                del possible_scenarios[possible_scenarios.index(scenario_choice)]

            if scenario_choice is not None:
                sampled_scenarios.append(scenario_choice)

        return sampled_scenarios

    def _build_scenario_instances(self, world, ego_vehicles, scenario_definitions,
                                  scenarios_per_tick=5, timeout=300, debug_mode=False) -> List:
        """
        Based on the parsed route and possible scenarios, build all the scenario classes.
        Args:
            world: Carla world
            ego_vehicles: list of Carla vehicle
            scenario_definitions: scenario_definitions[j] represents scenario to be triggered on the jth ego vehicle's route
        Returns:
            scenario_instance_vecs: scenario_instance_vecs[j] represents a list of scenario instance to meet with the jth ego vehicle
        """
        scenario_instance_vecs = []

        for j in range(len(scenario_definitions)):
            scenario_definition = scenario_definitions[j]
            scenario_instance_vec = []
            if debug_mode:
                for scenario in scenario_definition:
                    loc = carla.Location(scenario['trigger_position']['x'],
                                        scenario['trigger_position']['y'],
                                        scenario['trigger_position']['z']) + carla.Location(z=2.0)
                    world.debug.draw_point(loc, size=0.3, color=carla.Color(255, 0, 0), life_time=100000)
                    world.debug.draw_string(loc, str(scenario['name']), draw_shadow=False,
                                            color=carla.Color(0, 0, 255), life_time=100000, persistent_lines=True)

            for scenario_number, definition in enumerate(scenario_definition):
                # Get the class possibilities for this scenario number
                # TODO(gjh): USE REGISTRY TO DEFINE SCENARIOS
                scenario_class = NUMBER_CLASS_TRANSLATION[definition['name']]

                # Create the other actors that are going to appear
                if definition['other_actors'] is not None:
                    list_of_actor_conf_instances = self._get_actors_instances(definition['other_actors'])
                else:
                    list_of_actor_conf_instances = []
                # Create an actor configuration for the ego-vehicle trigger position

                egoactor_trigger_position = convert_json_to_transform(definition['trigger_position'])
                scenario_configuration = ScenarioConfiguration()
                scenario_configuration.other_actors = list_of_actor_conf_instances
                scenario_configuration.trigger_points = [egoactor_trigger_position]
                scenario_configuration.subtype = definition['scenario_type']
                scenario_configuration.ego_vehicle = ActorConfigurationData('vehicle.lincoln.mkz2017',
                                                                            ego_vehicles[j].get_transform(),
                                                                            'hero_{}'.format(j))
                route_var_name = "ScenarioRouteNumber{}".format(scenario_number)
                scenario_configuration.route_var_name = route_var_name
                try:
                    if definition['name']=='Scenario3':
                        scenario_instance = scenario_class(world, [ego_vehicles[j]], scenario_configuration,
                                                    criteria_enable=False, timeout=timeout, trigger_distance=self.trigger_distance)
                    else:
                        scenario_instance = scenario_class(world, [ego_vehicles[j]], scenario_configuration,
                                                    criteria_enable=False, timeout=timeout)
                    # Do a tick every once in a while to avoid spawning everything at the same time
                    if scenario_number % scenarios_per_tick == 0:
                        if CarlaDataProvider.is_sync_mode():
                            world.tick()
                        else:
                            world.wait_for_tick()
                except Exception as e:
                    print("Skipping scenario '{}' due to setup error: {}".format(definition['name'], e))
                    continue

                scenario_instance_vec.append(scenario_instance)
            scenario_instance_vecs.append(scenario_instance_vec)

        return scenario_instance_vecs

    def _build_scenario_parameter_instances(self, world:carla.libcarla.World, ego_vehicles: List, scenario_definitions: List,
                                  scenarios_per_tick:int=5, timeout:int=300, debug_mode:bool=False, scenario_parameter:dict=None)-> List:
        """
        Based on the parsed route and possible scenarios, build all the scenario classes.

        Args:
            world: carla world
            ego_vehicles: list of ego_vehicles
            scenario_definitions: list of scenario_definitions
            scenarios_per_tick: number of scenarios per tick
            timeout: number of timeout
            debug_mode: if open debug_mode
            scenario_parameter: a dict of predefined scenario_parameter in yaml file

        Returns:
            scenario_instance_vecs: list of scenario_instance_vecs
        """
        scenario_instance_vecs = []
        for j in range(len(scenario_definitions)):
            scenario_definition = scenario_definitions[j]
            scenario_instance_vec = []
            if debug_mode:
                for scenario in scenario_definition:
                    loc = carla.Location(scenario['trigger_position']['x'],
                                        scenario['trigger_position']['y'],
                                        scenario['trigger_position']['z']) + carla.Location(z=2.0)
                    world.debug.draw_point(loc, size=0.3, color=carla.Color(255, 0, 0), life_time=100000)
                    world.debug.draw_string(loc, str(scenario['name']), draw_shadow=False,
                                            color=carla.Color(0, 0, 255), life_time=100000, persistent_lines=True)

            for scenario_number, definition in enumerate(scenario_definition):
                # Get the class possibilities for this scenario number
                # NOTE(GJH): Use scenario_config.yaml to define scenarios
                scenario = scenario_parameter[definition['name']]
                scenario_class_name = selScenario(scenario)
                scenario_class = ScenarioClassRegistry[scenario_class_name]
                scenario_class_parameter = scenario[scenario_class_name]
                # Create the other actors that are going to appear
                if definition['other_actors'] is not None:
                    list_of_actor_conf_instances = self._get_actors_instances(definition['other_actors'])
                else:
                    list_of_actor_conf_instances = []
                # Create an actor configuration for the ego-vehicle trigger position

                egoactor_trigger_position = convert_json_to_transform(definition['trigger_position'])
                scenario_configuration = ScenarioConfiguration()
                scenario_configuration.other_actors = list_of_actor_conf_instances
                scenario_configuration.trigger_points = [egoactor_trigger_position]
                scenario_configuration.subtype = definition['scenario_type']
                scenario_configuration.ego_vehicle = ActorConfigurationData('vehicle.lincoln.mkz2017',
                                                                            ego_vehicles[j].get_transform(),
                                                                            'hero_{}'.format(j))
                route_var_name = "ScenarioRouteNumber{}".format(scenario_number)
                scenario_configuration.route_var_name = route_var_name
                scenario_instance = scenario_class(world, [ego_vehicles[j]], scenario_configuration, criteria_enable=False, timeout=timeout)
                                                    # scenario_parameter=scenario_class_parameter
                                                    # )
                
                # Do a tick every once in a while to avoid spawning everything at the same time
                if scenario_number % scenarios_per_tick == 0:
                    if CarlaDataProvider.is_sync_mode():
                        world.tick()
                    else:
                        world.wait_for_tick()

                # except Exception as e:
                #     print("Skipping scenario '{}' due to setup error: {}".format(definition['name'], e))
                #     continue

                scenario_instance_vec.append(scenario_instance)
            scenario_instance_vecs.append(scenario_instance_vec)

        return scenario_instance_vecs


    def _get_actors_instances(self, list_of_antagonist_actors):
        """
        Get the full list of actor instances.
        """

        def get_actors_from_list(list_of_actor_def):
            """
                Receives a list of actor definitions and creates an actual list of ActorConfigurationObjects
            """
            sublist_of_actors = []
            for actor_def in list_of_actor_def:
                sublist_of_actors.append(convert_json_to_actor(actor_def))

            return sublist_of_actors

        list_of_actors = []
        # Parse vehicles to the left
        if 'front' in list_of_antagonist_actors:
            list_of_actors += get_actors_from_list(list_of_antagonist_actors['front'])

        if 'left' in list_of_antagonist_actors:
            list_of_actors += get_actors_from_list(list_of_antagonist_actors['left'])

        if 'right' in list_of_antagonist_actors:
            list_of_actors += get_actors_from_list(list_of_antagonist_actors['right'])

        return list_of_actors

    # pylint: enable=no-self-use

    def _initialize_actors(self, config):
        """
        Set other_actors to the superset of all scenario actors
        """
        # Create the background activity of the route
        town_amount = {
            'Town01': 120,
            'Town02': 100,
            'Town03': 120,
            'Town04': 200,
            'Town05': 120, #120
            'Town06': 150,
            'Town07': 110,
            'Town08': 180,
            'Town09': 300,
            'Town10HD': 120, # town10 doesn't load properly for some reason
        }

        amount = town_amount[config.town] if config.town in town_amount else 0
        # amount_vehicle = amount
        amount_vehicle = self.background_params.get('vehicle_amount', int(amount)) 
        amount_pedestrian = self.background_params.get('pedestrian_amount', int(amount)) 
        include_pedestrians = bool(self.background_params.get('include_pedestrians', True))
        include_bicycles = bool(self.background_params.get('include_bicycles', True))
        self.crazy_level = self.background_params.get('CRAZY_LEVEL', self.crazy_level)
        self.crazy_proportion = self.background_params.get('CRAZY_PROPORTION', self.crazy_proportion)

        new_actors_vehicle = CarlaDataProvider.request_new_batch_actors('vehicle.*',
                                                                amount_vehicle,
                                                                carla.Transform(),
                                                                autopilot=True,
                                                                random_location=True,
                                                                rolename='background',
                                                                crazy_level = 0,
                                                                crazy_proportion = 0
                                                                )
        new_actors_pedestrian = []
        if include_pedestrians and amount_pedestrian > 0:
            new_actors_pedestrian = CarlaDataProvider.request_new_batch_actors('walker.pedestrian.*',
                                                                    amount_pedestrian,
                                                                    carla.Transform(),
                                                                    autopilot=True,
                                                                    random_location=True,
                                                                    rolename='background',
                                                                    crazy_level = self.crazy_level,
                                                                    crazy_proportion = self.crazy_proportion
                                                                    )
        new_actors_bicycle = []
        if include_bicycles and amount_pedestrian > 0:
            new_actors_bicycle = CarlaDataProvider.request_new_batch_actors('vehicle.diamondback.century',
                                                                    amount_pedestrian,
                                                                    carla.Transform(),
                                                                    autopilot=True,
                                                                    random_location=True,
                                                                    rolename='background',
                                                                    crazy_level = self.crazy_level,
                                                                    crazy_proportion = self.crazy_proportion
                                                                    )
                                                                
        # TODO: add other types of actors
        # Optional: remove background vehicles that spawned in front of the first two egos
        try:
            bg_cfg = self.background_params or {}
            no_front_flag = bool(bg_cfg.get('no_front_for_heroes', True))
            # Default to 25m directly ahead
            front_max_dist = float(bg_cfg.get('front_clear_distance_m', 25.0))
            # Wide cone (front half-plane) so any ahead object within 10m is cleared
            front_half_angle_deg = float(bg_cfg.get('front_clear_angle_deg', 90.0))
            apply_ego_ids = bg_cfg.get('no_front_apply_ego_ids', [0, 1])  # apply to ego_0 and ego_1 by default

            def in_front_of(hero, actor) -> bool:
                htf = hero.get_transform()
                atf = actor.get_transform()
                # forward vector from yaw
                yaw_rad = math.radians(htf.rotation.yaw)
                fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
                dx = atf.location.x - htf.location.x
                dy = atf.location.y - htf.location.y
                # signed projection along forward dir
                proj = (dx * fx + dy * fy)
                if proj <= 0.0:
                    return False  # behind or perpendicular
                # lateral angle check using normalized dot
                dist = math.hypot(dx, dy)
                dot = max(-1.0, min(1.0, (dx * fx + dy * fy) / max(dist, 1e-6)))
                ang = math.degrees(math.acos(dot))
                if ang > front_half_angle_deg:
                    return False
                # consider vehicle length: subtract half-length along forward
                try:
                    bb = actor.bounding_box
                    half_len = float(getattr(bb.extent, 'x', 0.0))
                except Exception:
                    half_len = 0.0
                proj_front = max(0.0, proj - half_len)
                return proj_front <= front_max_dist

            if no_front_flag and self.ego_vehicles and new_actors_vehicle:
                kept = []
                removed = 0
                heroes = []
                for eid in apply_ego_ids:
                    if 0 <= int(eid) < len(self.ego_vehicles):
                        heroes.append(self.ego_vehicles[int(eid)])
                for a in new_actors_vehicle:
                    try:
                        # Do not remove parked/static vehicles
                        role = ''
                        try:
                            role = a.attributes.get('role_name', '')
                        except Exception:
                            role = ''
                        if role == 'static':
                            kept.append(a)
                            continue
                        bad = any(in_front_of(h, a) for h in heroes)
                    except Exception:
                        bad = False
                    if bad:
                        try:
                            a.destroy()
                        except Exception:
                            pass
                        removed += 1
                    else:
                        kept.append(a)
                if removed > 0:
                    print(f"[RouteScenarioLeaderboard] Removed {removed} background vehicles in front of egos {apply_ego_ids} (<= {front_max_dist} m, <= {front_half_angle_deg} deg)")
                new_actors_vehicle = kept
                # Optional: one-shot recheck after a short settle to catch late spawns/early movements
                try:
                    recheck_ticks = int(bg_cfg.get('no_front_recheck_ticks', 1))
                except Exception:
                    recheck_ticks = 1
                if no_front_flag and recheck_ticks > 0:
                    world = CarlaDataProvider.get_world()
                    for _ in range(recheck_ticks):
                        if CarlaDataProvider.is_sync_mode():
                            world.tick()
                        else:
                            world.wait_for_tick()
                    heroes = []
                    for eid in apply_ego_ids:
                        if 0 <= int(eid) < len(self.ego_vehicles):
                            heroes.append(self.ego_vehicles[int(eid)])
                    removed2 = 0
                    bg_all = [a for a in world.get_actors().filter('vehicle.*')
                              if hasattr(a, 'attributes') and a.attributes.get('role_name', '') == 'background']
                    for a in bg_all:
                        try:
                            role = a.attributes.get('role_name', '')
                        except Exception:
                            role = ''
                        if role == 'static':
                            continue
                        bad = False
                        try:
                            bad = any(in_front_of(h, a) for h in heroes)
                        except Exception:
                            bad = False
                        if bad:
                            try:
                                a.destroy()
                            except Exception:
                                pass
                            removed2 += 1
                    if removed2 > 0:
                        print(f"[RouteScenarioLeaderboard] Recheck removed {removed2} background vehicles in front of egos {apply_ego_ids} (<= {front_max_dist} m)")
        except Exception as _e:
            print(f"WARNING: no-front background filter skipped: {_e}")

        new_actors = new_actors_vehicle + new_actors_pedestrian + new_actors_bicycle

        if new_actors is None:
            raise Exception("Error: Unable to add the background activity, all spawn points were occupied")

        # Optional: remove any background actors that lie on the ego route corridor
        try:
            bg_cfg = self.background_params or {}
            clear_corridor = bool(bg_cfg.get('clear_route_corridor', True))
            half_width = float(bg_cfg.get('route_corridor_half_width_m', 2.5))
            if clear_corridor and half_width > 0.0:
                # Build polylines for all ego routes (as lists of XY points)
                def to_xy_list(route):
                    return [(wp[0].location.x, wp[0].location.y) for wp in route]

                polylines = [to_xy_list(r) for r in self.route[:self.ego_vehicles_num] if r and len(r) > 1]

                def point_seg_dist(px, py, ax, ay, bx, by):
                    # distance from point P to segment AB
                    abx, aby = bx - ax, by - ay
                    apx, apy = px - ax, py - ay
                    ab2 = abx*abx + aby*aby
                    t = 0.0 if ab2 <= 1e-6 else max(0.0, min(1.0, (apx*abx + apy*aby)/ab2))
                    cx, cy = ax + t*abx, ay + t*aby
                    dx, dy = px - cx, py - cy
                    return math.hypot(dx, dy)

                def on_any_route(actor_loc_xy):
                    px, py = actor_loc_xy
                    for poly in polylines:
                        for i in range(len(poly)-1):
                            ax, ay = poly[i]
                            bx, by = poly[i+1]
                            if point_seg_dist(px, py, ax, ay, bx, by) <= half_width:
                                return True
                    return False

                def is_background_role(a):
                    try:
                        return a.attributes.get('role_name', '') == 'background'
                    except Exception:
                        return False

                # Filter background vehicles/peds/bikes on the corridor
                def filter_off_corridor(actors):
                    kept, removed = [], 0
                    for a in actors:
                        try:
                            if not is_background_role(a):
                                kept.append(a)
                                continue
                            loc = a.get_location()
                            if on_any_route((loc.x, loc.y)):
                                a.destroy()
                                removed += 1
                            else:
                                kept.append(a)
                        except Exception:
                            kept.append(a)
                    return kept, removed

                new_actors_vehicle, rmv_v = filter_off_corridor(new_actors_vehicle)
                new_actors_pedestrian, rmv_p = filter_off_corridor(new_actors_pedestrian)
                new_actors_bicycle, rmv_b = filter_off_corridor(new_actors_bicycle)
                total_removed = rmv_v + rmv_p + rmv_b
                if total_removed > 0:
                    print(f"[RouteScenarioLeaderboard] Cleared {total_removed} background actors from route corridor (half-width={half_width} m)")
        except Exception as _e:
            print(f"WARNING: route corridor clearing skipped: {_e}")

        # Optional: remove pedestrians/cyclists that are too close to any ego vehicle OR on driving lanes OR in front of egos
        try:
            bg_cfg = self.background_params or {}
            # Defaults: enabled, 5m radius
            remove_close_peds = bool(bg_cfg.get('remove_close_pedestrians', True))
            remove_close_cyc = bool(bg_cfg.get('remove_close_cyclists', True))
            remove_peds_on_road = bool(bg_cfg.get('remove_pedestrians_on_road', True))
            remove_peds_in_front = bool(bg_cfg.get('remove_pedestrians_in_front', True))
            ped_radius = float(bg_cfg.get('close_pedestrian_radius_m', 12.0))
            cyc_radius = float(bg_cfg.get('close_cyclist_radius_m', ped_radius))
            # Front clearing params (reuse vehicle params)
            front_max_dist = float(bg_cfg.get('front_clear_distance_m', 25.0))
            front_half_angle_deg = float(bg_cfg.get('front_clear_angle_deg', 90.0))
            apply_ego_ids = bg_cfg.get('no_front_apply_ego_ids', [0, 1])

            if self.ego_vehicles:
                heroes = list(self.ego_vehicles)
                front_heroes = []
                for eid in apply_ego_ids:
                    if 0 <= int(eid) < len(self.ego_vehicles):
                        front_heroes.append(self.ego_vehicles[int(eid)])

                def in_front_of_any_hero(actor) -> bool:
                    """Check if actor is in front of any ego vehicle"""
                    if not remove_peds_in_front or not front_heroes:
                        return False
                    try:
                        atf = actor.get_transform()
                        for hero in front_heroes:
                            htf = hero.get_transform()
                            # forward vector from yaw
                            yaw_rad = math.radians(htf.rotation.yaw)
                            fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
                            dx = atf.location.x - htf.location.x
                            dy = atf.location.y - htf.location.y
                            # signed projection along forward dir
                            proj = (dx * fx + dy * fy)
                            if proj <= 0.0:
                                continue  # behind or perpendicular
                            # lateral angle check
                            dist = math.hypot(dx, dy)
                            dot = max(-1.0, min(1.0, (dx * fx + dy * fy) / max(dist, 1e-6)))
                            ang = math.degrees(math.acos(dot))
                            if ang > front_half_angle_deg:
                                continue
                            # Check if within clearing distance
                            if proj <= front_max_dist:
                                return True
                    except Exception:
                        pass
                    return False

                if remove_close_peds and new_actors_pedestrian:
                    print(f"[RouteScenarioLeaderboard] Filtering {len(new_actors_pedestrian)} spawned pedestrians (radius={ped_radius}m, remove_on_road={remove_peds_on_road}, remove_in_front={remove_peds_in_front})")
                    kept_peds = []
                    removed_peds = 0
                    removed_on_road = 0
                    removed_in_front = 0
                    carla_map = CarlaDataProvider.get_map()
                    
                    for a in new_actors_pedestrian:
                        should_remove = False
                        try:
                            aloc = a.get_location()
                            too_close = any(aloc.distance(h.get_location()) <= ped_radius for h in heroes)
                            
                            # Check if pedestrian is in front of ego vehicles
                            in_front = in_front_of_any_hero(a)
                            if in_front:
                                removed_in_front += 1
                            
                            # Check if pedestrian is on a driving lane
                            on_road = False
                            if remove_peds_on_road and carla_map:
                                try:
                                    waypoint = carla_map.get_waypoint(aloc, project_to_road=True, lane_type=carla.LaneType.Driving)
                                    if waypoint and waypoint.lane_type == carla.LaneType.Driving:
                                        # Check distance from pedestrian to nearest driving waypoint
                                        distance_to_road = aloc.distance(waypoint.transform.location)
                                        # Increase threshold to 3.0m to catch more pedestrians on roads
                                        # (CARLA lanes can be 3.5m wide, so half-width + margin = 3.0m)
                                        if distance_to_road < 3.0:
                                            on_road = True
                                            removed_on_road += 1
                                except Exception as e:
                                    # Debug: print if there's an error checking waypoint
                                    if False:  # Set to True for debugging
                                        print(f"  Waypoint check error for ped at ({aloc.x:.1f},{aloc.y:.1f}): {e}")
                                    pass
                            
                            should_remove = too_close or on_road or in_front
                        except Exception as e:
                            if False:  # Set to True for debugging
                                print(f"  Error checking pedestrian: {e}")
                            should_remove = False
                            
                        if should_remove:
                            # Don't destroy immediately - just don't add to kept list
                            # Actor will be destroyed after world tick in super().__init__()
                            removed_peds += 1
                        else:
                            kept_peds.append(a)
                    
                    print(f"[RouteScenarioLeaderboard] Filtered {removed_peds}/{len(new_actors_pedestrian)} pedestrians (too close: {removed_peds - removed_on_road - removed_in_front}, on road: {removed_on_road}, in front: {removed_in_front})")
                    new_actors_pedestrian = kept_peds

                if remove_close_cyc and new_actors_bicycle:
                    kept_cyc = []
                    removed_cyc = 0
                    for a in new_actors_bicycle:
                        try:
                            aloc = a.get_location()
                            too_close = any(aloc.distance(h.get_location()) <= cyc_radius for h in heroes)
                        except Exception:
                            too_close = False
                        if too_close:
                            # Don't destroy immediately - just don't add to kept list
                            removed_cyc += 1
                        else:
                            kept_cyc.append(a)
                    if removed_cyc > 0:
                        print(f"[RouteScenarioLeaderboard] Filtered {removed_cyc} cyclists within {cyc_radius} m of ego vehicles")
                    new_actors_bicycle = kept_cyc
        except Exception as _e:
            print(f"WARNING: close-range ped/cyclist filter skipped: {_e}")

        # Recompute combined new_actors after optional filtering
        new_actors = new_actors_vehicle + new_actors_pedestrian + new_actors_bicycle

        for _actor in new_actors:
            self.other_actors.append(_actor)

        # Add all the actors of the specific scenarios to self.other_actors
        for list_scenarios in self.list_scenarios:
            for scenario in list_scenarios:
                self.other_actors.extend(scenario.other_actors)

        # Optionally instrument background vehicles with passive sensors
        try:
            bg_cfg = self.background_params or {}
            instrument_flag = bool(bg_cfg.get('instrument_vehicles', False))
            include_parked = bool(bg_cfg.get('instrument_parked_vehicles', False))
            # Proceed if either background or parked instrumentation is requested
            if instrument_flag or include_parked:
                world = CarlaDataProvider.get_world()
                # Gather background vehicles only and restrict to 4-wheeled vehicles (exclude bikes)
                def is_four_wheeler(actor):
                    try:
                        wheels = actor.attributes.get('number_of_wheels', None)
                        if wheels is not None:
                            return int(wheels) >= 4
                        # Fallback: filter out known bicycle blueprint ids
                        return ('diamondback' not in actor.type_id) and ('bike' not in actor.type_id)
                    except Exception:
                        return True

                # Optionally include parked/static vehicles when instrumenting
                # Background vehicles spawned via batch spawner in this step
                bg_vehicles = [a for a in new_actors_vehicle
                                if hasattr(a, 'attributes')
                                and a.attributes.get('role_name', '') == 'background'
                                and is_four_wheeler(a)]
                # Parked/static vehicles were spawned earlier and stored in self.other_actors
                parked_candidates = []
                if include_parked:
                    try:
                        parked_candidates = [a for a in self.other_actors
                                             if hasattr(a, 'attributes')
                                             and a.attributes.get('role_name', '') == 'static'
                                             and hasattr(a, 'type_id') and a.type_id.startswith('vehicle.')
                                             and is_four_wheeler(a)]
                    except Exception:
                        parked_candidates = []
                # Merge sets; they don’t overlap by role_name
                candidate_vehicles = bg_vehicles + parked_candidates

                # Determine center for radius filter: prefer drone_1 if present; else fallback
                center_loc = None
                # Look for a registered drone agent
                try:
                    # If any drone exists in agent_dict, pick the first one's actor location
                    drone_agents = [am for am in self.agent_dict.values() if getattr(am, 'type', '') == 'drone']
                    if drone_agents:
                        center_loc = drone_agents[0].drone.get_location()
                except Exception:
                    center_loc = None

                # Fallback: use configured point or first ego
                if center_loc is None:
                    fallback_xyz = bg_cfg.get('instrument_center', None)  # {'x':..,'y':..,'z':..}
                    if isinstance(fallback_xyz, dict) and all(k in fallback_xyz for k in ('x','y','z')):
                        center_loc = carla.Location(float(fallback_xyz['x']), float(fallback_xyz['y']), float(fallback_xyz['z']))
                    else:
                        # default to ego_0 position
                        center_loc = self.ego_vehicles[0].get_location() if self.ego_vehicles else CarlaDataProvider.get_map().get_spawn_points()[0].location

                radius_m = float(bg_cfg.get('instrument_radius_m', 100.0))
                parked_radius = bg_cfg.get('instrument_parked_radius_m', None)
                if parked_radius is not None:
                    try:
                        parked_radius = float(parked_radius)
                    except Exception:
                        parked_radius = None
                max_count = int(bg_cfg.get('max_instrumented', 20))

                # Filter by radius and cap
                def within_radius(actor):
                    try:
                        return actor.get_location().distance(center_loc) <= radius_m
                    except Exception:
                        return False
                def within_parked_radius(actor):
                    if parked_radius is None:
                        return True  # unlimited for parked if not specified
                    try:
                        return actor.get_location().distance(center_loc) <= parked_radius
                    except Exception:
                        return False

                # Split by role for separate radius treatment
                bg_only = [a for a in candidate_vehicles if getattr(a, 'attributes', {}).get('role_name', '') == 'background']
                static_only = [a for a in candidate_vehicles if getattr(a, 'attributes', {}).get('role_name', '') == 'static']
                selected_bg = [a for a in bg_only if within_radius(a)]
                selected_static = [a for a in static_only if within_parked_radius(a)]

                # Optional per-role caps
                try:
                    max_bg = bg_cfg.get('instrument_max_background', None)
                    max_static = bg_cfg.get('instrument_max_parked', None)
                except Exception:
                    max_bg = max_static = None
                if isinstance(max_bg, int) and max_bg >= 0:
                    selected_bg = selected_bg[:max_bg]
                if isinstance(max_static, int) and max_static >= 0:
                    selected_static = selected_static[:max_static]

                # Prioritize parked if requested
                prioritize_parked = bool(bg_cfg.get('instrument_prioritize_parked', True))
                if prioritize_parked:
                    selected = selected_static + selected_bg
                else:
                    selected = selected_bg + selected_static
                if len(selected) > max_count:
                    selected = selected[:max_count]

                try:
                    msg = (
                        f"[RouteScenarioLeaderboard] Instrumentation candidates: "
                        f"bg={len(bg_only)} (sel={len(selected_bg)}), "
                        f"parked={len(static_only)} (sel={len(selected_static)}), "
                        f"order={'parked-first' if prioritize_parked else 'background-first'}, "
                        f"selected_total={len(selected)}; "
                        f"radius={radius_m} m, parked_radius={'inf' if parked_radius is None else parked_radius} m, "
                        f"cap={max_count}, per-role caps: bg={max_bg if max_bg is not None else '∞'}, parked={max_static if max_static is not None else '∞'}"
                    )
                    print(msg)
                except Exception:
                    pass

                # Build passive managers for selected vehicles
                for a in selected:
                    try:
                        pvm = PassiveVehicleSensorManager(
                            vehicle=a,
                            carla_map=CarlaDataProvider.get_map(),
                            config=config.agent_config['vehicle'],
                            comm_manager=self.comm_manager
                        )
                        self.airv2x_agent.register_agent_manager(pvm)
                        base_key = f"passive_vehicle_{getattr(a, 'id', 'bg')}"
                        agent_key = self._make_unique_agent_key(base_key)
                        self.agent_dict[agent_key] = pvm
                        self._register_agent_for_logging(agent_key, pvm)
                        try:
                            rid = getattr(a, 'id', None)
                            role = getattr(a, 'attributes', {}).get('role_name', '') if hasattr(a, 'attributes') else ''
                            print(f"[RouteScenarioLeaderboard] Instrumented {role or 'vehicle'} actor id={rid}")
                        except Exception:
                            pass
                    except Exception as _e:
                        print(f"WARNING: failed to instrument background vehicle {a.id}: {_e}")

                # Tick once to stabilize sensor actors
                if CarlaDataProvider.is_sync_mode():
                    world.tick()
                else:
                    world.wait_for_tick()
        except Exception as _e:
            print(f"WARNING: background vehicle instrumentation skipped: {_e}")

    def _create_behavior(self):
        """
        Basic behavior do nothing, i.e. Idle
        """
        scenario_trigger_distance = 3  # Max trigger distance between route and scenario
        behavior = []

        for ego_vehicle_id in range(len(self.list_scenarios)):
            behavior_tmp = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

            subbehavior = py_trees.composites.Parallel(name="Behavior",
                                                    policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)

            scenario_behaviors = []
            blackboard_list = []
            list_scenarios = self.list_scenarios[ego_vehicle_id]
            for i, scenario in enumerate(list_scenarios):
                if scenario.scenario.behavior is not None:
                    route_var_name = scenario.config.route_var_name

                    if route_var_name is not None:
                        scenario_behaviors.append(scenario.scenario.behavior)
                        blackboard_list.append([scenario.config.route_var_name,
                                                scenario.config.trigger_points[0].location])
                    else:
                        name = "{} - {}".format(i, scenario.scenario.behavior.name)
                        oneshot_idiom = oneshot_behavior(
                            name=name,
                            variable_name=name,
                            behaviour=scenario.scenario.behavior)
                        scenario_behaviors.append(oneshot_idiom)

            # Add behavior that manages the scenarios trigger conditions
            scenario_triggerer = ScenarioTriggerer(
                self.ego_vehicles[ego_vehicle_id],
                self.route[ego_vehicle_id],
                blackboard_list,
                scenario_trigger_distance,
                repeat_scenarios=False
            )

            subbehavior.add_child(scenario_triggerer)  # make ScenarioTriggerer the first thing to be checked
            subbehavior.add_children(scenario_behaviors)
            subbehavior.add_child(Idle())  # The behaviours cannot make the route scenario stop
            behavior_tmp.add_child(subbehavior)
            behavior.append(behavior_tmp)
        return behavior

    def _create_test_criteria(self):
        """
        """
        criteria_all = []
        for ego_vehicle_id in range(len(self.list_scenarios)):
            criteria = []
            route = convert_transform_to_location(self.route[ego_vehicle_id])
            collision_criterion = CollisionTest(self.ego_vehicles[ego_vehicle_id], terminate_on_failure=False)

            route_criterion = InRouteTest(self.ego_vehicles[ego_vehicle_id],
                                        route=route,
                                        offroad_max=30,
                                        terminate_on_failure=True)
                                        
            completion_criterion = RouteCompletionTest(self.ego_vehicles[ego_vehicle_id], route=route)

            outsidelane_criterion = OutsideRouteLanesTest(self.ego_vehicles[ego_vehicle_id], route=route)

            red_light_criterion = RunningRedLightTest(self.ego_vehicles[ego_vehicle_id])

            stop_criterion = RunningStopTest(self.ego_vehicles[ego_vehicle_id])

            blocked_criterion = ActorSpeedAboveThresholdTest(self.ego_vehicles[ego_vehicle_id],
                                                            speed_threshold=0.5,
                                                            below_threshold_max_time=30.0,
                                                            terminate_on_failure=True,
                                                            name="AgentBlockedTest")

            criteria.append(completion_criterion)
            criteria.append(outsidelane_criterion)
            criteria.append(collision_criterion)
            criteria.append(red_light_criterion)
            criteria.append(stop_criterion)
            criteria.append(route_criterion)
            criteria.append(blocked_criterion)
            criteria_all.append(criteria)
            
        return criteria_all

    def __del__(self):
        """
        Remove all actors upon deletion
        """
        self.remove_all_actors()
        
    def is_logging_enabled(self):
        return bool(self._record_airv2x and self.data_collector and self.data_logger)

    def _infer_agent_type_from_key(self, agent_key: str):
        """Best-effort fallback for deriving an agent type from its name."""
        if not agent_key:
            return None
        lowered = agent_key.lower()
        if lowered.startswith("vehicle") or lowered.startswith("passive_vehicle"):
            return "vehicle"
        if lowered.startswith("drone"):
            return "drone"
        if lowered.startswith("rsu"):
            return "rsu"
        return None

    def _register_agent_for_logging(self, agent_key: str, agent_manager):
        """Register an agent with the DataCollector when logging is enabled."""
        if not self.is_logging_enabled() or agent_key in self._agent_types:
            return

        agent_type = getattr(agent_manager, "type", None) or self._infer_agent_type_from_key(agent_key)
        if agent_type not in {"vehicle", "drone", "rsu"}:
            return

        self._agent_types[agent_key] = agent_type
        self.data_collector.register_agent(agent_key, agent_type)

    def _make_unique_agent_key(self, base_key: str) -> str:
        """Return a key that's unique within agent_dict by appending a suffix if needed."""
        agent_dict = getattr(self, "agent_dict", {})
        if base_key not in agent_dict:
            return base_key
        suffix = 2
        candidate = f"{base_key}_{suffix}"
        while candidate in agent_dict:
            suffix += 1
            candidate = f"{base_key}_{suffix}"
        return candidate

    def _collect_and_log(self):
        """Collect per-agent data and flush to DataLogger.

        This assumes each manager implements get_state() returning a dict with
        keys: localization, perception, mapping, planning, control.
        """
        if not self.is_logging_enabled():
            return

        world = CarlaDataProvider.get_world()
        snapshot = world.get_snapshot()
        frame_idx = int(snapshot.timestamp.frame)

        # Establish a reference frame on the first tick
        if self._log_frame_start is None:
            self._log_frame_start = frame_idx

        frames_since_start = max(0, frame_idx - self._log_frame_start)

        # Skip early frames to let actors spawn/settle
        if frames_since_start < self._log_warmup_frames:
            return

        # After warmup, reset the zero-point so saved timestamps start at 0
        if self._log_first_log_frame is None:
            self._log_first_log_frame = frame_idx

        ts = max(0, frame_idx - self._log_first_log_frame)

        for agent_key, mgr in getattr(self, "agent_dict", {}).items():
            get_state = getattr(mgr, "get_state", None)
            if not callable(get_state):
                continue
            try:
                state = get_state()
            except Exception as _e:
                print(f"[ScenarioLogging] get_state failed for {agent_key}: {_e}")
                continue

            loc = state.get("localization")
            perc = state.get("perception")
            mapping = state.get("mapping")
            plan = state.get("planning")
            ctrl = state.get("control")

            if loc is not None:
                self.data_collector.record_localization(agent_key, loc)
            if perc is not None:
                self.data_collector.record_perception(agent_key, perc)
            if mapping is not None:
                self.data_collector.record_mapping(agent_key, mapping)
            if plan is not None:
                self.data_collector.record_planning(agent_key, plan)
            if ctrl is not None:
                self.data_collector.record_control(agent_key, ctrl)

            buf = self.data_collector.get_agent_buffer(agent_key)
            if buf is None:
                continue
            try:
                numeric_id = getattr(mgr, "agent_id", None)
                if numeric_id is None:
                    raise ValueError(f"Agent manager '{agent_key}' is missing a numeric agent_id")
                numeric_id = int(numeric_id)

                self.data_logger.set_path(self._log_start_time, numeric_id, ts)
                # Save world objects once per timestamp for GT box export (objects.pkl)
                if not hasattr(self, "_objects_logged_ts"):
                    self._objects_logged_ts = set()
                if ts not in self._objects_logged_ts:
                    detected = []
                    try:
                        actors = world.get_actors().filter("vehicle.*")
                        detected = [{"actor": a} for a in actors]
                    except Exception as _e:
                        print(f"[ScenarioLogging] collecting actors for objects.pkl failed: {_e}")
                    try:
                        self.data_logger.save_objects(detected)
                        self._objects_logged_ts.add(ts)
                    except Exception as _e:
                        print(f"[ScenarioLogging] save_objects failed: {_e}")
                self.data_logger.save_agent_data(numeric_id, buf)
            except Exception as _e:
                print(f"[ScenarioLogging] save_agent_data failed for {agent_key}: {_e}")
        
    
    def get_agent(self):
        return self.airv2x_agent
    
    
    def get_airsim_client(self):
        """
        Return the AirSim client if it was initialized.
        """
        return self.airsim_client
    

    # === Added helpers for spawning vehicles/RSUs/drones and building agent_dict ===
    def _init_agent_system(self, config):
        """
        Initialize agent_dict, communication manager (if config provided),
        and an AirSim client (optional, used for drones).
        """
        self.agent_dict = {}
        self.airv2x_agent = AirV2XAgent()
        self.comm_manager = None
        try:
            self.comm_manager = CommunicationManager(config.comm_config)
        except Exception as _e:
            raise RuntimeError(f"Failed to initialize CommunicationManager: {_e}")
        self.airv2x_agent.register_comm_manager(self.comm_manager)

        self.airsim_client = None
        try:
            # Initialize AirSim client only if there is any drone in config and airsim is importable
            has_drone = False
            drone_specs = self.config.drone_specs if hasattr(config, 'drone_specs') else []
            if drone_specs:
                has_drone = True
            if has_drone and airsim is not None:
                self.airsim_client = airsim.MultirotorClient(ip="127.0.0.1", port=41451)
                self.airsim_client.confirmConnection()
                self.airsim_client.reset()
                self.airsim_client.simPause(True)
                self.airv2x_agent.register_airsim(self.airsim_client)
        except Exception as _e:
            raise RuntimeError(f"Failed to initialize AirSim client: {_e}")

    def _merge_base_cfg(self, agent_cfg: dict, agent_type: str) -> dict:
        """
        Merge agent_cfg with agent_base defaults using OmegaConf if available.
        Fallback to shallow dict update if OmegaConf is not installed.
        """
        try:
            base = self.scenario_parameter.get('agent_base', {}).get(agent_type, {})
            return OmegaConf.to_container(OmegaConf.merge(base, agent_cfg), resolve=True)
        except Exception:
            merged = dict(self.scenario_parameter.get('agent_base', {}).get(agent_type, {}))
            merged.update(agent_cfg or {})
            return merged

    def _find_vehicle_blueprint(self):
        """
        Pick a reasonable default vehicle blueprint available in the current CARLA world.
        """
        bp_lib = CarlaDataProvider.get_world().get_blueprint_library()
        preferred = ['vehicle.lincoln.mkz_2017', 'vehicle.lincoln.mkz2017', 'vehicle.tesla.model3', 'vehicle.audi.tt']
        for name in preferred:
            try:
                return bp_lib.find(name)
            except Exception:
                continue
        # Fallback to first vehicle.* blueprint
        return bp_lib.filter('vehicle.*')[0]

    def _waypoint_to_transform(self, loc: carla.Location) -> carla.Transform:
        """
        Convert a carla.Location to a lane-aligned carla.Transform using the map waypoint.
        """
        m = CarlaDataProvider.get_map()
        wp = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is not None:
            return wp.transform
        # If no waypoint is found (edge cases), default to zero-rotation transform
        return carla.Transform(loc, carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0))

    # def _spawn_vehicle_actor(self, tf: carla.Transform):
    #     """
    #     Low-level vehicle spawner: choose bp, make transform, try spawn, set autopilot.
    #     """
    #     world = CarlaDataProvider.get_world()
    #     tm_port = 8000  # default traffic manager port
    #     bp = self._find_vehicle_blueprint()
    #     # tf = self._waypoint_to_transform(spawn_loc)
    #     actor = world.try_spawn_actor(bp, tf)
    #     if actor is None:
    #         # last resort: force spawn (less safe)
    #         import pdb; pdb.set_trace()
    #         # actor = world.spawn_actor(bp, tf)
    #     # try:
    #     #     actor.set_autopilot(True, tm_port)
    #     # except Exception:
    #     #     # for older CARLA, the port argument may not exist
    #     #     actor.set_autopilot(True)
    #     return actor

    def _closest_traffic_light(self, loc: carla.Location):
        """
        Return the closest traffic light actor to a given location (used as RSU anchor).
        """
        world = CarlaDataProvider.get_world()
        tls = world.get_actors().filter('traffic.traffic_light')
        closest, dmin = None, 1e9
        for tl in tls:
            d = tl.get_location().distance(loc)
            if d < dmin:
                dmin, closest = d, tl
        return closest, dmin

    def _as_location(self, wp_dict: dict) -> carla.Location:
        """
        Parse a dict with {'x','y','z',...} into carla.Location.
        Accepts strings or numbers.
        """
        if isinstance(wp_dict, carla.Location):
            return wp_dict
        
        if isinstance(wp_dict, dict) and all(k in wp_dict for k in ('x', 'y', 'z')):
            return carla.Location(x=float(wp_dict['x']), y=float(wp_dict['y']), z=float(wp_dict['z']))
        
        raise ValueError(f"Expecting a dict with keys 'x','y','z' or a carla.Location, got: {wp_dict} with type {type(wp_dict)}")

    def _as_transform(self, wp_dict: dict, align_to_map: bool = False) -> carla.Transform:
        """Build a Transform from a waypoint dict.

        - If yaw/pitch/roll are present, use them directly (preferred for drones).
        - Otherwise, optionally align to the road using the map waypoint heading.
        """
        loc = self._as_location(wp_dict)
        has_rot = isinstance(wp_dict, dict) and all(k in wp_dict for k in ('yaw', 'pitch', 'roll'))

        if has_rot:
            rot = carla.Rotation(
                yaw=float(wp_dict['yaw']),
                pitch=float(wp_dict['pitch']),
                roll=float(wp_dict['roll'])
            )
            return carla.Transform(loc, rot)

        if align_to_map:
            return self._waypoint_to_transform(loc)

        # Fallback: zero rotation
        return carla.Transform(loc, carla.Rotation())
    
    def _as_list(self, wp_dict: dict) -> List:
        
        if isinstance(wp_dict, carla.Location):
            return [wp_dict.x, wp_dict.y, wp_dict.z]
        
        if isinstance(wp_dict, dict) and all(k in wp_dict for k in ('x', 'y', 'z')):
            return [float(wp_dict['x']), float(wp_dict['y']), float(wp_dict['z'])]
        
        
        

    # def _ensure_multi_trajectory(self):
    #     """
    #     Ensure self.new_config_trajectory is computed (uses existing utilities).
    #     """
    #     if getattr(self, 'new_config_trajectory', None) is None or not self.new_config_trajectory:
    #         try:
    #             # Prefer the 'smooth' variant if present, else fall back to the default
    #             self._cal_multi_routes(CarlaDataProvider.get_world(), self.config)
    #         except Exception as _e:
    #             print("Multi-route generation failed:", _e)

    def _spawn_vehicles_from_route(self, veh_traj, 
                                   start_index: int,
                                   config: dict = None
                                   ) -> int:
        """
        Spawn multiple vehicles based on the current route. The first waypoint of the base route
        is used to derive spawn points via the RouteScenario's multi-route logic.

        Args:
            veh_traj: the vehicle trajectory (list of waypoints) (not used here, but kept for compatibility)
            start_index: the starting index for naming (vehicle_{i})

        Returns:
            last_index: the last used index after spawning.
        """
        def _sanitize_rotation(rot: carla.Rotation) -> carla.Rotation:
            # Wrap yaw to [-180, 180], zero-out pitch/roll to avoid invalid 360 values
            yaw = ((rot.yaw + 180.0) % 360.0) - 180.0
            return carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)

        def _candidate_transforms_from_route_start(start_tf: carla.Transform, max_ahead: float = 12.0,
                                                   step: float = 2.0) -> List[carla.Transform]:
            """Generate a list of candidate transforms along the lane from the route start."""
            m = CarlaDataProvider.get_map()
            start_wp = m.get_waypoint(start_tf.location)
            if start_wp is None:
                # fallback: use the incoming transform but sanitize rotation
                return [carla.Transform(start_tf.location + carla.Location(z=0.5), _sanitize_rotation(start_tf.rotation))]

            # base transform
            tf0 = carla.Transform(start_wp.transform.location + carla.Location(z=0.5),
                                  _sanitize_rotation(start_wp.transform.rotation))
            candidates = [tf0]

            # march forward to find free space
            ahead = step
            while ahead <= max_ahead + 1e-3:
                loc_next, _ = get_location_in_distance_from_wp(start_wp, ahead, direction='foward')
                wp_next = m.get_waypoint(loc_next)
                if wp_next is not None:
                    candidates.append(carla.Transform(wp_next.transform.location + carla.Location(z=0.5),
                                                      _sanitize_rotation(wp_next.transform.rotation)))
                ahead += step

            # try a small rear offset as a last resort
            loc_prev, _ = get_location_in_distance_from_wp(start_wp, step, direction='rear')
            wp_prev = m.get_waypoint(loc_prev)
            if wp_prev is not None:
                candidates.append(carla.Transform(wp_prev.transform.location + carla.Location(z=0.7),
                                                  _sanitize_rotation(wp_prev.transform.rotation)))
            return candidates

        self.ego_vehicles = []
        last = start_index
        for j, route in enumerate(self.route):
            
            
            route_start_tf: carla.Transform = self.route[j][0][0]
            candidates = _candidate_transforms_from_route_start(route_start_tf)

            veh_actor = None
            last_err = None
            for tf in candidates:
                try:
                    # If a specific blueprint is configured for this vehicle, use it
                    veh_bp_list = getattr(self.config, 'vehicle_blueprints', None)
                    pick_idx = j
                    orig_idx_map = getattr(self, '_vehicle_active_index_map', None)
                    if isinstance(orig_idx_map, list) and j < len(orig_idx_map):
                        pick_idx = orig_idx_map[j]
                    bp_id = None
                    if isinstance(veh_bp_list, list) and pick_idx < len(veh_bp_list):
                        bp_id = veh_bp_list[pick_idx]
                    if bp_id:
                        try:
                            bp = CarlaDataProvider.get_world().get_blueprint_library().find(bp_id)
                        except Exception:
                            bp = None
                        if bp is not None:
                            try:
                                bp.set_attribute('role_name', f'hero_{j}')
                            except Exception:
                                pass
                            veh_actor = CarlaDataProvider.get_world().try_spawn_actor(bp, tf)
                            if veh_actor is None:
                                veh_actor = CarlaDataProvider.get_world().try_spawn_actor(bp, carla.Transform(tf.location + carla.Location(z=0.25), tf.rotation))
                        else:
                            veh_actor = CarlaDataProvider.request_new_actor('vehicle.lincoln.mkz2017', tf, rolename='hero_{}'.format(j))
                    else:
                        veh_actor = CarlaDataProvider.request_new_actor('vehicle.lincoln.mkz2017', tf, rolename='hero_{}'.format(j))
                    if veh_actor is not None:
                        break
                except Exception as e:
                    last_err = e
                    continue

            if veh_actor is None:
                # As an extreme fallback, bump Z slightly and try once more at the original XY
                tf_fallback = carla.Transform(carla.Location(x=route_start_tf.location.x,
                                                             y=route_start_tf.location.y,
                                                             z=max(route_start_tf.location.z, 0.5) + 0.5),
                                              _sanitize_rotation(route_start_tf.rotation))
                try:
                    veh_actor = CarlaDataProvider.request_new_actor('vehicle.lincoln.mkz2017', tf_fallback, rolename='hero_{}'.format(j))
                except Exception as e:
                    last_err = e

            if veh_actor is None:
                raise RuntimeError(f"Unable to spawn ego_{j} after trying {len(candidates)+1} positions. Last error: {last_err}")

            # Apply color if provided
            try:
                veh_color_list = getattr(self.config, 'vehicle_colors', None)
                pick_idx = j
                orig_idx_map = getattr(self, '_vehicle_active_index_map', None)
                if isinstance(orig_idx_map, list) and j < len(orig_idx_map):
                    pick_idx = orig_idx_map[j]
                color_val = None
                if isinstance(veh_color_list, list) and pick_idx < len(veh_color_list):
                    color_val = veh_color_list[pick_idx]
                if color_val and hasattr(veh_actor, 'attributes') and veh_actor.attributes.get('color', None) is not None:
                    veh_actor.set_attribute('color', str(color_val))
            except Exception:
                pass

            self.ego_vehicles.append(veh_actor)

            # set the spectator location above the first ego vehicle
            if j == 0:
                spectator = CarlaDataProvider.get_world().get_spectator()
                ego_trans = veh_actor.get_transform()
                spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=50), carla.Rotation(pitch=-90)))
            
            veh_name = f"vehicle_{last}"
            # Build a per-vehicle config (inject name)
            vm = VehicleManager(
                vehicle=veh_actor,
                carla_map=CarlaDataProvider.get_map(),
                config=config.agent_config['vehicle'],
                comm_manager=self.comm_manager
            )
            # Optional: per-vehicle constant speed from routes XML or scenario YAML
            try:
                desired_kmh = None
                # 1) YAML override takes precedence if present (1-based keys preferred)
                const_speed_cfg = (self.scenario_parameter or {}).get('VehicleConstantSpeeds', {})
                if isinstance(const_speed_cfg, dict):
                    lookup_keys = [
                        j + 1,
                        f"vehicle_{j+1}",
                        str(j + 1),
                        j,
                        str(j),
                    ]
                    for k in lookup_keys:
                        if k in const_speed_cfg:
                            desired_kmh = const_speed_cfg[k]
                            break

                # 2) From parsed routes XML: attribute 'vehicle_constant_speeds_kmh'
                if desired_kmh is None:
                    speeds_from_xml = getattr(self.config, 'vehicle_constant_speeds_kmh', None)
                    if isinstance(speeds_from_xml, list):
                        orig_idx_map = getattr(self, '_vehicle_active_index_map', None)
                        pick_idx = j
                        if isinstance(orig_idx_map, list) and j < len(orig_idx_map):
                            pick_idx = orig_idx_map[j]
                        if pick_idx < len(speeds_from_xml):
                            desired_kmh = speeds_from_xml[pick_idx]

                # 3) From routes XML explicit attribute on config (if any other form)

                if desired_kmh is not None:
                    vm.set_constant_speed_kmh(float(desired_kmh))
                    print(f"Set constant speed for vehicle_{j+1} to {float(desired_kmh)} km/h (yaml={const_speed_cfg if isinstance(const_speed_cfg, dict) else 'n/a'}, routes_xml={getattr(self.config, 'vehicle_constant_speeds_kmh', None)})")
            except Exception as _e:
                print(f"Warning: failed to set constant speed for vehicle_{j+1}: {_e}")
            self.airv2x_agent.register_agent_manager(vm)
            self.airv2x_agent.set_global_plan_agent(vm, self.gps_route[j], route)
            self.agent_dict[veh_name] = vm
            last += 1
            
        return last - 1

    def _create_rsu_manager(self, wp, 
                            idx: int,
                            config: dict = None):
        """
        Create an RSU manager. Each RSU must provide exactly one waypoint; we use that
        position to anchor to the closest traffic light (consistent with previous code).
        """
        # Accept either 'waypoints': [ {...} ] or a single 'waypoint': {...}
        waypoints = wp['waypoints']
        name = wp['name']
        
        if not waypoints or len(waypoints) != 1:
            raise AssertionError("Each RSU must provide exactly ONE waypoint.")
        loc = self._as_location(waypoints[0])

        # Use nearest traffic light as the RSU's underlying actor
        rsu_actor, dist = self._closest_traffic_light(loc)
        if rsu_actor is None:
            raise RuntimeError("No traffic light found near RSU waypoint.")
        if dist > 20.0:
            print(f"WARNING: Closest traffic light to RSU_{idx} is {dist:.2f}m away.")

        rm = RSUManager(
            rsu=rsu_actor,
            carla_map=CarlaDataProvider.get_map(),
            config=config.agent_config['rsu'],
            comm_manager=self.comm_manager
        )
        self.airv2x_agent.register_agent_manager(rm)
        self.agent_dict[name] = rm

    def _create_drone_manager(self, 
                              drone_spec: dict, 
                              idx: int,
                              config: dict = None):
        """
        Create a Drone manager. If mode == 'escort', it spawns above the vehicle with
        the given escort_id.
        """
        
        # List[{'waypoints','mode','escort_id'}]
        
        mode = str(drone_spec['mode']).lower()
        assert mode in ('hover', 'patrol', 'escort'), f"Drone mode '{mode}' is not supported."
        altitude_offset = float(drone_spec.get('altitude', 0.0))  # only used for escort; default 0
        world = CarlaDataProvider.get_world()

        # Derive spawn transform
        spawn_tf = None
        # if str(mode).lower() == 'escort':
        #     escort_id = int(drone_spec.get('escort_id', 1))
        #     escort_key = f"vehicle_{escort_id}"
        #     if escort_key not in self.agent_dict:
        #         raise RuntimeError(f"Escort vehicle '{escort_key}' not found.")
        #     escort_vehicle = self.agent_dict[escort_key].vehicle if hasattr(self.agent_dict[escort_key], 'vehicle') else self.agent_dict[escort_key]
        #     base_tf = escort_vehicle.get_transform()
        #     base_tf.location.z += altitude
        #     spawn_tf = base_tf
        # else:
        # default: spawn on the first provided waypoint
        wp_tf = None
        if 'waypoints' in drone_spec and isinstance(drone_spec['waypoints'], list) and len(drone_spec['waypoints']) > 0:
            wp_tf = self._as_transform(drone_spec['waypoints'][0], align_to_map=False)
        if wp_tf is None:
            raise RuntimeError("Drone spawn requires either 'waypoints'.")
        spawn_tf = wp_tf
        # For non-escort modes, respect the waypoint Z/height directly (no extra lift)
        if 'height' in drone_spec:
            try:
                spawn_tf.location.z = float(drone_spec['height'])
            except Exception:
                spawn_tf.location.z = spawn_tf.location.z
        # If an explicit altitude offset was provided for escort, apply it (escort not currently enabled)
        if mode == 'escort':
            spawn_tf.location.z += altitude_offset

        # For now, represent the drone as a CARLA actor (placeholder) and optionally sync with AirSim pose
        bp = world.get_blueprint_library().find('sensor.other.collision')
        drone_actor = world.try_spawn_actor(bp, spawn_tf)
        if drone_actor is None:
            drone_actor = world.spawn_actor(bp, spawn_tf)

        name = drone_spec['name']
        # Optional: set AirSim vehicle pose to mirror CARLA actor
        try:
            if self.airsim_client is not None:
                pose = airsim.Pose(convert_carla_to_airsim(spawn_tf.location),
                                   airsim.to_quaternion(
                                       math.radians(spawn_tf.rotation.roll),
                                       math.radians(spawn_tf.rotation.pitch),
                                       math.radians(spawn_tf.rotation.yaw)))
                self.airsim_client.simSetVehiclePose(pose, ignore_collision=True, vehicle_name=name)
        except Exception as _e:
            raise RuntimeError(f"Failed to set AirSim vehicle pose for drone '{name}': {_e}")
        
        # deep copy the config
        drone_config = deepcopy(config.agent_config['drone'])
        
        drone_config['planning_config'] = {
            "mode": mode,
            "height": drone_spec['height'],
        }
        
        if mode == 'patrol':
            drone_config['planning_config'].update({
                "patrol_radius": drone_spec['patrol_radius'],
                # /* Lines 1983-2020 omitted */
            })
        
        dm = DroneManager(
            airsim_client=self.airsim_client,
            drone_name=name,
            drone=drone_actor,
            mode=mode,
            carla_map=CarlaDataProvider.get_map(),
            config=drone_config,
            comm_manager=self.comm_manager,
            attached_vehicle=self.agent_dict.get(f"vehicle_{drone_spec.get('escort_id', -1)}").vehicle
                if mode == 'escort' and self.agent_dict.get(f"vehicle_{drone_spec.get('escort_id', -1)}") is not None
                else None
        )
        self.airv2x_agent.register_agent_manager(dm)
        self.agent_dict[name] = dm

    def create_agent_managers(self, config):
        """
        Public entry to create all requested agents and populate self.agent_dict
        with keys like 'vehicle_1', 'rsu_1', 'drone_1', etc.
        """
        # if not self.scenario_parameter or 'scenario' not in self.scenario_parameter:
        #     return
        # agent_list = self.scenario_parameter['scenario'].get('agent_list', [])
        # if not agent_list:
        #     return     
        world = CarlaDataProvider.get_world()
           
        veh_traj = self.config.vehicle_trajectory if hasattr(config, 'vehicle_trajectory') else []
        # List[carla.Location]
        rsu_spawns = self.config.rsu_spawns if hasattr(config, 'rsu_spawns') else []
        # List[{'waypoints','mode','escort_id'}]
        drone_specs = self.config.drone_specs if hasattr(config, 'drone_specs') else []

        try:
            if drone_specs:
                print(f"[Scenario] Using {len(drone_specs)} drone specs from routes.xml")
                for idx, ds in enumerate(drone_specs[:3]):
                    w = ds.get('waypoints', [])
                    first_wp = w[0] if w else None
                    print(f"  Drone[{idx}] mode={ds.get('mode')} name={ds.get('name')} first_wp={first_wp}")
            else:
                print("[Scenario] No drones specified in routes.xml")
        except Exception:
            pass
        

        type_counters = {'vehicle': 0, 'rsu': 0, 'drone': 0}
        
        
        type_counters['vehicle'] = \
            self._spawn_vehicles_from_route(veh_traj, 
                                            type_counters['vehicle'] + 1,
                                            config=config
                                            )
        
        if CarlaDataProvider.is_sync_mode():
            world.tick()
        else:
            world.wait_for_tick()
        
        for rsu_wp in rsu_spawns:
            type_counters['rsu'] += 1
            self._create_rsu_manager(rsu_wp, 
                                     type_counters['rsu'], 
                                     config=config)
            
            if CarlaDataProvider.is_sync_mode():
                world.tick()
            else:
                world.wait_for_tick()
                
        for drone_spec in drone_specs:
            type_counters['drone'] += 1
            self._create_drone_manager(drone_spec, 
                                       type_counters['drone'],
                                        config=config)
            
            if CarlaDataProvider.is_sync_mode():
                world.tick()
            else:
                world.wait_for_tick()

    
        assert type_counters['vehicle'], "No vehicles spawned from the route."
    