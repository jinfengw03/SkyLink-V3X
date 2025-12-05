# -*- coding: utf-8 -*-
"""
Utilize scenario manager to manage CARLA simulation construction. This script
is used for carla simulation only, and if you want to manage the Co-simulation,
please use cosim_api.py.
"""
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

import math
import random
import sys
import json
import time
from datetime import datetime
from random import shuffle
from omegaconf import OmegaConf
from omegaconf.listconfig import ListConfig
from skylink_v2x.carla_helper import OBJECT_CONFIG

import carla
import airsim
import numpy as np

from agents.vehicle_manager import VehicleManager
from agents.drone_manager import DroneManager
from agents.rsu_manager import RSUManager
# from opencda.core.common.cav_world import CavWorld
from communication.communication_manager import CommunicationManager
from data_collection.data_collector import DataCollector
from data_collection.data_logger import DataLogger
from skylink_v2x.core.evaluation_stack.evaluation_manager import EvaluationManager
from utils.utils import \
    convert_carla_to_airsim, convert_airsim_to_carla, convert_airsim_quaternion_to_carla_rotation, load_customized_world

import math
import random
import numpy as np
import carla
from random import shuffle
from skylink_v2x.utils import dis_2d


class ScenarioManager:
    """
    The manager that controls simulation construction, backgound traffic
    generation and CAVs spawning.

    Parameters
    ----------
    scenario_params : dict
        The dictionary contains all simulation configurations.

    town : str
        Town name if not using customized map, eg. 'Town06'.

    apply_ml : bool
        Whether need to load dl/ml model(pytorch required) in this simulation.
        
    carla_version : str
        CARLA simulator version, it currently supports 0.9.11 and 0.9.12
        
    xodr_path : str
        The xodr file to the customized map, default: None.
        
    port : int
        The port number for the CARLA client, default: None.
        
    cav_world : CavWorld
        The connect autonomous vehicle worldspace
        
    eval: bool
        Whether to evaluate the closed-loop performance of the scenario.
        If True, it will use the evaluation metrics defined in the scenario
        configuration.
        

    Attributes
    ----------
    
    @TODO
    
    """

    def __init__(self, 
                 scenario_params,
                 apply_ml,
                 carla_version,
                 xodr_path=None,
                 port=None,
                 cav_world=None,
                 eval_config=dict()):
        
        self.timestamp = 0
        town = scenario_params['world']['town']
        self.scenario_params = scenario_params
        self.carla_version = carla_version

        simulation_config = scenario_params['world']

        # set random seed if stated
        if 'seed' in simulation_config:
            np.random.seed(simulation_config['seed'])
            random.seed(simulation_config['seed'])

        self.client = \
            carla.Client('localhost', port if port else simulation_config['client_port'])
        self.client.set_timeout(10.0)
        
        if xodr_path:
            self.carla_world = load_customized_world(xodr_path, self.client)
        elif town:
            try:
                self.carla_world = self.client.load_world(town)
            except RuntimeError:
                print(
                    f"%s is not found in your CARLA repo! "
                    f"Please download all town maps to your CARLA "
                    f"repo!" % town)
        else:
            self.carla_world = self.client.get_world()

        if not self.carla_world:
            sys.exit('World loading failed')

        self.origin_settings = self.carla_world.get_settings()
        new_settings = self.carla_world.get_settings()
        self.carla_world_delta_seconds = simulation_config['fixed_delta_seconds']
        if simulation_config['sync_mode']:
            new_settings.synchronous_mode = True
            new_settings.fixed_delta_seconds = self.carla_world_delta_seconds
        else:
            sys.exit(
                'ERROR: Current version only supports sync simulation mode')

        self.carla_world.apply_settings(new_settings)

        # set weather
        weather = self.set_weather(simulation_config['weather'])
        self.carla_world.set_weather(weather)

        # Define probabilities for each type of blueprint
        self.use_multi_class_bp = scenario_params["blueprint"][
            'use_multi_class_bp'] if 'blueprint' in scenario_params else False
        if self.use_multi_class_bp:
            # bbx/blueprint meta
            with open(scenario_params['blueprint']['bp_meta_path']) as f:
                self.bp_meta = json.load(f)
            self.bp_class_sample_prob = scenario_params['blueprint'][
                'bp_class_sample_prob']

            # normalize probability
            self.bp_class_sample_prob = {
                k: v / sum(self.bp_class_sample_prob.values()) for k, v in
                self.bp_class_sample_prob.items()}

        self.cav_world = cav_world
        self.carla_map = self.carla_world.get_map()
        self.apply_ml = apply_ml
        
        # Initialize communication manager (for V2X simulation)
        self.comm_manager = CommunicationManager(scenario_params['communication'])
        
        # Initialize data collector and logger (for data recording)
        comm_config = scenario_params.get('communication', {})
        enable_recording = getattr(comm_config, 'enable_recording', False)
        data_logger_config = getattr(comm_config, 'data_logger', None)
        
        self.data_collector = DataCollector() if enable_recording else None
        self.data_logger = None
        
        if enable_recording and data_logger_config is not None:
            self.start_time = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
            self.data_logger = DataLogger(data_logger_config, scenario_params, self.start_time)
            self.log_timestep = 0
            self.save_freq = getattr(comm_config, 'save_freq', 1)
        
        self.eval_manager = EvaluationManager(self.carla_world, config=eval_config)
        self.init_drone()
        
    def init_drone(self):
        # Initialize AirSim client for drone control.
        self.airsim_client = airsim.MultirotorClient(ip="127.0.0.1", port=41451)
        self.airsim_client.confirmConnection()
        self.airsim_client.reset()
        self.airsim_client.simPause(True)
        # self.DRONE_GROUND_SHIFT: float = 5.0     # meters TODO: make this to a config

    @staticmethod
    def set_weather(weather_settings):
        """
        Set CARLA weather params.

        Parameters
        ----------
        weather_settings : dict
            The dictionary that contains all parameters of weather.

        Returns
        -------
        The CARLA weather setting.
        """
        weather = carla.WeatherParameters(
            sun_altitude_angle=weather_settings['sun_altitude_angle'],
            cloudiness=weather_settings['cloudiness'],
            precipitation=weather_settings['precipitation'],
            precipitation_deposits=weather_settings['precipitation_deposits'],
            wind_intensity=weather_settings['wind_intensity'],
            fog_density=weather_settings['fog_density'],
            fog_distance=weather_settings['fog_distance'],
            fog_falloff=weather_settings['fog_falloff'],
            wetness=weather_settings['wetness']
        )
        return weather
    
    def create_agent_managers(self):
        self.agent_dict = dict()
        for i, agent_config in enumerate(self.scenario_params['scenario']['agent_list']):
            if agent_config.type == 'vehicle':
                agent_config = OmegaConf.merge(self.scenario_params['agent_base']['vehicle'], agent_config)
                agent_manager = self.create_vehicle_manager(agent_config)
            elif agent_config.type == 'rsu':
                agent_config = OmegaConf.merge(self.scenario_params['agent_base']['rsu'], agent_config)
                agent_manager = self.create_rsu_manager(agent_config)
                pass
            elif agent_config.type == 'drone':
                agent_config = OmegaConf.merge(self.scenario_params['agent_base']['drone'], agent_config)
                agent_manager = self.create_drone_manager(agent_config)
            else:
                raise ValueError('Unknown agent type. Currently only support vehicle, rsu and drone.')
            if agent_config.name in self.agent_dict:
                raise ValueError(f"Duplicated agent name: {agent_config.name}.")
            self.agent_dict[agent_config.name] = agent_manager
            
            # Register agent with data collector if recording is enabled
            if self.data_collector is not None:
                self.data_collector.register_agent(agent_manager.get_id(), agent_manager.type)
        
        return self.agent_dict
            
    def create_vehicle_manager(self, agent_config):
        
        location = carla.Location(
                    x=agent_config['spawn_position'][0],
                    y=agent_config['spawn_position'][1],
                    z=agent_config['spawn_position'][2])
        way_point = self.carla_map.get_waypoint(location).transform
        rotation = carla.Rotation(
            way_point.rotation.pitch,
            way_point.rotation.yaw,
            way_point.rotation.roll)
        spawn_transform = carla.Transform(location, rotation)
        default_model = 'vehicle.lincoln.mkz2017' \
            if self.carla_version == '0.9.11' else 'vehicle.lincoln.mkz_2017'
        bp = self.carla_world.get_blueprint_library().find(default_model)
        vehicle = self.carla_world.spawn_actor(bp, spawn_transform)
        vehicle_manager = VehicleManager(
            vehicle = vehicle,
            carla_map = self.carla_map,
            config = agent_config,
            comm_manager = self.comm_manager)
        self.carla_world.tick()
        destination = carla.Location(x=agent_config['destination'][0],
                                         y=agent_config['destination'][1],
                                         z=agent_config['destination'][2])
        vehicle_manager.set_destination(
            vehicle_manager.vehicle.get_location(),
            destination,
            clean=True)
        return vehicle_manager
    
    def create_drone_manager(self, agent_config):
        mode = agent_config['planning_config']['mode']
        drone_blueprint = self.carla_world.get_blueprint_library().find('sensor.other.collision') # TODO: Replace with actual drone blueprint
        # static.prop.shoppingcart
        if mode == 'escort':
            attached_vehicle = self.agent_dict[agent_config['attached_vehicle']].vehicle
        else:
            attached_vehicle = None
        spawn_transform = carla.Transform(
            carla.Location(
                x=agent_config['spawn_position'][0],
                y=agent_config['spawn_position'][1],
                z=agent_config['spawn_position'][2]),
            carla.Rotation(
                pitch=agent_config['spawn_position'][5],
                yaw=agent_config['spawn_position'][4],
                roll=agent_config['spawn_position'][3]))
        drone = self.carla_world.spawn_actor(drone_blueprint, spawn_transform)
        pose = airsim.Pose(convert_carla_to_airsim(spawn_transform.location),
                   airsim.to_quaternion(
                       math.radians(spawn_transform.rotation.roll),
                       math.radians(spawn_transform.rotation.pitch),
                       math.radians(spawn_transform.rotation.yaw)))
        self.airsim_client.simSetVehiclePose(pose, ignore_collision=True, vehicle_name=agent_config['name'])
        drone_manager = DroneManager(
            airsim_client = self.airsim_client,
            drone_name = agent_config['name'],  
            drone = drone,
            mode = mode,
            carla_map = self.carla_map,
            config = agent_config,
            comm_manager = self.comm_manager,
            attached_vehicle=attached_vehicle)
        self.carla_world.tick()
        return drone_manager
    
    
    def create_rsu_manager(self, agent_config):
        # Parse spawn position from config
        spawn_location = carla.Location(
            x=agent_config['spawn_position'][0],
            y=agent_config['spawn_position'][1],
            z=agent_config['spawn_position'][2])
        
        # Find the closest traffic light to the specified spawn position
        all_traffic_lights = self.carla_world.get_actors().filter('traffic.traffic_light')
        
        closest_traffic_light = None
        min_distance = float('inf')
        
        for traffic_light in all_traffic_lights:
            distance = spawn_location.distance(traffic_light.get_location())
            if distance < min_distance:
                min_distance = distance
                closest_traffic_light = traffic_light
        
        # Check if any traffic light was found
        if closest_traffic_light is None:
            print(f"ERROR: No traffic light found for RSU {agent_config['name']}.")
            return None
        
        # Warning if the closest traffic light is more than 20m away
        if min_distance > 20.0:
            print(f"WARNING: Closest traffic light for RSU {agent_config['name']} is {min_distance:.2f}m away from specified spawn point.")
        
        # Create RSU manager with the closest traffic light
        rsu_manager = RSUManager(
            rsu=closest_traffic_light,
            carla_map=self.carla_map,
            config=agent_config,
            comm_manager=self.comm_manager)
        
        self.carla_world.tick()
        return rsu_manager

        

    def spawn_vehicles_by_list(self, tm, traffic_config, bg_list):
        """
        Spawn the traffic vehicles by the given list.

        Parameters
        ----------
        tm : carla.TrafficManager
            Traffic manager.

        traffic_config : dict
            Background traffic configuration.

        bg_list : list
            The list contains all background traffic.

        Returns
        -------
        bg_list : list
            Update traffic list.
        """
        blueprint_library = self.carla_world.get_blueprint_library()
        if self.use_multi_class_bp:
            label_list = list(self.bp_class_sample_prob.keys())
            prob = [self.bp_class_sample_prob[itm] for itm in label_list]
        else:
            ego_vehicle_random_list = [] # list of carla blueprint objects
            for bp_config in OBJECT_CONFIG.get_all_vehicles():
                ego_vehicle_random_list.extend([blueprint_library.find(bp) for bp in bp_config.blueprints])

        for i, vehicle_config in enumerate(traffic_config['vehicle_list']):
            spawn_transform = carla.Transform(
                carla.Location(
                    x=vehicle_config['spawn_position'][0],
                    y=vehicle_config['spawn_position'][1],
                    z=vehicle_config['spawn_position'][2]),
                carla.Rotation(
                    pitch=vehicle_config['spawn_position'][5],
                    yaw=vehicle_config['spawn_position'][4],
                    roll=vehicle_config['spawn_position'][3]))

            if self.use_multi_class_bp:
                label = np.random.choice(label_list, p=prob)
                ego_vehicle_random_list = [blueprint_library.find(bp) for bp in OBJECT_CONFIG.get_by_name(label).blueprints]
                
            ego_vehicle_bp = random.choice(ego_vehicle_random_list)

            if ego_vehicle_bp.has_attribute("color"):
                color = random.choice(ego_vehicle_bp.get_attribute('color').recommended_values)
                ego_vehicle_bp.set_attribute('color', color)
            
            vehicle = self.carla_world.spawn_actor(ego_vehicle_bp, spawn_transform)
            vehicle.set_autopilot(True, 8000)

            if 'vehicle_speed_perc' in vehicle_config:
                tm.vehicle_percentage_speed_difference(
                    vehicle, vehicle_config['vehicle_speed_perc'])
            tm.auto_lane_change(vehicle, traffic_config['auto_lane_change'])

            bg_list.append(vehicle)
        return bg_list
    
    def fine_exact_blueprint(self, bp_lib, bp):
        """
        Fine the exact blueprint name from the given blueprint.

        Parameters
        ----------
        bp : str
            The blueprint name.

        Returns
        -------
        str
            The exact blueprint.
        """
        if bp.endswith('.*'):
            bp = bp_lib.filter(bp)
        else:
            bp = [bp_lib.find(bp)]
        return bp
    
    
    def is_too_close(self, loc: carla.Location, threshold: float=10) -> bool:
        """Return True if loc is closer than threshold to any actor in bg_list."""
        for actor in self.carla_world.get_actors():
            # print(actor.get_location().distance(loc))
            try:
                if dis_2d(actor.get_location(), loc) < threshold:
                    return True
            except Exception:
                import traceback; traceback.print_exc()
                import pdb; pdb.set_trace()
                continue
        return False
    


    def spawn_agents_by_range(self, tm, traffic_config, bg_list=None):
        """
        Wrapper function to spawn all types of agents based on their configured ranges.
        
        Parameters
        ----------
        traffic_config : dict
            Configuration containing ranges and settings for different agent types.
        bg_list : list, optional
            List to store spawned background agents.
            
        Returns
        -------
        bg_list : list
            Updated list containing all spawned agents.
        """
        if bg_list is None:
            bg_list = []
        
        # Spawn each type of agent using their specific spawn functions
        if 'vehicle_range' in traffic_config:
            bg_list = self.spawn_vehicle_by_range(tm, traffic_config, bg_list)
        
        if 'walker_range' in traffic_config:
            bg_list = self.spawn_walker_by_range(tm, traffic_config, bg_list)
        
        if 'other_range' in traffic_config:
            bg_list = self.spawn_others_by_range(traffic_config, bg_list)
        
        return bg_list

    def spawn_vehicle_by_range(self, tm, traffic_config, bg_list):
        """
        Spawn the traffic vehicles by the given range.

        Parameters
        ----------
        tm : carla.TrafficManager
            Traffic manager.

        traffic_config : dict
            Background traffic configuration.

        bg_list : list
            The list contains all background traffic.

        Returns
        -------
        bg_list : list
            Update traffic list.
        """
        blueprint_library = self.carla_world.get_blueprint_library()
        if self.use_multi_class_bp:
            label_list = list(self.bp_class_sample_prob.keys())
            prob = [self.bp_class_sample_prob[itm] for itm in label_list]
        else:
            ego_vehicle_random_list = [] # list of carla blueprint objects
            for bp_config in OBJECT_CONFIG.get_all_vehicles():
                for bp in bp_config.blueprints:
                    ego_vehicle_random_list.extend(self.fine_exact_blueprint(blueprint_library, bp))

        spawn_ranges = traffic_config['vehicle_range']
        spawn_set = set()
        spawn_num = 0

        for spawn_range in spawn_ranges:
            spawn_num += spawn_range[6]
            x_min, x_max, y_min, y_max = \
                math.floor(spawn_range[0]), math.ceil(spawn_range[1]), \
                math.floor(spawn_range[2]), math.ceil(spawn_range[3])

            for x in range(x_min, x_max, int(spawn_range[4])):
                for y in range(y_min, y_max, int(spawn_range[5])):
                    location = carla.Location(x=x, y=y, z=0.3)
                    way_point = self.carla_map.get_waypoint(location).transform

                    spawn_set.add((way_point.location.x,
                                way_point.location.y,
                                way_point.location.z,
                                way_point.rotation.roll,
                                way_point.rotation.yaw,
                                way_point.rotation.pitch))
                    
        count = 0
        spawn_list = list(spawn_set)
        shuffle(spawn_list)

        while count < spawn_num:
            if len(spawn_list) == 0:
                break

            coordinates = spawn_list[0]
            spawn_list.pop(0)

            spawn_transform = carla.Transform(carla.Location(x=coordinates[0],
                                                            y=coordinates[1],
                                                            z=coordinates[2] + 0.3),
                                            carla.Rotation(roll=coordinates[3],
                                                            yaw=coordinates[4],
                                                            pitch=coordinates[5]))
            
            if self.is_too_close(spawn_transform.location):
                continue

            if self.use_multi_class_bp:
                label = np.random.choice(label_list, p=prob)
                ego_vehicle_random_list = [blueprint_library.find(bp) for bp in OBJECT_CONFIG.get_by_name(label).blueprints]
                
            ego_vehicle_bp = random.choice(ego_vehicle_random_list)

            if ego_vehicle_bp.has_attribute("color"):
                color = random.choice(ego_vehicle_bp.get_attribute('color').recommended_values)
                ego_vehicle_bp.set_attribute('color', color)

            vehicle = self.carla_world.try_spawn_actor(ego_vehicle_bp, spawn_transform)

            if not vehicle:
                continue
            
            # Set vehicles to autopilot
            vehicle.set_autopilot(True, 8000)
            tm.auto_lane_change(vehicle, traffic_config['auto_lane_change'])

            if 'ignore_lights_percentage' in traffic_config:
                tm.ignore_lights_percentage(vehicle,
                                            traffic_config['ignore_lights_percentage'])

            # Each vehicle has slightly different speed
            tm.vehicle_percentage_speed_difference(
                vehicle,
                traffic_config['global_speed_perc'] + random.randint(-30, 30))

            bg_list.append(vehicle)
            count += 1

        return bg_list


    #TODO: Current has bugs. The spawned walkers are not moving and spawn on the wrong place. Will be fixed in the later version.
    def spawn_walker_by_range(self, tm, traffic_config, bg_list):
        """
        Spawn walker agents on sidewalks or pedestrian crossings.
        
        Parameters
        ----------
        tm : carla.TrafficManager
            Traffic manager.
        
        traffic_config : dict
            Background traffic configuration.
        
        bg_list : list
            The list contains all background traffic.
        
        Returns
        -------
        bg_list : list
            Updated traffic list.
        """
        blueprint_library = self.carla_world.get_blueprint_library()
        
        # Get pedestrian blueprints
        # pedestrian_bps = blueprint_library.filter("walker.pedestrian.*")
        # pedestrian_random_list = [bp for bp in pedestrian_bps]
        pedestrian_random_list = [] # list of carla blueprint objects
        for bp_config in OBJECT_CONFIG.get_all_walkers():
            pedestrian_random_list.extend([self.fine_exact_blueprint(blueprint_library, bp) for bp in bp_config.blueprints])
        pedestrian_random_list = [] # list of carla blueprint objects
        for bp_config in OBJECT_CONFIG.get_all_walkers():
            for bp in bp_config.blueprints:
                pedestrian_random_list.extend(self.fine_exact_blueprint(blueprint_library, bp))
                    
        spawn_ranges = traffic_config['walker_range']
        spawn_set = set()
        spawn_num = 0
        
        for spawn_range in spawn_ranges:
            spawn_num += spawn_range[6]
            x_min, x_max, y_min, y_max = \
                math.floor(spawn_range[0]), math.ceil(spawn_range[1]), \
                math.floor(spawn_range[2]), math.ceil(spawn_range[3])
                
            for x in range(x_min, x_max, int(spawn_range[4])):
                for y in range(y_min, y_max, int(spawn_range[5])):
                    location = carla.Location(x=x, y=y, z=0.3)
                    # Get waypoint specifically on sidewalk or pedestrian crossing
                    way_point = self.carla_map.get_waypoint(
                        location, 
                        project_to_road=False,
                        lane_type=(carla.LaneType.Sidewalk | carla.LaneType.Shoulder)
                    )
                    
                    if way_point:
                        spawn_set.add((way_point.transform.location.x,
                                    way_point.transform.location.y,
                                    way_point.transform.location.z,
                                    way_point.transform.rotation.roll,
                                    way_point.transform.rotation.yaw,
                                    way_point.transform.rotation.pitch))
        
        count = 0
        spawn_list = list(spawn_set)
        shuffle(spawn_list)
        
        # Lists to store controllers and actual walker actors
        walker_controller_list = []
        walker_list = []
        
        while count < spawn_num:
            if len(spawn_list) == 0:
                break
                
            coordinates = spawn_list[0]
            spawn_list.pop(0)
            
            spawn_transform = carla.Transform(carla.Location(x=coordinates[0],
                                                            y=coordinates[1],
                                                            z=coordinates[2] + 0.3),
                                            carla.Rotation(roll=coordinates[3],
                                                            yaw=coordinates[4],
                                                            pitch=coordinates[5]))
            
            if self.is_too_close(spawn_transform.location):
                continue
            
            walker_bp = random.choice(pedestrian_random_list)
            
            # Set random attributes
            if walker_bp.has_attribute("is_invincible"):
                walker_bp.set_attribute("is_invincible", "false")
            if walker_bp.has_attribute("speed"):
                walker_bp.set_attribute("speed", str(random.uniform(0.8, 1.5)))
            
            # Try to spawn the walker
            walker = self.carla_world.try_spawn_actor(walker_bp, spawn_transform)
            
            if not walker:
                continue
                
            
            walker_list.append(walker)
            bg_list.append(walker)
            count += 1
            
            
            # Start walker behavior - random walking
            # Spawn walker controller
            controller_bp = blueprint_library.find('controller.ai.walker')
            controller = self.carla_world.spawn_actor(controller_bp, carla.Transform(), walker)
            walker_controller_list.append(controller)
            
        for controller in walker_controller_list:
            # Start the controller
            controller.start()
            destination = self.carla_world.get_random_location_from_navigation()
            controller.go_to_location(destination)
    
        return bg_list



    def spawn_others_by_range(self, traffic_config, bg_list):
        """
        Spawn other static objects in the world.
        
        Parameters
        ----------
        traffic_config : dict
            Background traffic configuration.
        
        bg_list : list
            The list contains all background traffic.
        
        Returns
        -------
        bg_list : list
            Updated traffic list.
        """
        blueprint_library = self.carla_world.get_blueprint_library()
        
        # Get blueprints for static objects (props, etc.)
        # This could be customized based on your specific requirements
        # static_bp_filters = ["static.prop.*"]
        # static_bps = []
        
        # for filter_name in static_bp_filters:
        #     static_bps.extend([bp for bp in blueprint_library.filter(filter_name)])
        
        static_bps_random_list = [] # list of carla blueprint objects
        for bp_config in OBJECT_CONFIG.get_all_others():
            for bp in bp_config.blueprints:
                static_bps_random_list.extend(self.fine_exact_blueprint(blueprint_library, bp))
        
        spawn_ranges = traffic_config['other_range']
        spawn_set = set()
        spawn_num = 0
        
        for spawn_range in spawn_ranges:
            spawn_num += spawn_range[6]
            x_min, x_max, y_min, y_max = \
                math.floor(spawn_range[0]), math.ceil(spawn_range[1]), \
                math.floor(spawn_range[2]), math.ceil(spawn_range[3])
                
            for x in range(x_min, x_max, int(spawn_range[4])):
                for y in range(y_min, y_max, int(spawn_range[5])):
                    location = carla.Location(x=x, y=y, z=0.3)
                    # Objects can be on road or sidewalk
                    way_point = self.carla_map.get_waypoint(location, project_to_road=False)
                    
                    if way_point:
                        spawn_set.add((way_point.transform.location.x,
                                    way_point.transform.location.y,
                                    way_point.transform.location.z,
                                    way_point.transform.rotation.roll,
                                    way_point.transform.rotation.yaw,
                                    way_point.transform.rotation.pitch))
        
        count = 0
        spawn_list = list(spawn_set)
        shuffle(spawn_list)
        
        
        while count < spawn_num:
            if len(spawn_list) == 0:
                break
                
            coordinates = spawn_list[0]
            spawn_list.pop(0)
            
            spawn_transform = carla.Transform(carla.Location(x=coordinates[0],
                                                            y=coordinates[1],
                                                            z=coordinates[2] + 0.3),
                                            carla.Rotation(roll=coordinates[3],
                                                            yaw=coordinates[4],
                                                            pitch=coordinates[5]))
            
            if self.is_too_close(spawn_transform.location):
                continue
            
            static_bp = random.choice(static_bps_random_list)
            
            # Try to spawn the static object
            static_obj = self.carla_world.try_spawn_actor(static_bp, spawn_transform)
            
            if not static_obj:
                continue
            
            # Static objects don't need any controllers or movement logic
            bg_list.append(static_obj)
            count += 1
        
        return bg_list


    def create_traffic_carla(self):
        """
        Create traffic flow.

        Returns
        -------
        tm : carla.traffic_manager
            Carla traffic manager.

        bg_list : list
            The list that contains all the background traffic vehicles.
        """
        print('Spawning CARLA traffic flow.')
        traffic_config = self.scenario_params['carla_traffic_manager']
        tm = self.client.get_trafficmanager()

        tm.set_global_distance_to_leading_vehicle(
            traffic_config['global_distance'])
        tm.set_synchronous_mode(traffic_config['sync_mode'])
        tm.set_osm_mode(traffic_config['set_osm_mode'])
        tm.global_percentage_speed_difference(
            traffic_config['global_speed_perc'])

        bg_list = []

        if isinstance(traffic_config['vehicle_list'], list) or \
                isinstance(traffic_config['vehicle_list'], ListConfig):
            bg_list = self.spawn_vehicles_by_list(tm,
                                                  traffic_config,
                                                  bg_list)

        else:
            bg_list = self.spawn_agents_by_range(tm, traffic_config, bg_list)

        print('CARLA traffic flow generated.')
        return tm, bg_list

    # def tick(self):
    #     """
    #     Tick the server.
    #     """
    #     self.airsim_client.simContinueForTime(self.carla_world_delta_seconds)
    #     time.sleep(self.carla_world_delta_seconds)
    #     self.sync_drone_pos()
    #     self.carla_world.tick()
    
    def tick(self):
        DT = self.carla_world_delta_seconds

        self.airsim_client.simPause(False)  
        self.airsim_client.simContinueForTime(DT) 
        self.airsim_client.simPause(True)
        self.sync_drone_pos()
        
        self.carla_world.tick()
        
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_timestamp()
            self.eval_manager.tick()
        
        # Data logging (if enabled and at correct frequency)
        if self.data_logger is not None and self.timestamp % self.save_freq == 0:
            for agent_id in self.data_collector.get_all_agents():
                self.data_logger.set_path(self.start_time, agent_id, self.log_timestep)
                agent_buffer = self.data_collector.get_agent_buffer(agent_id)
                self.data_logger.save_agent_data(agent_id, agent_buffer)
            self.log_timestep += 1
        
        self.timestamp += 1
        
    def sync_drone_pos(self):
        """
        Sync drone position with the carla world.
        """
        for agent in self.agent_dict.values():
            if agent.type == 'drone':
                drone_pos = self.airsim_client.getMultirotorState(vehicle_name=agent.drone_name).kinematics_estimated
                new_loc = convert_airsim_to_carla(drone_pos.position)
                new_rot = convert_airsim_quaternion_to_carla_rotation(drone_pos.orientation, force_bev=True)
                new_transform = carla.Transform(new_loc, new_rot)
                agent.drone.set_transform(new_transform)
                
        
    def run_step(self):
        """
        Run the simulation step.
        """
        
        #############################
        # Localization & Perception #
        #############################
        
        for agent in self.agent_dict.values():
            loc_data = agent.update_localization()
            perc_data = agent.update_perception()
            
            # Update comm manager with agent position (for range checking)
            if hasattr(self, 'comm_manager') and loc_data is not None:
                self.comm_manager.update_agent_state(
                    agent.get_id(),
                    loc_data.get('position'),
                    loc_data.get('velocity')
                )
            
            # Broadcast to V2X network (for other agents)
            if hasattr(self, 'comm_manager'):
                if loc_data is not None:
                    self.comm_manager.broadcast_localization(agent.get_id(), loc_data)
                if perc_data is not None:
                    self.comm_manager.broadcast_perception(agent.get_id(), perc_data)
            
            # Record for data logging (independent of V2X)
            if self.data_collector is not None:
                if loc_data is not None:
                    self.data_collector.record_localization(agent.get_id(), loc_data)
                if perc_data is not None:
                    self.data_collector.record_perception(agent.get_id(), perc_data)
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.sync_localization()
            self.comm_manager.sync_perception()
            # TODO: Support traking ouputs
            
        localization_outputs = self.comm_manager.get_localization_data()
        perception_outputs = self.comm_manager.get_perception_data()
        # TODO: Support traking ouputs
        
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_localization(localization_outputs)
            self.eval_manager.eval_perception(perception_outputs)
            # TODO: Support traking ouputs
            self.eval_manager.eval_tracking(None)
        
        ###########
        # Mapping #
        ###########
        
        for agent in self.agent_dict.values():
            map_data = agent.update_mapping(localization_data=localization_outputs, 
                                           perception_data=perception_outputs)
            
            # Broadcast mapping to V2X network
            if hasattr(self, 'comm_manager') and map_data is not None:
                self.comm_manager.broadcast_mapping(agent.get_id(), map_data)
            
            # Record for data logging
            if self.data_collector is not None and map_data is not None:
                self.data_collector.record_mapping(agent.get_id(), map_data)
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.sync_mapping()
            
        mapping_outputs = self.comm_manager.get_mapping_data()
        
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_mapping(mapping_outputs)
        
        ############
        # Planning #
        ############
        
        for agent in self.agent_dict.values():
            plan_data = agent.update_planning(localization_data=localization_outputs, 
                                             perception_data=perception_outputs,
                                             mapping_data=mapping_outputs)
            
            # Broadcast planning to V2X network
            if hasattr(self, 'comm_manager') and plan_data is not None:
                self.comm_manager.broadcast_planning(agent.get_id(), plan_data)
            
            # Record for data logging
            if self.data_collector is not None and plan_data is not None:
                self.data_collector.record_planning(agent.get_id(), plan_data)
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.sync_planning()
            
        planning_outputs = self.comm_manager.get_planning_data()
        
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_planning(planning_outputs)
        
        ###########
        # Control #
        ###########
        
        for agent in self.agent_dict.values():
            control_data = agent.update_control(localization_data=localization_outputs,
                                               planning_outputs=planning_outputs)
            
            # Broadcast control to V2X network
            if hasattr(self, 'comm_manager') and control_data is not None:
                self.comm_manager.broadcast_control(agent.get_id(), control_data)
            
            # Record for data logging
            if self.data_collector is not None and control_data is not None:
                self.data_collector.record_control(agent.get_id(), control_data)
        
        for agent in self.agent_dict.values():
            agent.update_safety()

    def destroyActors(self):
        """
        Destroy all actors in the world.
        """

        actor_list = self.carla_world.get_actors()
        for actor in actor_list:
            actor.destroy()

    def close(self):
        """
        Close the simulation environment and clean up resources.
        """
        # Clean up AirSim resources
        try:
            # Disarm all drones
            self.airsim_client.armDisarm(False)
            self.airsim_client.enableApiControl(False)
            self.airsim_client.reset()
        except:
            pass

        # Clean up the communication manager
        try:
            if hasattr(self, 'comm_manager'):
                self.comm_manager.clear_resources()
        except:
            pass
        
        # Clean up the data collector
        try:
            if hasattr(self, 'data_collector') and self.data_collector is not None:
                self.data_collector.clear_all()
        except:
            pass

        # Restore the original CARLA settings
        try:
            self.carla_world.apply_settings(self.origin_settings)
        except:
            pass

        # Force garbage collection
        import gc
        gc.collect()