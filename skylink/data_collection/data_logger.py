# Author: Fengze Yang <fred.yang@utah.edu>
# License:

"""
DataLogger - Orchestrates saving simulation data to disk.

Architecture (New):
- Reads data from DataCollector's AgentDataBuffer (NOT from CommunicationManager)
- DataCollector records raw, unmodified autonomy stack outputs
- This is completely independent from V2X communication simulation

Usage:
    data_logger = DataLogger(logger_config, scenario_config, start_time)
    data_logger.set_path(start_time, agent_id, timestamp)
    
    # Get data from DataCollector
    agent_buffer = data_collector.get_agent_buffer(agent_id)
    data_logger.save_agent_data(agent_id, agent_buffer)
"""

from datetime import datetime
import os
from .agent_loggers.vehicle_logger import VehicleLogger
from .agent_loggers.drone_logger import DroneLogger
from .agent_loggers.rsu_logger import RSULogger
from skylink_v2x.utils import velocity_to_speed_3d
from .utils import (
    get_position_list, save_yaml, get_extent_list
)
from skylink.scenarios_orchestration.carla_helper import OBJECT_CONFIG
from omegaconf import OmegaConf
import json
import pickle

class DataLogger:
    """
    A class to log data from various sensors and managers.
    
    This class orchestrates the logging of data from different agent types
    (vehicles, drones, RSUs) by delegating to specialized logger classes.
    
    Now reads data from DataCollector's AgentDataBuffer instead of CommAgentHelper.
    """
    def __init__(self, logger_config, scenario_config, start_time):
        self.logger_config = logger_config
        self.vehicle_logger = VehicleLogger()
        self.drone_logger = DroneLogger()
        self.rsu_logger = RSULogger()
        # save scenario_config
        save_path = os.path.join(self.logger_config['data_path'], start_time)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        scenario_config_path = os.path.join(save_path, "scenario_config.yaml")
        # import pdb; pdb.set_trace()
        # scenario_config = OmegaConf.create(scenario_config)
        try:
            OmegaConf.save(config=scenario_config, f=scenario_config_path)
        except Exception as e:
            scenario_config.save(scenario_config_path)
    
    def save_objects(self, detected_objects):
        obj_dict = {}

        for obj in detected_objects:
            actor = obj['actor']
            actor_id = actor.id
            trans = actor.get_transform()
            bbox = actor.bounding_box #TODO: some objects such as traffic lights do not have bounding box
            extend = bbox.extent 
            speed = velocity_to_speed_3d(actor.get_velocity(), True)

            assert actor_id != -1, "Invalid vehicle id; check perception settings."
            
            obj_dict[actor_id] = {'bp_id': actor.type_id,
                                'location': get_position_list(trans),
                                'center': get_position_list(bbox),
                                'extent': get_extent_list(extend),
                                'class': OBJECT_CONFIG.get_by_blueprint(actor.type_id).class_idx,
                                'speed': speed}
            
        objects_info = os.path.join(self.scene_folder, f"objects.pkl")
        # save_yaml(obj_dict, objects_info)
        with open(objects_info, 'wb') as pf:
            pickle.dump(obj_dict, pf)

    def set_path(self, start_time, agent_id, timestamp):
        """Set the base folder path for saving logs."""
        # current_path = os.path.dirname(os.path.realpath(__file__))
        scene_folder = os.path.join(self.logger_config['data_path'], 
                                   start_time, 
                                   f"timestamp_{timestamp:06d}")

        try:
            agent_num = int(agent_id)
        except (TypeError, ValueError):
            raise ValueError(
                "DataLogger expects numeric agent IDs so folders follow the legacy "
                "agent_000123 pattern; got %r" % (agent_id,)
            )

        folder_name = f"agent_{agent_num:06d}"

        save_folder = os.path.join(scene_folder, folder_name)
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        self.save_folder = save_folder
        self.scene_folder = scene_folder
        
    def save_agent_data(self, agent_id, agent_data_buffer):
        """
        Save data for one agent.
        
        Args:
            agent_id: Agent identifier
            agent_data_buffer: AgentDataBuffer instance from DataCollector
        """
        agent_type = agent_data_buffer.get_agent_type()
        
        if agent_type == 'vehicle':
            self.vehicle_logger.save(self.save_folder, agent_data_buffer, agent_id)
        elif agent_type == 'drone':
            self.drone_logger.save(self.save_folder, agent_data_buffer, agent_id)
        elif agent_type == 'rsu':
            self.rsu_logger.save(self.save_folder, agent_data_buffer, agent_id)
        else:
            raise ValueError(f"Agent type '{agent_type}' not recognized.")
            
    
            
