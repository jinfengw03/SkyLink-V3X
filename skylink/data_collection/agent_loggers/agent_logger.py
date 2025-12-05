# Author: Fengze Yang <fred.yang@utah.edu>

"""
AgentLogger - Base class for agent-specific data loggers.

Architecture (New):
- Reads data from AgentDataBuffer (from DataCollector)
- AgentDataBuffer contains raw autonomy outputs (perception, localization, mapping, etc.)
- No longer depends on CommAgentHelper or CommunicationManager
- Completely decoupled from V2X communication simulation

Data Flow:
    Agent → DataCollector.record_X() → AgentDataBuffer → AgentLogger.save() → Disk
"""

import os
from abc import ABC, abstractmethod
import pickle
import json
import numpy as np

from autonomy.perception.sensors import (
    CameraSensor, LidarSensor, SemanticLidarSensor, DepthSensor, SegmentationCameraSensor
)
from ..utils import (
    get_position_list, save_yaml, save_rgb_image, 
    save_lidar_points, save_semanticlidar_points,
    compute_camera_params, save_mapping_data
)
from autonomy.perception.sensor_transformer import SensorTransformer

class AgentLogger(ABC):
    """
    Abstract base class for agent data loggers (vehicle, drone, RSU).
    
    This class provides common functionality for logging sensor data and
    agent states, with specialized implementations in subclasses.
    
    Now reads data from DataCollector's AgentDataBuffer instead of CommAgentHelper.
    """
    def __init__(self):
        self.data_log = {}
        
    def update_data(self, agent_data_buffer, agent_id):
        """
        Update the data log with the latest sensor and agent state data.
        
        Args:
            agent_data_buffer: AgentDataBuffer instance from DataCollector
            agent_id: Agent identifier
        """
        # Check if localization data exists
        loc_data = agent_data_buffer.get_localization_data()
        if not loc_data:
            print(f"Warning: Agent {agent_id} has no available localization data")
            return
            
        # Get localization data
        try:
            localization_data = loc_data[-1]
        except IndexError:
            print(f"Warning: Agent {agent_id}'s localization data queue is empty or index out of range")
            return
            
        self.data_log['agent_type'] = agent_data_buffer.get_agent_type()
        self.data_log['odometry'] = {
            'ego_pos': get_position_list(localization_data['position']),
            'ego_speed': localization_data['speed_mps'],
        }
        
        # Check if perception data exists
        perception_data = agent_data_buffer.get_perception_data()
        if not perception_data:
            print(f"Warning: Agent {agent_id} has no available perception data")
            return
            
        try:
            perception_raw_data = perception_data[-1]['raw_data']
        except (IndexError, KeyError) as e:
            print(f"Warning: Agent {agent_id}'s perception data is incomplete: {e}")
            return
        
        # Find reference LiDAR sensor
        lidar_sensors = [data for name, data in perception_raw_data.items() 
                         if data['sensor_type'] == LidarSensor.__name__]
        assert len(lidar_sensors) <= 1, (
            "In the current version, LiDAR is used for coordinate transformation, "
            "so there should not be multiple LiDAR sensors."
        )
        
        ref_data = lidar_sensors[0] if len(lidar_sensors) == 1 else None
        
        for sensor_name, sensor_data in perception_raw_data.items():
            if sensor_data['sensor_type'] == CameraSensor.__name__:
                self.data_log[sensor_name] = self._update_camera_data(sensor_data, ref_data)
            elif sensor_data['sensor_type'] == DepthSensor.__name__:
                self.data_log[sensor_name] = self._update_camera_data(sensor_data, ref_data)
            elif sensor_data['sensor_type'] == SegmentationCameraSensor.__name__:
                self.data_log[sensor_name] = self._update_camera_data(sensor_data, ref_data)
            elif sensor_data['sensor_type'] == LidarSensor.__name__:
                self.data_log[sensor_name] = self._update_lidar_data(sensor_data)
            elif sensor_data['sensor_type'] == SemanticLidarSensor.__name__:
                self.data_log[sensor_name] = self._update_semanticlidar_data(sensor_data)
            else:
                print(f"Warning: Unrecognized sensor type {sensor_data['sensor_type']}")

    def save(self, save_folder, agent_data_buffer, agent_id):
        """
        Save agent data to disk.
        
        Args:
            save_folder: Directory path to save data
            agent_data_buffer: AgentDataBuffer instance from DataCollector
            agent_id: Agent identifier
        """
        # Update all data
        self.update_data(agent_data_buffer, agent_id)
        
        # If update failed, data_log will be empty and saving should be skipped
        if not self.data_log:
            print(f"Warning: Agent {agent_id}'s data log is empty, skipping save")
            return
            
        perception_data = agent_data_buffer.get_perception_data()
        if not perception_data:
            print(f"Warning: Agent {agent_id} has no available perception data, skipping saving perception data")
        else:
            try:
                perception_raw_data = perception_data[-1]['raw_data']
                for sensor_name, perception_data in perception_raw_data.items():
                    try:
                        if perception_data['sensor_type'] == CameraSensor.__name__:
                            save_rgb_image(sensor_name, save_folder, perception_data)
                        elif perception_data['sensor_type'] == DepthSensor.__name__:
                            save_rgb_image(sensor_name, save_folder, perception_data)
                        elif perception_data['sensor_type'] == SegmentationCameraSensor.__name__:
                            # Save color viz and id map if available
                            save_rgb_image(sensor_name, save_folder, perception_data)
                            id_map = perception_data.get('id_map', None)
                            if id_map is not None:
                                from skylink_v2x.core.communication_manager.data_logger.utils import save_id_map
                                save_id_map(sensor_name, save_folder, id_map)
                        elif perception_data['sensor_type'] == LidarSensor.__name__:
                            save_lidar_points(sensor_name, save_folder, perception_data)
                        elif perception_data['sensor_type'] == SemanticLidarSensor.__name__:
                            save_semanticlidar_points(sensor_name, save_folder, perception_data)
                        else:
                            print(f"Warning: Unrecognized sensor type {perception_data['sensor_type']}")
                    except Exception as e:
                        print(f"Failed to save sensor {sensor_name} data: {e}")
            except (IndexError, KeyError) as e:
                print(f"Warning: Failed to get raw perception data: {e}")
        
        mapping_data = agent_data_buffer.get_mapping_data()
        if not mapping_data:
            print(f"Warning: Agent {agent_id} has no available mapping data, skipping saving mapping data")
        else:
            try:
                save_mapping_data(mapping_data[-1], save_folder)
            except IndexError as e:
                print(f"Warning: Failed to get mapping data: {e}")
            
        # Save YAML metadata
        metadata = os.path.join(save_folder, f"metadata.pkl")
        # save_yaml(self.data_log, metadata)
        with open(metadata, 'wb') as pf:
            pickle.dump(self.data_log, pf)

        # For drone agents, also save per-frame transforms and BEV metadata for training
        try:
            if self.data_log.get('agent_type', '') == 'drone':
                # ego_pos: [x, y, z, roll, yaw, pitch]
                ego_pos = self.data_log.get('odometry', {}).get('ego_pos', None)
                if ego_pos is not None and len(ego_pos) == 6:
                    T_drone_world = SensorTransformer.cords_to_transform_matrix(ego_pos)
                    T_world_drone = np.linalg.inv(T_drone_world)
                    # Save as .npy for lossless retrieval
                    np.save(os.path.join(save_folder, 'drone_to_world.npy'), T_drone_world)
                    np.save(os.path.join(save_folder, 'world_to_drone.npy'), T_world_drone)

                    # BEV spec: 102.4 m square, 0.4 m resolution -> 256x256 grid
                    size_m = 102.4
                    res_m = 0.4
                    grid = int(size_m / res_m)
                    # Center the BEV on the drone XY; origin is bottom-left of the grid in world coords
                    x0 = float(ego_pos[0]) - size_m / 2.0
                    y0 = float(ego_pos[1]) - size_m / 2.0
                    bev_meta = {
                        'frame': {
                            'reference': 'world',
                            'axes': {'x': '+X world', 'y': '+Y world', 'z': '+Z world'}
                        },
                        'grid_size': [grid, grid],
                        'resolution_m': res_m,
                        'size_m': size_m,
                        'origin_world_xy': [x0, y0],
                        'center_world_xy': [float(ego_pos[0]), float(ego_pos[1])],
                        # Affine for [col, row, 1]^T -> [x_world, y_world, 1]^T
                        'affine_pixel_to_world': [
                            [res_m, 0.0, x0],
                            [0.0, res_m, y0],
                            [0.0, 0.0, 1.0]
                        ]
                    }
                    with open(os.path.join(save_folder, 'bev_meta.json'), 'w') as jf:
                        json.dump(bev_meta, jf, indent=2)
        except Exception as e:
            print(f"Warning: failed to save drone transforms/BEV meta: {e}")
        
    
    def _update_camera_data(self, camera_data, ref_data=None):
        """Update the log for camera sensors."""
        return compute_camera_params(camera_data, ref_data)
    
    def _update_lidar_data(self, lidar_data):
        """Update the log for the LiDAR sensor."""
        if lidar_data is not None:
            trans = lidar_data['trans']
            return {"lidar_pose": get_position_list(trans)}
        else:
            return {}
        
    def _update_semanticlidar_data(self, lidar_data):
        """Update the log for the Semantic LiDAR sensor."""
        if lidar_data is not None:
            trans = lidar_data['trans']
            return {"lidar_pose": get_position_list(trans)}
        else:
            return {}
