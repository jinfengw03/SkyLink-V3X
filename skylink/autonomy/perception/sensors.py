
from abc import ABC, abstractmethod
import carla
import weakref
import numpy as np
from skylink.utils.utils import *

class PerceptionSensor(ABC):
    def __init__(self):
        """Initialize sensor with no data."""
        self._sensor = None
        self._data = None
        self._timestamp = None
        self._frame = None

    @staticmethod
    def _parse_pos(sensor_config):
        """Extract (location, rotation) from sensor_config.pos with an explicit order.

        By default we preserve the legacy order used in this file (pitch, yaw, roll)
        to avoid breaking existing configs. If a config provides `pos_order="roll_yaw_pitch"`
        we interpret the angles in that order, which matches SensorTransformer and the
        visibility tooling ([x, y, z, roll, yaw, pitch]).
        """
        pos = getattr(sensor_config, 'pos', None)
        if pos is None or len(pos) != 6:
            raise ValueError("sensor_config.pos must be a 6-element list [x,y,z,*,*,*]")

        order = getattr(sensor_config, 'pos_order', 'pitch_yaw_roll')
        x, y, z = pos[0], pos[1], pos[2]

        if order == 'roll_yaw_pitch':
            roll, yaw, pitch = pos[3], pos[4], pos[5]
        elif order == 'pitch_yaw_roll':
            pitch, yaw, roll = pos[3], pos[4], pos[5]
        else:
            raise ValueError(f"Unsupported pos_order '{order}'. Use 'pitch_yaw_roll' or 'roll_yaw_pitch'.")

        return (x, y, z), (pitch, yaw, roll)

    def spawn(self, world, attach_to, sensor_config):
        """
        Spawn a sensor in CARLA.
        
        Args:
            world (carla.World): The CARLA world instance.
            attach_to (carla.Actor): The actor to attach this sensor to.
            sensor_config: Configuration object/struct for sensor attributes.
        """
        blueprint = self.get_blueprint(world, sensor_config)
        (x, y, z), (pitch, yaw, roll) = self._parse_pos(sensor_config)
        carla_location = carla.Location(x=x, y=y, z=z)
        carla_rotation = carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)
        self._transform = carla.Transform(carla_location, carla_rotation)
        self._sensor = world.spawn_actor(blueprint, self._transform, attach_to=attach_to)
        self.listen()
    
    @abstractmethod
    def get_info(self):
        """Retrieve sensor data (abstract)."""
        pass
        
    @abstractmethod
    def listen(self):
        """Listen to incoming sensor data (abstract)."""
        pass
        
    @abstractmethod
    def get_blueprint(self, world, sensor_config):
        """
        Get the blueprint for the sensor and set its attributes (abstract).
        
        Returns:
            carla.Blueprint: The blueprint object properly configured.
        """
        pass

    @abstractmethod
    def on_data_event(event):
        """Handle incoming sensor data (abstract)."""
        pass
    
    def destroy(self):
        """Destroy the sensor to free resources."""
        if self._sensor is not None:
            self._sensor.destroy()
            self._sensor = None
        self._data = None
        self._timestamp = None
        self._frame = None


class CameraSensor(PerceptionSensor):
    def get_blueprint(self, world, sensor_config):
        blueprint = world.get_blueprint_library().find('sensor.camera.rgb')
        blueprint.set_attribute('fov', str(sensor_config.fov))
        # TODO: make sure is this the correct way to set image size
        # or should we manually resize the image?
        blueprint.set_attribute('image_size_x', str(sensor_config.resolution[0]))
        blueprint.set_attribute('image_size_y', str(sensor_config.resolution[1]))
        return blueprint

    def listen(self):
        """Register a callback to listen for camera images."""
        weak_self = weakref.ref(self)
        self._sensor.listen(
            lambda event: (weak_self() and weak_self().on_data_event(event))
        )

    def on_data_event(self, event):
        image_data = np.array(event.raw_data)
        # TODO: If needed, reshape to (height, width, 4):
        image_data = image_data.reshape((event.height, event.width, 4))
        
        # Take only the first 3 channels (RGB)
        
        self._data = image_data[:, :, :3]
        self._timestamp = event.timestamp
        self._frame = event.frame

    def get_info(self):
        """Return the latest camera data and metadata."""
        
        return {
            'image': self._data,
            'timestamp': self._timestamp,
            'frame': self._frame,
            'sensor_type': 'CameraSensor',
            'trans': self._transform,
            'image_size_x': self._sensor.attributes['image_size_x'],
            'image_size_y': self._sensor.attributes['image_size_y'],
            'fov': self._sensor.attributes['fov'],
        }


class LidarSensor(PerceptionSensor):
    def get_blueprint(self, world, sensor_config):
        blueprint = world.get_blueprint_library().find('sensor.lidar.ray_cast')
        blueprint.set_attribute('upper_fov', str(sensor_config['upper_fov']))
        blueprint.set_attribute('lower_fov', str(sensor_config['lower_fov']))
        blueprint.set_attribute('channels', str(sensor_config['channels']))
        blueprint.set_attribute('range', str(sensor_config['range']))
        blueprint.set_attribute('points_per_second', str(sensor_config['points_per_second']))
        blueprint.set_attribute('rotation_frequency', str(sensor_config['rotation_frequency']))
        blueprint.set_attribute('dropoff_general_rate', str(sensor_config['dropoff_general_rate']))
        blueprint.set_attribute('dropoff_intensity_limit', str(sensor_config['dropoff_intensity_limit']))
        blueprint.set_attribute('dropoff_zero_intensity', str(sensor_config['dropoff_zero_intensity']))
        blueprint.set_attribute('noise_stddev', str(sensor_config['noise_stddev']))
        return blueprint

    def listen(self):
        """Register a callback to listen for Lidar data."""
        weak_self = weakref.ref(self)
        self._sensor.listen(
            lambda event: (weak_self() and weak_self().on_data_event(event))
        )

    def on_data_event(self, event):
        data = np.frombuffer(event.raw_data, dtype=np.float32)
        data = data.reshape((int(data.shape[0] / 4), 4))
        self._data = data
        self._timestamp = event.timestamp
        self._frame = event.frame

    def get_info(self):
        """Return the latest lidar data and metadata."""
        return {
            'points': self._data,
            'timestamp': self._timestamp,
            'frame': self._frame,
            'trans': self._transform,
            'sensor_type': 'LidarSensor',
        }


class SemanticLidarSensor(PerceptionSensor):
    def __init__(self):
        super().__init__()
        self._points = None
        self._obj_tag = None
        self._obj_idx = None
    
    def get_blueprint(self, world, sensor_config):
        blueprint = world.get_blueprint_library().find('sensor.lidar.ray_cast_semantic')
        blueprint.set_attribute('upper_fov', str(sensor_config['upper_fov']))
        blueprint.set_attribute('lower_fov', str(sensor_config['lower_fov']))
        blueprint.set_attribute('channels', str(sensor_config['channels']))
        blueprint.set_attribute('range', str(sensor_config['range']))
        blueprint.set_attribute('points_per_second', str(sensor_config['points_per_second']))
        blueprint.set_attribute('rotation_frequency', str(sensor_config['rotation_frequency']))
        return blueprint
    
    def listen(self):
        """Register a callback to listen for semantic Lidar data."""
        weak_self = weakref.ref(self)
        self._sensor.listen(
            lambda event: (weak_self() and weak_self().on_data_event(event))
        )

    def on_data_event(self, event):
        data = np.frombuffer(
            event.raw_data, 
            dtype=np.dtype([
                ('x', np.float32), ('y', np.float32), ('z', np.float32),
                ('CosAngle', np.float32), ('ObjIdx', np.uint32),
                ('ObjTag', np.uint32)
            ])
        )

        self._points = np.vstack([data['x'], data['y'], data['z']]).T
        self._obj_tag = data['ObjTag'].copy()
        self._obj_idx = data['ObjIdx'].copy()
        self._data = data
        self._timestamp = event.timestamp
        self._frame = event.frame

    def get_info(self):
        """Return the latest semantic lidar data and metadata."""
        return {
            'points': self._points,
            'obj_tag': self._obj_tag,
            'obj_idx': self._obj_idx,
            'raw_data': self._data,
            'timestamp': self._timestamp,
            'frame': self._frame,
            'trans': self._transform,
            'sensor_type': 'SemanticLidarSensor',
        }

    def destroy(self):
        """Destroy the semantic lidar sensor and clear local references."""
        super().destroy()
        self._points = None
        self._obj_tag = None
        self._obj_idx = None



class DepthSensor(PerceptionSensor):
    def get_blueprint(self, world, sensor_config):
        blueprint = world.get_blueprint_library().find('sensor.camera.depth')
        blueprint.set_attribute('fov', str(sensor_config.fov))
        blueprint.set_attribute('image_size_x', str(sensor_config.resolution[0]))
        blueprint.set_attribute('image_size_y', str(sensor_config.resolution[1]))
        return blueprint

    def listen(self):
        """Register a callback to listen for depth camera data."""
        weak_self = weakref.ref(self)
        self._sensor.listen(
            lambda event: (weak_self() and weak_self().on_data_event(event))
        )

    def on_data_event(self, event):
        # Convert raw data to depth map
        # CARLA encodes depth as R + G * 256 + B * 256 * 256
        array = np.frombuffer(event.raw_data, dtype=np.uint8)
        depth_map = np.reshape(array, (event.height, event.width, 4))[:, :, :3]
        
        # # Extract depth from RGB channels (CARLA's depth encoding)
        # # The 3 channels encode a distance in meters: R + G * 256 + B * 256^2
        # depth_map = array[:, :, 2] + array[:, :, 1] * 256 + array[:, :, 0] * 256 * 256
        # # Normalize to get values in meters (1.0/256.0 factor is provided in CARLA docs)
        # depth_map = depth_map.astype(np.float32) * (1.0 / 256.0)
        
        self._data = depth_map
        self._timestamp = event.timestamp
        self._frame = event.frame

    def get_info(self):
        """Return the latest depth data and metadata."""
        return {
            'image': self._data,
            'timestamp': self._timestamp,
            'frame': self._frame,
            'sensor_type': 'DepthSensor',
            'trans': self._transform,
            'image_size_x': self._sensor.attributes['image_size_x'],
            'image_size_y': self._sensor.attributes['image_size_y'],
            'fov': self._sensor.attributes['fov'],
        }


class SegmentationCameraSensor(PerceptionSensor):
    """
    Supports CARLA instance or semantic segmentation cameras.
    Stores both the raw BGRA image and a decoded 32-bit ID map for instance mode.
    """
    def __init__(self):
        super().__init__()
        self._mode = 'instance'  # 'instance' or 'semantic'
        self._id_map = None

    def _get_attr(self, cfg, key, default=None):
        # OmegaConf allows both dot and item access; support plain dict too
        if hasattr(cfg, key):
            return getattr(cfg, key)
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return default

    def get_blueprint(self, world, sensor_config):
        mode = self._get_attr(sensor_config, 'mode', 'instance')
        self._mode = mode
        if mode == 'semantic':
            bp_name = 'sensor.camera.semantic_segmentation'
        else:
            bp_name = 'sensor.camera.instance_segmentation'
        blueprint = world.get_blueprint_library().find(bp_name)
        fov = self._get_attr(sensor_config, 'fov', 90.0)
        res = self._get_attr(sensor_config, 'resolution', [800, 600])
        blueprint.set_attribute('fov', str(fov))
        blueprint.set_attribute('image_size_x', str(res[0]))
        blueprint.set_attribute('image_size_y', str(res[1]))
        return blueprint

    def listen(self):
        weak_self = weakref.ref(self)
        self._sensor.listen(
            lambda event: (weak_self() and weak_self().on_data_event(event))
        )

    def on_data_event(self, event):
        # Raw BGRA image (8-bit per channel)
        array = np.frombuffer(event.raw_data, dtype=np.uint8)
        image = np.reshape(array, (event.height, event.width, 4))
        self._data = image[:, :, :3]  # keep RGB for visualization
        self._timestamp = event.timestamp
        self._frame = event.frame

        # For instance mode, decode per-pixel actor ID from RGB channels
        if self._mode == 'instance':
            # Decode little-endian R + G*256 + B*65536
            R = image[:, :, 2].astype(np.uint32)
            G = image[:, :, 1].astype(np.uint32)
            B = image[:, :, 0].astype(np.uint32)
            self._id_map = (R + (G << 8) + (B << 16)).astype(np.uint32)
        else:
            self._id_map = None

    def get_info(self):
        info = {
            'image': self._data,
            'timestamp': self._timestamp,
            'frame': self._frame,
            'sensor_type': 'SegmentationCameraSensor',
            'mode': self._mode,
            'trans': self._transform,
            'image_size_x': self._sensor.attributes['image_size_x'],
            'image_size_y': self._sensor.attributes['image_size_y'],
            'fov': self._sensor.attributes['fov'],
        }
        if self._mode == 'instance' and self._id_map is not None:
            info['id_map'] = self._id_map
        return info

    def destroy(self):
        super().destroy()
        self._id_map = None