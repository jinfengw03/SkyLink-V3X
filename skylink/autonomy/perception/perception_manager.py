from abc import ABC, abstractmethod
from typing import List, Dict, Any
import carla
import json
import numpy as np
import cv2
import time
import math

from autonomy.perception.sensors import (
    CameraSensor, LidarSensor, SemanticLidarSensor, PerceptionSensor, DepthSensor, SegmentationCameraSensor
)
from skylink.scenarios_orchestration.carla_helper import OBJECT_CONFIG

class PerceptionManager(ABC):
    def __init__(
        self, 
        carla_world: carla.World, 
        agent_id: int, 
        config: Any,
        comm_manager
    ):
        """
        Initialize the perception manager.
        
        Args:
            carla_world (carla.World): Simulation environment (CARLA world).
            carla_map (carla.Map): Map of the environment.
            agent_id (int): Identifier of the agent.
            config (Any): Configuration settings (e.g., sensor config, detection model, etc.).
        """
        self._carla_world = carla_world
        self._agent_id = agent_id
        self._config = config
        self._use_gt = (self._config.detection == 'gt')
        self._comm_manager = comm_manager
        self._latest_detection = None
        
        # TODO: Load detection model based on model name
        self._model = None if self._use_gt else self._config.detection
        assert self._model is None, "Current implementation only supports ground truth detection."
        
        # A dictionary to store sensor_name -> sensor_instance
        self._sensors: Dict[str, PerceptionSensor] = {}
        # Get the actor (vehicle, RSU, or drone) by agent_id
        self._actor = self._carla_world.get_actor(self._agent_id)
        
        # Verify that the actor is valid
        self.actor_check()
        self.spawn_sensors()

    @abstractmethod
    def actor_check(self):
        """
        Abstract method to ensure the correct actor (vehicle/RSU/drone) is found.
        Must be implemented by child classes.
        """
        pass

    def spawn_sensors(self):
        """
        Spawn all sensors (cameras, lidars, semantic lidars) and attach them to the actor.
        Iterates over the sensor configurations defined in self._config.
        """
        # Spawn camera sensors
        for cam_config in self._config.sensors.camera:
            # CameraSensor should be a class that can accept (world, actor, config)
            camera_sensor = CameraSensor()
            camera_sensor.spawn(self._carla_world, self._actor, cam_config)
            # Assume each cam_config has a 'name' attribute to be used as dictionary key
            self._sensors[cam_config.name] = camera_sensor
        
            # while initializing a camera sensor, we initialize a depth sensor as well in the same location
            depth_sensor = DepthSensor()
            depth_sensor.spawn(self._carla_world, self._actor, cam_config)
            # Ensure depth sensor gets a distinct, predictable name and never overwrites the RGB sensor
            base_name = getattr(cam_config, 'name', 'camera')
            if 'camera' in base_name:
                depth_name = base_name.replace('camera', 'depth')
            else:
                depth_name = f"{base_name}_depth"
            # In the unlikely event of collision, append a suffix
            if depth_name in self._sensors:
                i = 1
                while f"{depth_name}_{i}" in self._sensors:
                    i += 1
                depth_name = f"{depth_name}_{i}"
            self._sensors[depth_name] = depth_sensor

        # Spawn lidar sensors
        if 'lidar' in self._config.sensors:
            for lidar_config in self._config.sensors.lidar:
                lidar_sensor = LidarSensor()
                lidar_sensor.spawn(self._carla_world, self._actor, lidar_config)
                self._sensors[lidar_config.name] = lidar_sensor

        # Spawn semantic lidar sensors
        if 'semantic_lidar' in self._config.sensors:
            for sem_lidar_config in self._config.sensors.semantic_lidar:
                semantic_lidar_sensor = SemanticLidarSensor()
                semantic_lidar_sensor.spawn(self._carla_world, self._actor, sem_lidar_config)
                self._sensors[sem_lidar_config.name] = semantic_lidar_sensor

        # Spawn segmentation cameras (instance or semantic) if configured
        if 'segmentation' in self._config.sensors:
            for seg_cam_config in self._config.sensors.segmentation:
                seg_sensor = SegmentationCameraSensor()
                seg_sensor.spawn(self._carla_world, self._actor, seg_cam_config)
                self._sensors[seg_cam_config.name] = seg_sensor

    def detect_objects(self, v2x_perception_data: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Detect objects in the environment.
        
        If self._use_gt is True, use CARLA built-in ground truth (all actors).
        Otherwise, fallback to a detection model (placeholder).
        
        Returns:
            list: A list of detected objects containing their ID, class, position, velocity, etc.
        """
        # TODO: Only detect objects within sensor range
        detected_objects = []
        perception_scope = self._config.get('perception_scope', 'global')
        local_detection_cfg = self._config.get('local_detection') or {}
        local_radius = float(local_detection_cfg.get('radius', 50.0))
        if self._use_gt:
            all_actors = self._carla_world.get_actors()
            
            for actor in all_actors:
                # Exclude the ego vehicle itself
                if actor.id != self._agent_id:
                    # TODO: Need a class mapping for actor.type_id
                    obj_class = actor.type_id
                    if not OBJECT_CONFIG.is_blueprint_object(obj_class):
                        continue
                    if perception_scope == 'local':
                        if actor.get_location().distance(self._actor.get_location()) > local_radius:
                            continue
                    obj_position = actor.get_location()
                    obj_velocity = actor.get_velocity()
                    detected_objects.append({
                        'actor': actor, #TODO: Here we include the actor object itself, this is for accommodating the planning module, which should & will be refactored. 
                        'is_dynamic': OBJECT_CONFIG.is_blueprint_dynamic(obj_class),
                        'is_traffic_light': OBJECT_CONFIG.is_blueprint_traffic_light(obj_class),
                        'id': actor.id,
                        'class': obj_class,
                        'position': (obj_position.x, obj_position.y, obj_position.z),
                        'velocity': (obj_velocity.x, obj_velocity.y, obj_velocity.z)
                    })
        else:
            # Placeholder for sensor/model-based detection
            v2x_perception_data = v2x_perception_data
            print(f"Using detection model: {self._model.name if self._model else 'Unknown'}")
        
        data = {
            'raw_data': self.get_sensor_data(),
            'detected_objects': detected_objects,
            'agent_id': self._agent_id,
            'timestamp': self._comm_manager.get_timestamp() if self._comm_manager else None,
        }
        
        self._comm_manager.buffer_perception(self._agent_id, data)
        self._latest_detection = data
        
    
    def get_sensors(self) -> Dict[str, PerceptionSensor]:
        """
        Get all spawned sensors.
        
        Returns:
            dict: A dictionary mapping sensor_name -> sensor_instance
        """
        return self._sensors
        
        
    def get_agent_id(self) -> int:
        """
        Get the agent ID.
        
        Returns:
            int: The agent ID.
        """
        return self._agent_id

    def get_sensor_data(self):
        """
        Retrieve the latest data from all spawned sensors.
        
        Returns:
            dict: A dictionary mapping sensor_name -> latest_sensor_data
        """
        sensor_data = {}
        for sensor_name, sensor_instance in self._sensors.items():
            sensor_data[sensor_name] = sensor_instance.get_info()
        return sensor_data

    def get_state(self):
        """Return the latest perception outputs (raw sensor packets + detections)."""
        return self._latest_detection



    def capture_spectator_view(self, image_list):
        spectator = self._carla_world.get_spectator()
        transform = spectator.get_transform()

        bp_lib = self._carla_world.get_blueprint_library()
        cam_bp = bp_lib.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', '3840')
        cam_bp.set_attribute('image_size_y', '2160')
        cam_bp.set_attribute('fov', '90')
        cam_bp.set_attribute('sensor_tick', '0.033')

        camera = self._carla_world.spawn_actor(cam_bp, transform)

        image_ready = {'flag': False}
        def callback(image):
            if not image_ready['flag']:
                image_list.append(image)
                image_ready['flag'] = True

        camera.listen(callback)
        settings = self._carla_world.get_settings()
        print("Synchronous mode:", settings.synchronous_mode)

        self._carla_world.tick()
        self._carla_world.tick()  # The second tick is the only way to get the image

        timeout = time.time() + 1
        while not image_ready['flag'] and time.time() < timeout:
            time.sleep(0.01)

        if not image_ready['flag']:
            raise TimeoutError("Camera image capture timed out.")

        camera.stop()
        camera.destroy()


    def visualize_sensors(self):
        # Capture images from spectator perspective
        image_list = []
        self.capture_spectator_view(image_list)
        if not image_list:
            raise ValueError("Failed to capture spectator view image")
        
        spectator_image = image_list[0]
        
        # Convert to OpenCV format image
        array = np.frombuffer(spectator_image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (spectator_image.height, spectator_image.width, 4))
        img = array[:, :, :3].copy()  # Only keep RGB channels and create replicas
        
        # Get camera parameters
        width = spectator_image.width
        height = spectator_image.height
        fov = 90  # Use the fov value set in capture_spector_view
        
        # Get spectator transformation
        spectator = self._carla_world.get_spectator()
        spectator_transform = spectator.get_transform()
        
        # Define the conversion of world coordinates to camera coordinates
        def world_to_camera(world_point, camera_transform):
            """Convert world coordinates to camera coordinate system"""
            # Calculate relative position vectors
            location = camera_transform.location
            dx = world_point.x - location.x
            dy = world_point.y - location.y
            dz = world_point.z - location.z
            
            # Get the camera's coordinate system base vector
            forward = camera_transform.get_forward_vector()
            right = camera_transform.get_right_vector()
            up = camera_transform.get_up_vector()
            
            # Project relative position vectors to camera coordinate system
            x = right.x * dx + right.y * dy + right.z * dz
            y = up.x * dx + up.y * dy + up.z * dz
            z = forward.x * dx + forward.y * dy + forward.z * dz
            
            return np.array([x, y, z])
        
        # Define the conversion of camera coordinates to image coordinates
        def camera_to_image(camera_point, fov=90.0, width=width, height=height):
            """Project points in the camera coordinate system to the image plane"""
            # If the point is behind the camera, return to None
            if camera_point[2] <= 0:
                return None
            
            # Calculate the focal length
            f = width / (2.0 * np.tan(np.radians(fov) / 2.0))
            
            # Projection to image plane
            x = f * camera_point[0] / camera_point[2] + width / 2.0
            y = f * -camera_point[1] / camera_point[2] + height / 2.0  # Pay attention to the Y-axis reverse
            
            # Check if it is within the image range
            if 0 <= x < width and 0 <= y < height:
                return (int(x), int(y))
            else:
                return None
        
        # Define the conversion of world coordinates to image coordinates
        def world_to_image(world_point, camera_transform, fov=90.0):
            """Project world coordinate points to image plane"""
            camera_point = world_to_camera(world_point, camera_transform)
            return camera_to_image(camera_point, fov)
        
        # Draw the vehicle position
        vehicle_location = self._actor.get_location()
        vehicle_pixel = world_to_image(vehicle_location, spectator_transform)
        # if vehicle_pixel:
        #     cv2.circle(img, vehicle_pixel, 10, (0, 0, 255), -1)
        
        # Draw the vehicle direction
        veh_transform = self._actor.get_transform()
        forward_vector = veh_transform.get_forward_vector()
        forward_location = carla.Location(
            vehicle_location.x + forward_vector.x * 2,
            vehicle_location.y + forward_vector.y * 2,
            vehicle_location.z + forward_vector.z * 2
        )
        forward_pixel = world_to_image(forward_location, spectator_transform)
        # if vehicle_pixel and forward_pixel:
        #     cv2.arrowedLine(img, vehicle_pixel, forward_pixel, (255, 0, 0), 2)
        
        # Draw the sensor position
        for name, sensor in self._sensors.items():
            info = sensor.get_info()
            sensor_transform = info['trans']
            sensor_location = sensor_transform.location
            sensor_location = carla.Location(
                x=sensor_location.x + vehicle_location.x,
                y=sensor_location.y + vehicle_location.y,
                z=sensor_location.z + vehicle_location.z
            )
            # Project sensor position to image plane
            sensor_pixel = world_to_image(sensor_location, spectator_transform)
            if sensor_pixel:
                # Draw sensor tags and labels
                # cv2.circle(img, sensor_pixel, 5, (0, 255, 0), -1)
                # cv2.putText(img, name, (sensor_pixel[0] + 5, sensor_pixel[1] - 5),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # If it is a camera sensor, draw the FOV semi-transparent fan shape
                if info.get('sensor_type') == 'CameraSensor':
                    try:
                        sensor_fov = float(info['fov'])
                    except Exception:
                        sensor_fov = 90.0  # Default FOV
                    
                    # Surgery parameters
                    fov_distance = 5.0  # Span radius
                    angle_samples = 30  # Angle sampling number
                    depth_samples = 5  # Depth samples (used to create gradually transparent effects)
                    
                    # Get the camera's direction vector
                    forward = sensor_transform.get_forward_vector()
                    right = sensor_transform.get_right_vector()
                    
                    # To create a depth gradient effect, we draw multiple sector layers from near to far
                    for depth_step in range(depth_samples):
                        # The inner and outer radius of the current depth layer
                        inner_radius = fov_distance * depth_step / depth_samples
                        outer_radius = fov_distance * (depth_step + 1) / depth_samples
                        
                        # Create polygon points for this layer
                        fan_points = []
                        
                        # Draw the inner arc of the fan (from left to right)
                        for i in range(angle_samples + 1):
                            angle = np.radians(sensor_fov) * (i / angle_samples - 0.5)  # -fov/2 to fov/2
                            
                            # Calculate the rotation direction vector
                            rotated_dir = carla.Vector3D(
                                forward.x * np.cos(angle) + right.x * np.sin(angle),
                                forward.y * np.cos(angle) + right.y * np.sin(angle),
                                forward.z * np.cos(angle) + right.z * np.sin(angle)
                            )
                            
                            # Normalization
                            length = np.sqrt(rotated_dir.x**2 + rotated_dir.y**2 + rotated_dir.z**2)
                            rotated_dir.x /= length
                            rotated_dir.y /= length
                            rotated_dir.z /= length
                            
                            # Points on the inner arc
                            inner_point = carla.Location(
                                sensor_location.x + rotated_dir.x * inner_radius,
                                sensor_location.y + rotated_dir.y * inner_radius,
                                sensor_location.z + rotated_dir.z * inner_radius
                            )
                            
                            # Project points to image
                            inner_pixel = world_to_image(inner_point, spectator_transform)
                            if inner_pixel:
                                fan_points.append(inner_pixel)
                        
                        # Draw the outer arc of the fan (from right to left)
                        for i in range(angle_samples, -1, -1):
                            angle = np.radians(sensor_fov) * (i / angle_samples - 0.5)  # -fov/2 to fov/2
                            
                            # Calculate the rotation direction vector
                            rotated_dir = carla.Vector3D(
                                forward.x * np.cos(angle) + right.x * np.sin(angle),
                                forward.y * np.cos(angle) + right.y * np.sin(angle),
                                forward.z * np.cos(angle) + right.z * np.sin(angle)
                            )
                            
                            # Normalization
                            length = np.sqrt(rotated_dir.x**2 + rotated_dir.y**2 + rotated_dir.z**2)
                            rotated_dir.x /= length
                            rotated_dir.y /= length
                            rotated_dir.z /= length
                            
                            # Points on the outer arc
                            outer_point = carla.Location(
                                sensor_location.x + rotated_dir.x * outer_radius,
                                sensor_location.y + rotated_dir.y * outer_radius,
                                sensor_location.z + rotated_dir.z * outer_radius
                            )
                            
                            # Project points to image
                            outer_pixel = world_to_image(outer_point, spectator_transform)
                            if outer_pixel:
                                fan_points.append(outer_pixel)
                        
                        # If there are enough points to form polygons, draw translucent fill
                        if len(fan_points) > 3:  # At least 3 points are required to form a polygon
                            # Create overlay
                            overlay = img.copy()
                            # Create polygons
                            fan_polygon = np.array([fan_points], dtype=np.int32)
                            
                            # Set the gradient transparency according to the depth (the farther away from the camera is, the more transparent it is)
                            base_alpha = 0.5  # Basic transparency
                            alpha = base_alpha * (1 - depth_step * 0.5 / depth_samples)
                            
                            # Fill polygons
                            cv2.fillPoly(overlay, fan_polygon, (70, 180, 70))
                            
                            # Mixed images
                            cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        # Save the image
        cv2.imwrite("debug/sensors_on_spectator_bev.png", img)



    def remove(self) -> None:
        """
        Destroy all spawned sensors and clean up resources.
        """
        # Safely destroy each sensor actor
        for sensor_instance in self._sensors.values():
            sensor_instance.destroy()
        self._sensors.clear()  # or self._sensors = {}
            
            

        
class VehiclePerceptionManager(PerceptionManager):
    def actor_check(self):
        """
        Ensures the vehicle actor exists in the environment.
        Raises ValueError if not found.
        """
        if not self._actor:
            raise ValueError(f"Vehicle agent with ID {self._agent_id} not found in CARLA world.")


class RSUPerceptionManager(PerceptionManager):
    def actor_check(self):
        """
        Ensures the RSU actor exists in the environment.
        Raises ValueError if not found.
        """
        if not self._actor:
            raise ValueError(f"RSU agent with ID {self._agent_id} not found in CARLA world.")


class DronePerceptionManager(PerceptionManager):
    def actor_check(self):
        """
        Ensures the drone actor exists in the environment.
        Raises ValueError if not found.
        """
        if not self._actor:
            raise ValueError(f"Drone agent with ID {self._agent_id} not found in AirSim client.")





def get_matrix(transform):
    """Construct a 4x4 homogeneous transformation matrix according to CARLA Transform."""
    # Turn angle into radians
    roll = math.radians(transform.rotation.roll)
    pitch = math.radians(transform.rotation.pitch)
    yaw = math.radians(transform.rotation.yaw)
    
    # Construct the rotation matrix about each axis separately
    R_roll = np.array([
        [1, 0, 0],
        [0, math.cos(roll), -math.sin(roll)],
        [0, math.sin(roll), math.cos(roll)]
    ])
    R_pitch = np.array([
        [math.cos(pitch), 0, math.sin(pitch)],
        [0, 1, 0],
        [-math.sin(pitch), 0, math.cos(pitch)]
    ])
    R_yaw = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw), math.cos(yaw), 0],
        [0, 0, 1]
    ])
    R = np.dot(R_yaw, np.dot(R_pitch, R_roll))
    t = np.array([transform.location.x, transform.location.y, transform.location.z]).reshape((3,1))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t[:,0]
    return T

def world_to_image(cam_transform, world_location, K):
    """Convert world coordinates to the camera image plane (pixel coordinates).
cam_transform: specator's Transform
world_location: contains x, y, z attributes (sensor position)
K: Inner parameter matrix"""
    # Obtain the camera external parameter matrix: from world coordinates to camera coordinate system
    T = get_matrix(cam_transform)
    T_inv = np.linalg.inv(T)
    # World coordinate homogeneity
    point_w = np.array([world_location.x, world_location.y, world_location.z, 1.0])
    # Convert to camera coordinates
    point_cam = T_inv.dot(point_w)
    # If behind the camera, return None
    if point_cam[2] <= 0.001:
        return None
    # Normalization
    x = point_cam[0] / point_cam[2]
    y = point_cam[1] / point_cam[2]
    # Projection to the pixel plane
    u = K[0,0] * x + K[0,2]
    v = K[1,1] * y + K[1,2]
    return int(u), int(v)

def carla_image_to_array(image):
    """Convert CARLA sensor.image to numpy array (RGB).
Note: CARLA image data usually contains 4 channels (BGRA), and only the first three channels are taken here."""
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = np.reshape(array, (image.height, image.width, 4))
    # Convert BGR to RGB If necessary, you can also use BGR display directly
    array = array[:, :, :3]
    return array