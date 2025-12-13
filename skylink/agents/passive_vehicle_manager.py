"""
PassiveVehicleSensorManager: mounts the standard vehicle sensor suite on a
background vehicle (autopilot-controlled), buffers data to the
CommunicationManager, but does not plan or control the vehicle.
"""

from skylink.agents.agent_manager import AgentManager
from skylink.autonomy.perception.perception_manager import VehiclePerceptionManager
from skylink.autonomy.localization.localization_manager import VehicleLocalizationManager
from skylink.autonomy.mapping.map_manager import MapManager
from skylink.autonomy.perception.vehicle_type_classifier import (
    get_vehicle_type_from_blueprint,
    get_sensor_config_path
)
from skylink.utils.utils import read_yaml, velocity_to_speed_3d
import os


class PassiveVehicleSensorManager(AgentManager):
    def __init__(self,
                 vehicle,
                 carla_map,
                 config,
                 comm_manager=None):

        super().__init__(vehicle.id, vehicle.get_world(), config)

        self.type = "vehicle"
        self.vehicle = vehicle

        # Detect vehicle type from blueprint and select appropriate sensor config
        vehicle_blueprint = vehicle.type_id
        vehicle_type = get_vehicle_type_from_blueprint(vehicle_blueprint)
        sensor_config_path = get_sensor_config_path(vehicle_type)
        
        # Get the project root (assuming this file is in skylink_v2x/core/agent_stack/)
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
        sensor_config_full_path = os.path.join(project_root, sensor_config_path)
        
        print(f"Passive Vehicle {self.agent_id} ({vehicle_blueprint}) classified as '{vehicle_type}', using sensor config: {sensor_config_path}")

        # Load configs (reuse the same YAMLs as regular vehicles)
        perception_config = read_yaml(sensor_config_full_path)
        localization_config = read_yaml(config['localization']['base'])
        map_config = read_yaml(config['mapping']['base'])

        # Managers: perception + localization + mapping only
        self.perception_manager = VehiclePerceptionManager(carla_world=self.world,
                                                           agent_id=self.agent_id,
                                                           config=perception_config,
                                                           comm_manager=comm_manager)

        self.localizer = VehicleLocalizationManager(vehicle,
                                                    localization_config,
                                                    comm_manager=comm_manager)

        self.map_manager = MapManager(carla_world=self.world,
                                      agent_id=self.agent_id,
                                      carla_map=carla_map,
                                      config=map_config,
                                      comm_manager=comm_manager)

        # Register with comm manager so data is buffered/logged
        if comm_manager is not None:
            comm_manager.register(self)

    # --- Update hooks (called by AirV2XAgent loop) ---
    def update_localization(self):
        return self.localizer.localize()

    def update_perception(self):
        return self.perception_manager.detect_objects()

    def update_mapping(self,
                       localization_data,
                       perception_data,
                       sensing_data=None):
        # Center map around this agent
        self.map_manager.update_info(center=localization_data[self.agent_id]['position'])
        return self.map_manager.get_current_map(localization_data=localization_data,
                                                perception_data=perception_data,
                                                sensing_data=sensing_data)

    def update_planning(self, *args, **kwargs):
        # No planning for passive/background vehicles
        return None

    def update_control(self, *args, **kwargs):
        # No control override; leave CARLA autopilot as is
        return None

    def update_safety(self):
        # No explicit safety module for passive agents
        return None

    def get_state(self):
        """Return a snapshot compatible with the data logging pipeline."""
        state = {
            "localization": None,
            "perception": None,
            "mapping": None,
            "planning": None,
            "control": None,
        }

        # Localization snapshot
        try:
            loc_data = self.localizer.get_state() if hasattr(self.localizer, "get_state") else None
            if loc_data is None:
                tf = self.vehicle.get_transform()
                vel = self.vehicle.get_velocity()
                loc_data = {
                    self.agent_id: {
                        "position": tf.location,
                        "rotation": tf.rotation,
                        "velocity": vel,
                        "speed_mps": velocity_to_speed_3d(vel, meters=True),
                        "speed_kph": velocity_to_speed_3d(vel),
                    }
                }
            state["localization"] = loc_data
        except Exception:
            state["localization"] = None

        # Perception data
        try:
            state["perception"] = self.perception_manager.get_state()
        except Exception:
            state["perception"] = None

        # Mapping data
        try:
            state["mapping"] = self.map_manager.get_state()
        except Exception:
            state["mapping"] = None

        return state

    def remove(self) -> None:
        # Cleanup sensors and managers
        try:
            self.perception_manager.remove()
        except Exception:
            pass
        try:
            self.map_manager.remove()
        except Exception:
            pass
        try:
            self.localizer.remove()
        except Exception:
            pass
