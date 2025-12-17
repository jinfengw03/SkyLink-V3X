# Author: Fengze Yang <fred.yang@utah.edu>
# License:


from .dynamic_manager import DynamicManager
from autonomy.perception.perception_manager import VehiclePerceptionManager
from autonomy.safety.safety_manager import VehicleSafetyManager
from autonomy.planning.behavior_agent import BehaviorAgent as VehiclePlanningManager
#from autonomy.planning.vehicle_planner import VehiclePlanner as VehiclePlanningManager
from autonomy.actuation.control_manager import ControlManager as VehicleController
from autonomy.mapping.map_manager import MapManager
from autonomy.localization.localization_manager import VehicleLocalizationManager
from autonomy.perception.vehicle_type_classifier import (
    get_vehicle_type_from_blueprint, 
    get_sensor_config_path
)
from skylink.utils.utils import read_yaml, velocity_to_speed_2d, velocity_to_speed_3d
import os

class VehicleManager(DynamicManager):
    """
    Class for managing a dynamic vehicle agent.
    Update agent manager in SimScenario after initialization.

    Attributes
    ----------
    vehicle: Vehicle
        The vehicle agent managed by this manager.  
    sim_map: Map
        The map associated with the vehicle.
    config: dict
        The configuration of the vehicle.
    app_list: list
        The list of applications to be run by the vehicle.
    is_log: bool
        Indicator to log data.
    curr_time: datetime
        The current time of the vehicle manager.
    v2x_manager: V2XManager
        The V2X manager of the vehicle manager.
    map_manager: MapManager
        The map manager of the vehicle manager.

    Methods
    ----------
    set_destination(self, start_location, end_location, clean: bool, end_reset: bool)
        Set the destination of the vehicle.
    update(self)
        Update the internal state of the vehicle manager.
    run(self)
        Execute the vehicle manager's control loop.
    remove(self)
        Clean up resources associated with this vehicle manager
    """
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
        
        print(f"Vehicle {self.agent_id} ({vehicle_blueprint}) classified as '{vehicle_type}', using sensor config: {sensor_config_path}")
        
        # Retrieve the configure for different modules
        # Use vehicle-type-specific sensor config instead of generic vehicle_base.yaml
        perception_config = read_yaml(sensor_config_full_path)
        localization_config = read_yaml(config['localization']['base'])
        map_config = read_yaml(config['mapping']['base'])
        planner_config = read_yaml(config['planning']['base'])
        control_config = read_yaml(config['control']['base'])
        safety_config = read_yaml(config['safety']['base'])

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
        
        # self.safety_manager: SafetyManager = SafetyManager(comm_manager=comm_manager)
        # self.planner = VehiclePlanningManager(vehicle=vehicle, 
        #                               carla_map=carla_map, 
        #                               config=planner_config,
        #                               comm_manager=comm_manager,
        #                               autonomy_option=autonomy_option)
        # self.controller = VehicleController(vehicle=vehicle, 
        #                                     config=control_config,
        #                                     comm_manager=comm_manager,
        #                                     autonomy_option=autonomy_option)
        self.planner = VehiclePlanningManager(vehicle=vehicle, 
                                      carla_map=carla_map, 
                                      config_yaml=planner_config,
                                      comm_manager=comm_manager)
        self.controller = VehicleController(control_config=control_config)
        self.safety_manager = VehicleSafetyManager(vehicle=vehicle, params=safety_config)
        comm_manager.register(self)

        # Optional constant speed override in km/h
        self._constant_speed_kmh = None

        # if curr_time:
        #     self.logger.set_path(curr_time)

        # self.logger.set_veh_sensors(self.perception_manager)
    

    def set_destination(self, 
                        start_location=None, 
                        end_location=None, 
                        clean=False, 
                        end_reset=True,
                        global_plan=None) -> None:
        """
        Set the destination for the dynamic vehicle.
        
        Parameters
        ----------
        start_location : object
            The starting location (could be a tuple, object, etc.).
        end_location : object
            The destination location.
        clean : bool
            Indicator to clear the existing waypoint queue.
        end_reset : bool
            Indicator to reset the endpoint.
        """
        

        # Delegate destination setting to the planner.
        self.planner.set_destination(start_location=start_location,
                                     end_location=end_location,
                                     clean=clean,
                                     end_reset=end_reset,
                                    global_plan=global_plan)


    def update_localization(self):
        """
        Localize the vehicle agent.
        """
        return self.localizer.localize()
    
    
    def update_perception(self):
        """
        Detect objects in the environment.
        """
        return self.perception_manager.detect_objects()
    
    
    def update_mapping(self,
                       localization_data,
                       perception_data, # object detection data, etc.
                       sensing_data=None  # Raw sensor data including LIDAR, camera, etc.
                       ):
        """
        Update the map information.
        """
        self.map_manager.update_info(center=localization_data[self.agent_id]['position'])
        return self.map_manager.get_current_map(localization_data=localization_data,
                                                perception_data=perception_data,
                                                sensing_data=sensing_data)
    
    def update_planning(self, 
                        localization_data=None, 
                        perception_data=None,
                        mapping_data=None,
                        target_speed=None):
        """
        Update the planning module.
        """
        self.planner.update_information(ego_pos=localization_data[self.agent_id]['position'],
                                        ego_speed=velocity_to_speed_3d(localization_data[self.agent_id]['velocity']),
                                        objects=perception_data[self.agent_id])
        
        # Prefer explicit per-vehicle constant speed override if set, else use
        # the target_speed passed in, else planner defaults
        ts = self._constant_speed_kmh if self._constant_speed_kmh is not None else target_speed
        # Surface requested speed to behavior agent so predictive cap can respect it
        try:
            if hasattr(self.planner, '_requested_target_speed_kmh'):
                self.planner._requested_target_speed_kmh = ts
            if hasattr(self.controller, '_requested_target_speed_kmh'):
                self.controller._requested_target_speed_kmh = ts
        except Exception:
            pass
        self.planner.run_step(target_speed=ts)

    def update_control(self, 
                       localization_data=None, 
                       planning_outputs=None):
        """
        Update the control module.
        """
        # control_signal = self.controller.apply_control(*planning_outputs)
        self.controller.update_info(ego_pos=localization_data[self.agent_id]['position'],
                                    ego_speed=velocity_to_speed_3d(localization_data[self.agent_id]['velocity']))
        control_signal = self.controller.run_step(*planning_outputs[self.agent_id])
        self.vehicle.apply_control(control_signal)
        # self.vehicle.apply_control(*planning_outputs[self.agent_id])
        # control_signal = planning_outputs[self.agent_id][0]
        # return control_signal
    
    
    def update_safety(self):
        """
        Update the safety module.
        """
        self.safety_manager.step()
        
    def remove(self) -> None:
        print(f"{self.__class__.__name__} {self.agent_id}: cleaning up resources")
        self.perception_manager.remove()
        self.map_manager.remove()
        self.localizer.remove()
        if hasattr(self.planner, 'remove'):
            self.planner.remove()
        if hasattr(self.controller, 'remove'):
            self.controller.remove()
        self.safety_manager.remove()

    # -----------------
    # Public helpers
    # -----------------
    def set_constant_speed_kmh(self, speed_kmh: float):
        """
        Set a per-vehicle constant target speed (in km/h).
        Pass None to clear and return to planner-configured speeds.
        """
        try:
            self._constant_speed_kmh = float(speed_kmh) if speed_kmh is not None else None
        except Exception:
            self._constant_speed_kmh = None
        return self._constant_speed_kmh

    def get_state(self):
        """Return a lightweight snapshot of this vehicle's state for logging.

        The structure is compatible with DataCollector expectations.
        """
        state = {}

        # Localization: position and velocity
        try:
            loc_data = self.localizer.get_state() if hasattr(self.localizer, "get_state") else None
            if loc_data is None:
                # Fallback: direct from vehicle if helper not available
                pos = self.vehicle.get_transform().location
                vel = self.vehicle.get_velocity()
                loc_data = {
                    self.agent_id: {
                        "position": pos,
                        "velocity": vel,
                    }
                }
            state["localization"] = loc_data
        except Exception:
            state["localization"] = None

        # Perception: detected objects / sensor outputs
        try:
            if hasattr(self.perception_manager, "get_state"):
                perc = self.perception_manager.get_state()
            else:
                perc = None
            state["perception"] = perc
        except Exception:
            state["perception"] = None

        # Mapping
        try:
            if hasattr(self.map_manager, "get_state"):
                mapping = self.map_manager.get_state()
            else:
                mapping = None
            state["mapping"] = mapping
        except Exception:
            state["mapping"] = None

        # Planning
        try:
            if hasattr(self.planner, "get_state"):
                planning = self.planner.get_state()
            else:
                planning = None
            state["planning"] = planning
        except Exception:
            state["planning"] = None

        # Control
        try:
            if hasattr(self.controller, "get_state"):
                control = self.controller.get_state()
            else:
                control = None
            state["control"] = control
        except Exception:
            state["control"] = None

        return state

            


