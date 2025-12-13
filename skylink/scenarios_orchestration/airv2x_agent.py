from skylink.route_evaluation.autoagents import autonomous_agent
from skylink.agents.agent_manager import AgentManager
from skylink.route_evaluation.utils.route_manipulation import downsample_route
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider



import os
from collections import deque

import numpy as np
from collections import defaultdict
import carla
from skylink.utils.utils import convert_airsim_to_carla, convert_airsim_quaternion_to_carla_rotation



DEBUG = int(os.environ.get("HAS_DISPLAY", 0))


class Plotter(object):
    def __init__(self, size):
        self.size = size
        self.clear()
        self.title = str(self.size)

    def clear(self):
        from PIL import Image, ImageDraw

        self.img = Image.fromarray(np.zeros((self.size, self.size, 3), dtype=np.uint8))
        self.draw = ImageDraw.Draw(self.img)

    def dot(self, pos, node, color=(255, 255, 255), r=2):
        x, y = 5.5 * (pos - node)
        x += self.size / 2
        y += self.size / 2

        self.draw.ellipse((x - r, y - r, x + r, y + r), color)

    def show(self):
        if not DEBUG:
            return

        import cv2

        cv.imshow(self.title, cv.cvtColor(np.array(self.img), cv.COLOR_BGR2RGB))
        cv.waitKey(1)


class RoutePlanner(object):
    def __init__(self, min_distance, max_distance, debug_size=256):
        self.route = []
        self.min_distance = min_distance
        self.max_distance = max_distance

        # self.mean = np.array([49.0, 8.0]) # for carla 9.9
        # self.scale = np.array([111324.60662786, 73032.1570362]) # for carla 9.9
        self.mean = np.array([0.0, 0.0])  # for carla 9.10
        self.scale = np.array([111324.60662786, 111319.490945])  # for carla 9.10

        # self.debug = Plotter(debug_size)

    def set_route(self, global_plan, gps=False):
        self.route.clear()
        route_num = len(global_plan)
        for route_id in range(route_num):
            route_tmp = deque()
            for pos, cmd in global_plan[route_id]:
                if gps:
                    pos = np.array([pos["lat"], pos["lon"]])
                    pos -= self.mean
                    pos *= self.scale
                else:
                    pos = np.array([pos.location.x, pos.location.y])
                    pos -= self.mean
                route_tmp.append((pos, cmd))
            self.route.append(route_tmp)

    def run_step(self, gps, vehicle_num):
        # self.debug.clear()

        if len(self.route[vehicle_num]) == 1:
            return self.route[vehicle_num][0]

        to_pop = 0
        farthest_in_range = -np.inf
        cumulative_distance = 0.0

        for i in range(1, len(self.route[vehicle_num])):
            if cumulative_distance > self.max_distance:
                break

            cumulative_distance += np.linalg.norm(
                self.route[vehicle_num][i][0] - self.route[vehicle_num][i - 1][0]
            )
            distance = np.linalg.norm(self.route[vehicle_num][i][0] - gps)

            if distance <= self.min_distance and distance > farthest_in_range:
                farthest_in_range = distance
                to_pop = i

            r = 255 * int(distance > self.min_distance)
            g = 255 * int(self.route[vehicle_num][i][1].value == 4)
            b = 255
            # self.debug.dot(gps, self.route[vehicle_num][i][0], (r, g, b))

        for _ in range(to_pop):
            if len(self.route[vehicle_num]) > 2:
                self.route[vehicle_num].popleft()

        # self.debug.dot(gps, self.route[vehicle_num][0][0], (0, 255, 0))
        # self.debug.dot(gps, self.route[vehicle_num][1][0], (255, 0, 0))
        # self.debug.dot(gps, gps, (0, 0, 255))
        # self.debug.show()

        return self.route[vehicle_num][1]

    def get_future_waypoints(self, vehicle_num, num=10):
        res = []
        for i in range(min(num, len(self.route[vehicle_num]))):
            res.append(
                [self.route[vehicle_num][i][0][0], self.route[vehicle_num][i][0][1], self.route[vehicle_num][i][1].value]
            )
        return res
    




class AirV2XAgent(object):
    """
    Wrapper around AgentManager that forwards unknown attributes/methods
    to the inner AgentManager instance.
    """
    def __init__(self):
        self._am_dict = dict()
        self._global_plan_dict = dict()
        self.config = None
        self._airsim_client = None
        # self._route_planner_dict = defaultdict(lambda: RoutePlanner(2.0, 10.0))
        
    def register_airsim(self, airsim_client):
        """
        Register an AirSim client instance.
        """
        self._airsim_client = airsim_client
        
    def register_agent_manager(self, agent_manager: AgentManager):
        """
        Register an AgentManager instance.
        """
        if agent_manager.get_id() in self._am_dict:
            raise ValueError(f"AgentManager with id {agent_manager.get_id()} already registered.")
        self._am_dict[agent_manager.get_id()] = agent_manager
        
    def register_comm_manager(self, comm_manager):
        """
        Register a communication manager.
        """
        self.comm_manager = comm_manager
        
    # --- Compatibility helpers for Leaderboard ScenarioManager ---
    def del_ego_sensor(self, vehicle_num: int = 0):
        """
        Leaderboard calls this to remove ego sensors when a vehicle dies.
        Our stack doesn't attach Leaderboard sensors via AgentWrapper, so this is a no-op.
        """
        return

    def _remove_agent_by_actor(self, actor):
        """Remove and cleanup the AgentManager associated with a CARLA actor."""
        if actor is None:
            return
        agent_id = getattr(actor, 'id', None)
        if agent_id is None:
            return
        am = self._am_dict.pop(agent_id, None)
        if am is not None:
            try:
                am.remove()
            except Exception:
                pass

    def cleanup_single(self, vehicle_num: int = 0):
        """
        Leaderboard calls this per-ego-vehicle to destroy sensors/cleanup. We map it to
        removing the corresponding AgentManager for that hero vehicle id.
        """
        try:
            hero = CarlaDataProvider.get_hero_actor(hero_id=vehicle_num)
        except Exception:
            hero = None
        self._remove_agent_by_actor(hero)

    def cleanup_rsu(self, vehicle_num: int = 0):
        """
        Placeholder to match AgentWrapper API. No special RSU cleanup needed here.
        """
        return

    def cleanup(self):
        """Cleanup all registered AgentManagers and clear internal state."""
        # Remove all agent managers
        for am in list(self._am_dict.values()):
            try:
                am.remove()
            except Exception:
                pass
        self._am_dict.clear()
        # Clear plans and references
        self._global_plan_dict.clear()
        if hasattr(self, 'eval_manager'):
            try:
                self.eval_manager.clean_up()
            except Exception:
                pass

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        """
        Set the plan (route) for the agent
        """
        vehicle_num = len(global_plan_gps)
        self._global_plan_world_coord = []
        self._global_plan = []
        self._global_plan_world_coord_all = []
        self._global_plan_all = []

        distance = 50
        if isinstance(self.config, dict):
            if 'control' in self.config:
                if 'target_point_distance' in self.config['control']:
                    distance = self.config['control']['target_point_distance']
            if 'target_point_distance' in self.config:
                distance = self.config['target_point_distance']            
        elif self.config.__module__ == 'MainModel':
            if hasattr(self.config, 'target_point_distance'):
                distance = self.config.target_point_distance

        print('gps distance:', distance)

        for vehicle_id in range(vehicle_num):
            ds_ids = downsample_route(global_plan_world_coord[vehicle_id], distance)
            global_plan_world_coord_tmp = [(global_plan_world_coord[vehicle_id][x][0], global_plan_world_coord[vehicle_id][x][1]) for x in ds_ids]
            global_plan = [global_plan_gps[vehicle_id][x] for x in ds_ids]
            global_plan_world_coord_all = [(global_plan_world_coord[vehicle_id][x][0], global_plan_world_coord[vehicle_id][x][1]) for x in range(len(global_plan_world_coord[vehicle_id]))]
            global_plan_all = global_plan_gps[vehicle_id]
            self._global_plan_world_coord.append(global_plan_world_coord_tmp)
            self._global_plan.append(global_plan)
            self._global_plan_world_coord_all.append(global_plan_world_coord_all)
            self._global_plan_all.append(global_plan_all)

    def set_global_plan_agent(self, am, global_plan_gps, global_plan_world_coord):
        """
        Set the global plan for a specific agent manager.
        """
        if am.get_id() not in self._am_dict:
            raise ValueError(f"AgentManager with id {am.get_id()} not registered.")
        
        _global_plan_world_coord = []
        _global_plan = []
        _global_plan_world_coord_all = []
        _global_plan_all = []
        
        distance = 50       
                
        print('gps distance:', distance)
        ds_ids = downsample_route(global_plan_world_coord, distance)
        global_plan_world_coord_tmp = [(global_plan_world_coord[x][0], global_plan_world_coord[x][1]) for x in ds_ids]
        global_plan = [global_plan_gps[x] for x in ds_ids]
        global_plan_world_coord_all = [(global_plan_world_coord[x][0], global_plan_world_coord[x][1]) for x in range(len(global_plan_world_coord))]
        global_plan_all = global_plan_gps
        _global_plan_world_coord.append(global_plan_world_coord_tmp)
        _global_plan.append(global_plan)
        _global_plan_world_coord_all.append(global_plan_world_coord_all)
        _global_plan_all.append(global_plan_all)
        
        
        self._global_plan_dict[am.get_id()] = {
            'global_plan_world_coord': _global_plan_world_coord,
            'global_plan': _global_plan,
            'global_plan_world_coord_all': _global_plan_world_coord_all,
            'global_plan_all': _global_plan_all
        }
        
        world = CarlaDataProvider.get_world()
        c = world.get_map()
        wps = [(c.get_waypoint(pos.location, project_to_road=True, lane_type=carla.LaneType.Driving), cmd) for pos, cmd in _global_plan_world_coord[0]]
        
        self._am_dict[am.get_id()].set_destination(global_plan=wps, clean=True)
        
        # self._route_planner_dict[am.get_id()].set_route(self._global_plan, True)
        
        
    @property
    def agent_dict(self):
        """
        Return the dictionary of AgentManager instances.
        """
        return self._am_dict

    def _collect_comm_outputs(self, data_type):
        """Build a {agent_id: data} dict for the given data_type using buffered histories."""
        if not hasattr(self, 'comm_manager') or self.comm_manager is None:
            return {}
        outputs = {}
        history_accessor = {
            'localization': 'get_history_localization',
            'perception': 'get_history_perception',
            'mapping': 'get_history_mapping',
            'planning': 'get_history_planning',
            'control': 'get_history_control',
        }
        accessor_name = history_accessor.get(data_type)
        if accessor_name is None:
            return outputs
        for agent_id, buffer in self.comm_manager.iter_agent_buffers():
            history_fn = getattr(buffer, accessor_name)
            data = self.comm_manager.process_history(data_type, history_fn())
            if data is not None:
                outputs[agent_id] = data
        return outputs
        
    def __call__(self):
        """
        Run the simulation step.
        """
        
        #############################
        # Localization & Perception #
        #############################
        
        for agent in self.agent_dict.values():
            agent.update_localization()
            agent.update_perception()
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.sync_localization()
            self.comm_manager.sync_perception()
            # TODO: Support traking ouputs
            
        localization_outputs = self._collect_comm_outputs('localization')
        perception_outputs = self._collect_comm_outputs('perception')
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
            agent.update_mapping(localization_data=localization_outputs, 
                                 perception_data=perception_outputs)
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.sync_mapping()
            
        mapping_outputs = self._collect_comm_outputs('mapping')
        
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_mapping(mapping_outputs)
        
        ############
        # Planning #
        ############
        for agent in self.agent_dict.values():
            agent.update_planning(localization_data=localization_outputs, 
                                  perception_data=perception_outputs,
                                  mapping_data=mapping_outputs)
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.sync_planning()
            
        planning_outputs = self._collect_comm_outputs('planning')
        
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_planning(planning_outputs)
        
        ###########
        # Control #
        ###########
        
        for agent in self.agent_dict.values():
            control_signal = agent.update_control(localization_data=localization_outputs,
                                                  planning_outputs=planning_outputs)
            
        for agent in self.agent_dict.values():
            agent.update_safety()
            
        
        # @TODO seem to be duplicated with the tick function. Consider deleting it after testing.
        self.comm_manager.tick()
        
    
    def tick(self, timeout):
        """
        Execute one simulation tick.
        """
        settings = CarlaDataProvider.get_world().get_settings()
        DT = settings.fixed_delta_seconds
        if self._airsim_client:
            self._airsim_client.simPause(False)  
            self._airsim_client.simContinueForTime(DT) 
            self._airsim_client.simPause(True)
            self.sync_drone_pos()
        CarlaDataProvider.get_world().tick(timeout)
            
        if hasattr(self, 'eval_manager'):
            self.eval_manager.eval_timestamp()
            self.eval_manager.tick()
            
        if hasattr(self, 'comm_manager'):
            self.comm_manager.tick()
            
    
    def sync_drone_pos(self):
        """
        Sync drone position with the carla world.
        """
        for agent in self.agent_dict.values():
            if agent.type == 'drone':
                drone_pos = self._airsim_client.getMultirotorState(vehicle_name=agent.drone_name).kinematics_estimated
                new_loc = convert_airsim_to_carla(drone_pos.position)
                new_rot = convert_airsim_quaternion_to_carla_rotation(drone_pos.orientation, force_bev=True)
                new_transform = carla.Transform(new_loc, new_rot)
                agent.drone.set_transform(new_transform)
                