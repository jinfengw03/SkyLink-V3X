# -*- coding: utf-8 -*-

"""Behavior planning module
"""

# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib


import math
import random
import sys

import numpy as np
import carla

from skylink.utils.misc import get_speed, positive, cal_distance_angle
from autonomy.planning.collision_check import CollisionChecker
from autonomy.planning.local_planner_behavior import LocalPlanner
from autonomy.planning.global_route_planner import GlobalRoutePlanner
from autonomy.planning.global_route_planner_dao import GlobalRoutePlannerDAO
from autonomy.planning.planer_debug_helper import PlanDebugHelper
        

class BehaviorAgent(object):
    """
    A modulized version of carla BehaviorAgent.

    Parameters
    ----------
    vehicle : carla.Vehicle
        The carla.Vehicle. We need this class to spawn our gnss and imu sensor.

    carla_map : carla.map
        The carla HD map for simulation world.

    config_yaml : dict
        The configuration dictionary of the localization module.

    Attributes
    ----------
    _ego_pos : carla.position
        Posiion of the ego vehicle.

    _ego_speed : float
        Speed of the ego vehicle.

    _map : carla.map
        The HD map of the current simulation world.

    max_speed : float
        The current speed limit of the ego vehicles.

    break_distance : float
        The current distance needed for ego vehicle to reach a steady stop.

    _collision_check : collisionchecker
        A collision check class to estimate the collision with front obstacle.

    ignore_traffic_light : boolean
        Boolean indicator of whether to ignore traffic light.

    overtake_allowed : boolean
        Boolean indicator of whether to allow overtake.

    _local_planner : LocalPlanner
        A carla local planner class for behavior planning.

    lane_change_allowed : boolean
        Boolean indicator of whether the lane change is allowed.

    white_list : list
        The white list contains all position of target
        platoon member for joining.

    obstacle_vehicles : list
        The list contains all obstacle vehicles nearby.

    objects : dict
        The dictionary that contains all kinds of objects nearby.

    debug_helper : PlanDebugHelper
        The helper class that help with the debug functions.
    """

    def __init__(self, vehicle, carla_map, config_yaml, comm_manager):

        self.vehicle = vehicle
        self._agent_id = vehicle.id
        # ego pos(transform) and speed(km/h) retrieved from localization module
        self._ego_pos = None
        self._ego_speed = 0.0
        self._map = carla_map
        self._comm_manager = comm_manager

        # speed related, check yaml file to see the meaning
        self.max_speed = config_yaml['max_speed']
        self.tailgate_speed = config_yaml['tailgate_speed']
        self.speed_lim_dist = config_yaml['speed_lim_dist']
        self.speed_decrease = config_yaml['speed_decrease']

        # safety related
        self.safety_time = config_yaml['safety_time']
        self.emergency_param = config_yaml['emergency_param']
        self.break_distance = 0
        self.ttc = 1000
        # collision checker
        self._collision_check = CollisionChecker(
            time_ahead=config_yaml['collision_time_ahead'])
        self.ignore_traffic_light = config_yaml['ignore_traffic_light']
        self.overtake_allowed = config_yaml['overtake_allowed']
        self.overtake_allowed_origin = config_yaml['overtake_allowed']
        self.overtake_counter = 0
        # used to indicate whether a vehicle is on the planned path
        self.hazard_flag = False

        # route planner related
        self._global_planner = None
        self.start_waypoint = None
        self.end_waypoint = None
        self._sampling_resolution = config_yaml['sample_resolution']

        # intersection agent related
        self.light_state = "Red"
        self.light_id_to_ignore = -1
        self.stop_sign_wait_count = 0

        # trajectory planner
        self._local_planner = LocalPlanner(
            self, carla_map, config_yaml['local_planner'])
        # Force-enable local planner debug visualization for diagnosis
        # (shows waypoint_buffer in blue and spline debug in green)
        try:
            self._local_planner.debug = False
            self._local_planner.debug_trajectory = False
        except Exception:
            pass

        # special behavior rlated
        self.car_following_flag = False
        # lane change allowed flag
        self.lane_change_allowed = True
        # destination temp push flag
        self.destination_push_flag = 0

        # white list of vehicle managers that the cav does not consider as
        # obstacles
        self.white_list = []
        self.obstacle_vehicles = []
        self.objects = {}

        # debug helper
        self.debug_helper = PlanDebugHelper(self.vehicle.id)
        # print message in debug mode
        self.debug = False if 'debug' not in \
                              config_yaml else config_yaml['debug']

        # interaction-aware predictive conflict handling
        # states: NORMAL, YIELD_BRAKE, PROCEED_CONFLICT, RECOVERY (optional)
        self.interaction_state = "NORMAL"
        self.interaction_state_timer = 0
        self.conflict_clear_counter = 0
        self.conflict_persist_counter = 0
        self.last_conflict_actor_id = None
        self.predictive_cfg = {
            'horizon_s': 6.5,          # lookahead in seconds
            'dt_s': 0.05,               # sampling step for prediction
            'dist_thresh': 6.0,       # conflict distance threshold (m)
            'ttc_yield_s': 2.5,       # TTC threshold to trigger yield
            'clear_hysteresis': 5,    # ticks without conflict before clearing state
            'proceed_cap_kmh': 15.0   # speed cap when proceeding under conflict
        }

        # for global planned route
        self.initial_global_route = None

    def update_information(self, ego_pos, ego_speed, objects):
        """
        Update the perception and localization information
        to the behavior agent.

        Parameters
        ----------
        ego_pos : carla.Transform
            Ego position from localization module.

        ego_speed : float
            km/h, ego speed.

        objects : dict
            Objects detection results from perception module.
        """
        objects = objects['detected_objects']
        
        # update localization information
        self._ego_speed = ego_speed
        self._ego_pos = ego_pos
        self.break_distance = self._ego_speed / 3.6 * self.emergency_param
        # print("ego_pos: ", ego_pos)
        # print("ego_speed: ", ego_speed)
        # for obj in objects:
        #     print("obj: ", obj['actor'].get_location())
        #     print("blueprint: ", obj['actor'].type_id)
        # import pdb; pdb.set_trace()
        # update the localization info to trajectory planner
        self.get_local_planner().update_information(ego_pos, ego_speed)
        # TODO: 
        self.objects = {
            'vehicles': [obj['actor'] for obj in objects if obj['is_dynamic']],
            'traffic_lights': [obj['actor'] for obj in objects if obj['is_traffic_light']],
        }
        


        # self.objects = objects
        # current version only consider about vehicles
        obstacle_vehicles = self.objects['vehicles']
        # TODO: Here we should not have full object information. Instead, all we know is the bounding box of the object.
        self.obstacle_vehicles = self.white_list_match(obstacle_vehicles)
        
        print(f"[Agent {self.vehicle.id}] Perception: {len(obstacle_vehicles)} vehicles detected, {len(self.obstacle_vehicles)} after whitelist filter")

        # update the debug helper
        self.debug_helper.update(ego_speed, self.ttc)

        if self.ignore_traffic_light:
            self.light_state = "Green"
        else:
            # This method also includes stop signs and intersections.
            self.light_state = str(self.vehicle.get_traffic_light_state())

    def add_white_list(self, vm):
        """
        Add vehicle manager to white list.
        """
        self.white_list.append(vm)

    def white_list_match(self, obstacles):
        """
        Match the detected obstacles with the white list.
        Remove the obstacles that are in white list.
        The white list contains all position of target platoon
        member for joining.

        Parameters
        ----------
        obstacles : list
            A list of carla.Vehicle or ObstacleVehicle

        Returns
        -------
        new_obstacle_list : list
            The new list of obstacles.
        """
        new_obstacle_list = []

        for o in obstacles:
            flag = False
            o_x = o.get_location().x
            o_y = o.get_location().y

            o_waypoint = self._map.get_waypoint(o.get_location())
            o_lane_id = o_waypoint.lane_id

            for vm in self.white_list:
                pos = vm.v2x_manager.get_ego_pos()
                vm_x = pos.location.x
                vm_y = pos.location.y

                w_waypoint = self._map.get_waypoint(pos.location)
                w_lane_id = w_waypoint.lane_id

                # if the id is different, then not matched for sure
                if o_lane_id != w_lane_id:
                    continue

                if abs(vm_x - o_x) <= 3.0 and abs(vm_y - o_y) <= 3.0:
                    flag = True
                    break
            if not flag:
                new_obstacle_list.append(o)

        return new_obstacle_list

    def set_destination(
            self,
            start_location=None,
            end_location=None,
            clean=False,
            end_reset=True,
            clean_history=False,
            global_plan=None):
        """
        This method creates a list of waypoints from agent's
        position to destination location based on the route returned
        by the global router.

        Parameters
        ----------
        end_reset : boolean
            Flag to reset the waypoint queue.

        start_location : carla.location
            Initial position.

        end_location : carla.location
            Final position.

        clean : boolean
            Flag to clean the waypoint queue.

        clean_history : boolean
            Flag to clean the waypoint history.
        """
        if global_plan:
            if end_reset:
                self.end_waypoint = global_plan[-1][0]
            self._local_planner.set_global_plan(global_plan, clean)
            return
        
        if clean:
            self.get_local_planner().get_waypoints_queue().clear()
            self.get_local_planner().get_trajectory().clear()
            self.get_local_planner().get_waypoint_buffer().clear()
        if clean_history:
            self.get_local_planner().get_history_buffer().clear()

        self.start_waypoint = self._map.get_waypoint(start_location)

        # make sure the start waypoint is behind the vehicle
        if self._ego_pos:
            cur_loc = self._ego_pos.location
            cur_yaw = self._ego_pos.rotation.yaw
            _, angle = cal_distance_angle(
                self.start_waypoint.transform.location, cur_loc, cur_yaw)

            while angle > 90:
                self.start_waypoint = self.start_waypoint.next(1)[0]
                _, angle = cal_distance_angle(
                    self.start_waypoint.transform.location, cur_loc, cur_yaw)

        end_waypoint = self._map.get_waypoint(end_location)
        if end_reset:
            self.end_waypoint = end_waypoint

        route_trace = self._trace_route(self.start_waypoint, end_waypoint)

        # TODO: why is the last waypoint not showing in the trace_route return results
        if self.initial_global_route is None:
            self.initial_global_route = route_trace
            # self.initial_global_route.append((end_waypoint, None))

        self._local_planner.set_global_plan(route_trace, clean)

    def get_local_planner(self):
        """
        return the local planner
        """
        return self._local_planner

    def reroute(self, spawn_points):
        """
        This method implements re-routing for vehicles
        approaching its destination.  It finds a new target and
         computes another path to reach it.

        Parameters
        ----------
        spawn_points : list
            List of possible destinations for the agent.
        """
        if self.debug:
            print("Target almost reached, setting new destination...")
        random.shuffle(spawn_points)
        new_start = \
            self._local_planner.waypoints_queue[-1][0].transform.location
        destination = spawn_points[0].location if \
            spawn_points[0].location != new_start else spawn_points[1].location
        if self.debug:
            print("New destination: " + str(destination))

        self.set_destination(new_start, destination)

    def _trace_route(self, start_waypoint, end_waypoint):
        """
        This method sets up a global router and returns the
        optimal route from start_waypoint to end_waypoint.

        Parameters
        ----------
        start_waypoint : carla.waypoint
            Initial position.

        end_waypoint : carla.waypoint
            Final position.
        """
        # Setting up global router
        if self._global_planner is None:
            wld = self.vehicle.get_world()
            dao = GlobalRoutePlannerDAO(
                wld.get_map(), sampling_resolution=self._sampling_resolution)
            grp = GlobalRoutePlanner(dao)
            grp.setup()
            self._global_planner = grp

        # Obtain route plan
        route = self._global_planner.trace_route(
            start_waypoint.transform.location,
            end_waypoint.transform.location)

        return route

    def traffic_light_manager(self, waypoint):
        """
        This method is in charge of behaviors for red lights and stops.
        WARNING: What follows is a proxy to avoid having a car brake after
        running a yellow light. This happens because the car is still under
        the influence of the semaphore, even after passing it.
        So, the semaphore id is temporarely saved to ignore it and go around
        this issue, until the car is near a new one.

        Parameters
        ----------
        waypoint : carla.waypoint
            Current waypoint of the agent.

        """

        light_id = self.vehicle.get_traffic_light(
        ).id if self.vehicle.get_traffic_light() is not None else -1

        # this is the case where the vehicle just pass a stop sign, and won't
        # stop at any stop sign in the next 4 seconds.
        if 60 <= self.stop_sign_wait_count < 240:
            self.stop_sign_wait_count += 1
        elif self.stop_sign_wait_count >= 240:
            self.stop_sign_wait_count = 0

        if self.light_state == "Red":
            # when light state is red and light id is -1, it means the vehicle
            # is near a stop sign.
            if light_id == -1:
                # we force the vehicle wait for 2 sceconds in front of the
                # stop sign
                if self.stop_sign_wait_count < 60:
                    self.stop_sign_wait_count += 1
                    # indicate emergent stop needed
                    return 1
                # After pass a stop sign, the vehicle shouldn't stop at
                # the stop sign in the opposite direction
                else:
                    # indicate no need to stop
                    return 0

            if not waypoint.is_junction and (
                    self.light_id_to_ignore != light_id or light_id == -1):
                return 1
            elif waypoint.is_junction and light_id != -1:
                self.light_id_to_ignore = light_id
        if self.light_id_to_ignore != light_id:
            self.light_id_to_ignore = -1
        return 0

    def collision_manager(self, rx, ry, ryaw, waypoint, adjacent_check=False):
        """
        This module is in charge of warning in case of a collision.

        Parameters
        ----------
        rx : float
            x coordinates of plan path.

        ry : float
            y coordinates of plan path.

        ryaw : float
            yaw angle.

        waypoint : carla.waypoint
            current waypoint of the agent.

        adjacent_check : boolean
            Whether it is a check for adjacent lane.
        """

        def dist(v):
            return v.get_location().distance(waypoint.transform.location)


        

        vehicle_state = False
        min_distance = 100000
        target_vehicle = None

        for vehicle in self.obstacle_vehicles:
            collision_free = self._collision_check.collision_circle_check(
                rx, ry, ryaw, vehicle, self._ego_speed / 3.6, self._map,
                adjacent_check=adjacent_check)
            if not collision_free:
                vehicle_state = True

                # the vehicle length is typical 3 meters,
                # so we need to consider that when calculating the distance
                distance = positive(dist(vehicle) - 3)

                if distance < min_distance:
                    min_distance = distance
                    target_vehicle = vehicle

        return vehicle_state, target_vehicle, min_distance

    def _predictive_conflict(self, rx, ry, ego_speed_kmh):
        """Predict short-horizon conflicts using constant-velocity projection.

        Returns
        -------
        conflict : bool
            Whether a predicted conflict exists.
        ttc_min : float or None
            Minimum time-to-conflict (s) if conflict.
        actor_conflict : carla.Actor or None
            The actor causing the earliest conflict.
        oncoming : bool
            Whether relative heading suggests an oncoming vehicle.
        """
        if len(rx) == 0 or len(ry) == 0 or len(self.obstacle_vehicles) == 0:
            return False, None, None, False

        cfg = self.predictive_cfg
        dt = cfg['dt_s']
        horizon = cfg['horizon_s']
        dist_thresh = cfg['dist_thresh']
        # dynamic radius-based threshold using actor bounding boxes
        ego_bb = getattr(self.vehicle, 'bounding_box', None)
        ego_radius = math.hypot(getattr(ego_bb.extent, 'x', 1.2), getattr(ego_bb.extent, 'y', 0.9)) if ego_bb else 1.8
        safety_pad = 1.0

        ego_speed_ms = max(ego_speed_kmh / 3.6, 0.1)

        # precompute ego path samples along rx/ry with constant speed
        times = np.arange(0.0, horizon + 1e-3, dt)
        ego_samples = []
        for t in times:
            ds = ego_speed_ms * t
            idx = min(len(rx) - 1, int(ds / 0.1))  # rx/ry are ~0.1 m spaced
            ego_samples.append((rx[idx], ry[idx]))

        # ego forward unit vector
        ego_yaw = math.radians(self._ego_pos.rotation.yaw)
        ego_fwd = np.array([math.cos(ego_yaw), math.sin(ego_yaw)])
        ego_vel_vec = ego_fwd * ego_speed_ms
        ego_wp = self._map.get_waypoint(self._ego_pos.location) if hasattr(self, '_map') else None

        ego_dirs = []
        if len(ego_samples) > 1:
            for i in range(len(ego_samples)):
                if i < len(ego_samples) - 1:
                    delta = np.array(ego_samples[i + 1]) - np.array(ego_samples[i])
                else:
                    delta = np.array(ego_samples[i]) - np.array(ego_samples[i - 1])
                norm = np.linalg.norm(delta)
                if norm < 1e-3:
                    ego_dirs.append(ego_fwd)
                else:
                    ego_dirs.append(delta / norm)
        else:
            ego_dirs = [ego_fwd]

        ttc_min = None
        actor_conflict = None
        oncoming_flag = False

        for actor in self.obstacle_vehicles:
            loc = actor.get_location()
            vel = actor.get_velocity()
            vel_vec = np.array([vel.x, vel.y])
            speed_obs = np.linalg.norm(vel_vec)

            # find closest approach over the horizon
            best_dist = None
            best_t = None
            best_obs_pos = None
            best_ego_pos = None
            best_lateral = None
            best_longitudinal = None
            for step, t in enumerate(times):
                obs_pos = np.array([loc.x, loc.y]) + vel_vec * t
                ego_pos_xy = np.array(ego_samples[step])
                dist = np.linalg.norm(ego_pos_xy - obs_pos)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_t = t
                    best_obs_pos = obs_pos
                    best_ego_pos = ego_pos_xy
                    dir_vec = ego_dirs[step]
                    lat_vec = np.array([-dir_vec[1], dir_vec[0]])
                    rel_vec = obs_pos - ego_pos_xy
                    best_lateral = abs(np.dot(rel_vec, lat_vec))
                    best_longitudinal = np.dot(rel_vec, dir_vec)

            # dynamic threshold based on combined radii
            actor_bb = getattr(actor, 'bounding_box', None)
            actor_radius = math.hypot(getattr(actor_bb.extent, 'x', 1.2), getattr(actor_bb.extent, 'y', 0.9)) if actor_bb else 1.8
            dyn_thresh = max(dist_thresh, ego_radius + actor_radius + safety_pad)

            corridor_half_width = max(ego_radius, actor_radius) + 0.5
            if best_lateral is None or best_lateral > corridor_half_width:
                continue
            if best_longitudinal is not None and best_longitudinal < -actor_radius:
                continue

            if best_dist is None or best_dist > dyn_thresh:
                continue

            # Require a meaningful closing speed at closest approach
            rel_vel = vel_vec - ego_vel_vec
            dir_vec = (best_obs_pos - best_ego_pos) / (best_dist + 1e-6)
            closing_speed = np.dot(rel_vel, dir_vec)
            if closing_speed <= 0.5:  # m/s; ignore stationary or opening gaps
                continue

            ttc_candidate = best_t
            if ttc_min is None or ttc_candidate < ttc_min:
                ttc_min = ttc_candidate
                actor_conflict = actor
                # oncoming if headings roughly opposite or closing fast
                if speed_obs > 0.5:
                    obs_dir = vel_vec / (speed_obs + 1e-6)
                    oncoming_flag = np.dot(obs_dir, ego_fwd) < -0.3
                else:
                    oncoming_flag = False

        return ttc_min is not None, ttc_min, actor_conflict, oncoming_flag

    def _draw_conflict_debug(self, actor_conflict, ttc_min):
        """Visualize conflict actor and link when debug is enabled."""
        if not actor_conflict:
            return
        try:
            world = self.vehicle.get_world()
            color = carla.Color(255, 64, 64)
            loc = actor_conflict.get_location()
            # draw box around the conflict actor
            try:
                bbox = actor_conflict.bounding_box
                tf = actor_conflict.get_transform()
                world.debug.draw_box(bbox, tf.rotation, tf.location, thickness=0.08, color=color, life_time=0.3)
            except Exception:
                pass
            # draw line from ego to conflict actor
            try:
                world.debug.draw_line(self._ego_pos.location, loc, thickness=0.05, color=color, life_time=0.3)
            except Exception:
                pass
            # annotate id and TTC
            try:
                label = f"CF id={actor_conflict.id} ttc={ttc_min:.1f}s" if ttc_min is not None else f"CF id={actor_conflict.id}"
                world.debug.draw_string(loc + carla.Location(z=2.5), label, color=color, life_time=0.4, draw_shadow=False)
            except Exception:
                pass
        except Exception:
            pass

    def _has_priority_over(self, other_actor):
        """Deterministic priority rule to avoid mutual yield deadlocks."""
        if other_actor is None:
            return True
        try:
            return int(self.vehicle.id) < int(other_actor.id)
        except Exception:
            return True

    def _update_interaction_state(self, conflict, ttc_min, actor_conflict):
        """Update finite-state interaction controller with hysteresis."""
        cfg = self.predictive_cfg
        if conflict and ttc_min is not None and ttc_min <= cfg['ttc_yield_s']:
            self.conflict_persist_counter += 1
            self.conflict_clear_counter = 0
            self.last_conflict_actor_id = actor_conflict.id if actor_conflict else None
            if self._has_priority_over(actor_conflict):
                # keep moving but capped speed
                self.interaction_state = "PROCEED_CONFLICT"
            else:
                # yield with braking
                self.interaction_state = "YIELD_BRAKE"
        else:
            self.conflict_clear_counter += 1
            self.conflict_persist_counter = 0
            if self.conflict_clear_counter >= cfg['clear_hysteresis']:
                self.interaction_state = "NORMAL"
                self.last_conflict_actor_id = None

        self.interaction_state_timer += 1

    def overtake_management(self, obstacle_vehicle):
        """
        Overtake behavior.

        Parameters
        ----------
        obstacle_vehicle : carla.vehicle
            The obstacle vehicle.

        Return
        ------
        vehicle_state : boolean
            Flag indicating whether the vehicle is in dangerous state.
        """
        # obstacle vehicle's location
        obstacle_vehicle_loc = obstacle_vehicle.get_location()
        obstacle_vehicle_wpt = self._map.get_waypoint(obstacle_vehicle_loc)

        # whether a lane change is allowed
        left_turn = obstacle_vehicle_wpt.left_lane_marking.lane_change
        right_turn = obstacle_vehicle_wpt.right_lane_marking.lane_change

        # left and right waypoint of the obstacle vehicle
        left_wpt = obstacle_vehicle_wpt.get_left_lane()
        right_wpt = obstacle_vehicle_wpt.get_right_lane()

        # if the vehicle is able to operate left overtake
        if (left_turn == carla.LaneChange.Left or left_turn ==
            carla.LaneChange.Both) and \
                left_wpt and \
                obstacle_vehicle_wpt.lane_id * left_wpt.lane_id > 0 and \
                left_wpt.lane_type == carla.LaneType.Driving:
            # this not the real plan path, but just a quick path to check
            # collision
            rx, ry, ryaw = self._collision_check.adjacent_lane_collision_check(
                ego_loc=self._ego_pos.location, target_wpt=left_wpt,
                carla_map=self._map,
                overtake=True, world=self.vehicle.get_world())
            vehicle_state, _, _ = self.collision_manager(
                rx, ry, ryaw, self._map.get_waypoint(
                    self._ego_pos.location), True)
            if not vehicle_state:
                print("left overtake is operated")
                self.overtake_counter = 100
                next_wpt_list = left_wpt.next(self._ego_speed / 3.6 * 6)
                if len(next_wpt_list) == 0:
                    return True

                next_wpt = next_wpt_list[0]
                left_wpt = left_wpt.next(5)[0]
                self.set_destination(
                    left_wpt.transform.location,
                    next_wpt.transform.location,
                    clean=True,
                    end_reset=False)
                return vehicle_state

        if (right_turn == carla.LaneChange.Right or right_turn ==
            carla.LaneChange.Both) and \
                right_wpt and \
                obstacle_vehicle_wpt.lane_id * right_wpt.lane_id > 0 \
                and right_wpt.lane_type == carla.LaneType.Driving:
            rx, ry, ryaw = self._collision_check.adjacent_lane_collision_check(
                ego_loc=self._ego_pos.location,
                target_wpt=right_wpt,
                overtake=True,
                carla_map=self._map,
                world=self.vehicle.get_world())

            vehicle_state, _, _ = self.collision_manager(
                rx, ry, ryaw, self._map.get_waypoint(
                    self._ego_pos.location), True)
            if not vehicle_state:
                print("right overtake is operated")
                self.overtake_counter = 100
                next_wpt_list = right_wpt.next(self._ego_speed / 3.6 * 6)
                if len(next_wpt_list) == 0:
                    return True

                next_wpt = next_wpt_list[0]
                right_wpt = right_wpt.next(5)[0]
                self.set_destination(
                    right_wpt.transform.location,
                    next_wpt.transform.location,
                    clean=True,
                    end_reset=False)
                return vehicle_state

        return True

    def lane_change_management(self):
        """
        Identify whether a potential hazard exits if operating lane change.

        Returns
        -------
        vehicle_state : boolean
            Whether the lane change is dangerous.
        """
        ego_wpt = self._map.get_waypoint(self._ego_pos.location)
        ego_lane_id = ego_wpt.lane_id
        target_wpt = None

        # check the closest waypoint on the adjacent lane
        for wpt in self.get_local_planner().get_waypoint_buffer():
            if wpt[0].lane_id != ego_lane_id:
                target_wpt = wpt[0]
                break
        if not target_wpt:
            return True

        rx, ry, ryaw = self._collision_check.adjacent_lane_collision_check(
            ego_loc=self._ego_pos.location,
            target_wpt=target_wpt,
            overtake=False,
            carla_map=self._map,
            world=self.vehicle.get_world())
        vehicle_state, _, _ = self.collision_manager(
            rx, ry, ryaw, self._map.get_waypoint(
                self._ego_pos.location), adjacent_check=True)
        return not vehicle_state

    def car_following_manager(self, vehicle, distance, target_speed=None):
        """
        Module in charge of car-following behaviors when there's
        someone in front of us.

        Parameters
        ----------
        vehicle : carla.vehicle)
            Leading vehicle to follow.

        distance : float
            distance from leading vehicle.

        target_speed : float
            The target car following speed.

        Returns
        -------
        target_speed : float
            The target speed for the next step.

        target_loc : carla.Location
            The target location.
        """
        if not target_speed:
            target_speed = self.max_speed - self.speed_lim_dist

        vehicle_speed = get_speed(vehicle)

        delta_v = max(1, (self._ego_speed - vehicle_speed) / 3.6)
        ttc = distance / delta_v if delta_v != 0 else distance / \
                                                      np.nextafter(0., 1.)
        self.ttc = ttc
        # Under safety time distance, slow down.
        if self.safety_time > ttc > 0.0:
            target_speed = min(positive(vehicle_speed - self.speed_decrease),
                               target_speed)

        # Actual safety distance area, try to follow the speed of the vehicle
        # in front.
        else:
            target_speed = 0 if vehicle_speed == 0 else \
                min(vehicle_speed + 1,
                    target_speed)
        return target_speed

    def is_intersection(self, objects, waypoint_buffer):
        """
        Check the next waypoints is near the intersection. This is done by
        check the distance between the waypoints and the traffic light.

        Parameters
        ----------
        objects : dict
            The dictionary contains all objects info.

        waypoint_buffer : deque
            The waypoint buffer.

        Returns
        -------
        is_junc : boolean
            Whether there is any future waypoint in the junction shortly.
        """
        for tl in objects['traffic_lights']:
            for wpt, _ in waypoint_buffer:
                distance = \
                    tl.get_location().distance(wpt.transform.location)
                if distance < 20:
                    return True
        return False

    def is_close_to_destination(self):
        """
        Check if the current ego vehicle's position is close to destination

        Returns
        -------
        flag : boolean
            It is True if the current ego vehicle's position is close to destination

        """
        flag = abs(self._ego_pos.location.x - self.end_waypoint.transform.location.x) <= 10 and \
               abs(self._ego_pos.location.y - self.end_waypoint.transform.location.y) <= 10
        return flag

    def check_lane_change_permission(self, lane_change_allowed, collision_detector_enabled, rk):
        """
        Check if lane change is allowed.
        Several conditions will influence the result such as the road curvature, collision detector, overtake and push status.
        Please refer to the code for complete conditions.

        Parameters
        ----------
        lane_change_allowed : boolean
            Previous lane change permission.

        collision_detector_enabled : boolean
            True if collision detector is enabled.

        rk : list
            List of planned path points' curvatures.

        Returns
        -------
        lane_change_enabled : boolean
            True if lane change is allowed


        """
        # the lane change is forbidden if driving within a large curve
        if len(rk) > 2 and np.mean(np.abs(np.array(rk))) > 0.04:
            lane_change_allowed = False
        # change the lane change permission only when all of the following conditions are satisfied:
        # * collision detector is enabled : otherwise we won't perform collision check for lane change.
        # * lane id changes and lane lateral changes : makes sure it is indeed a lane change happen in our planned route.
        # * overtake hasn't happened : if previously we have been doing an overtake, then lane change should not be allowed.
        # * destination is not pushed : if we have been doing destination pushed, then lane change should not be allowed.
        lane_change_enabled_flag = collision_detector_enabled and \
                                   self.get_local_planner().lane_id_change and \
                                   self.get_local_planner().lane_lateral_change and \
                                   self.overtake_counter <= 0 and \
                                   not self.destination_push_flag
        if lane_change_enabled_flag:
            lane_change_allowed = lane_change_allowed and self.lane_change_management()
            # if not lane_change_allowed:
            #     print("lane change not allowed")

        return lane_change_allowed

    def get_push_destination(self, ego_vehicle_wp, is_intersection):
        """
        Get the destination for push operation.

        Parameters
        ----------
        ego_vehicle_wp : carla.waypoint
            Ego vehicle's waypoint.

        is_intersection : boolean
            True if in the intersection.

        Returns
        -------
        reset_target : carla.waypoint
            Temporal push destination.

        """
        waypoint_buffer = self.get_local_planner().get_waypoint_buffer()
        reset_index = len(waypoint_buffer) // 2

        # when it comes to the intersection, we need to use the future
        # waypoint to make sure the next waypoint is at the same lane
        # if is_intersection:
        #     reset_target = waypoint_buffer[reset_index][0].next(max(self._ego_speed / 3.6, 10.0))[0]
        # else:
        reset_target = ego_vehicle_wp.next(max(self._ego_speed / 3.6 * 3, 10.0))[0]
        # if is_intersection:
        #     reset_target = waypoint_buffer[reset_index][0].next(
        #         max(self._ego_speed / 3.6, 10.0))[0]
        # else:
        #     reset_target = \
        #         ego_vehicle_wp.next(max(self._ego_speed / 3.6 * 3,
        #                                 10.0))[0]
        if self.debug:
            print(
                'Vehicle id: %d :destination pushed forward because of '
                'potential collision, reset destination :%f. %f, %f' %
                (self.vehicle.id, reset_target.transform.location.x,
                 reset_target.transform.location.y,
                 reset_target.transform.location.z))
        return reset_target

    def run_step(
            self,
            target_speed=None,
            collision_detector_enabled=True,
            lane_change_allowed=True):
        """
        Execute one step of navigation

        Parameters
        __________
        collision_detector_enabled : boolean
            Whether to enable collision detection.

        target_speed : float
            A manual order to achieve certain speed.

        lane_change_allowed : boolean
            Whether lane change is allowed. This is passed from
            platoon behavior agent.

        Returns
        -------
        control : carla.VehicleControl
            Vehicle control of the next step.
        """
        # retrieve ego location
        ego_vehicle_loc = self._ego_pos.location
        ego_vehicle_wp = self._map.get_waypoint(ego_vehicle_loc)
        waipoint_buffer = self.get_local_planner().get_waypoint_buffer()
        # ttc reset to 1000 at the beginning
        self.ttc = 1000
        # when overtake_counter > 0, another overtake/lane change is forbidden
        if self.overtake_counter > 0:
            self.overtake_counter -= 1

        # we reset destination push flag for every n rounds
        if self.destination_push_flag > 0:
            self.destination_push_flag -= 1

        # use traffic light to detect intersection
        is_intersection = self.is_intersection(self.objects, waipoint_buffer)

        # 0. Simulation ends condition
        if self.is_close_to_destination():
            print('Simulation is Over')
            sys.exit(0)

        # 1. Traffic light management
        if self.traffic_light_manager(ego_vehicle_wp) != 0:
            # return 0, None
            self._comm_manager.buffer_planning(self._agent_id, (0, None))
            return

        # 2. when the temporary route is finished, we return to the global route
        if len(self.get_local_planner().get_waypoints_queue()) == 0 \
                and len(self.get_local_planner().get_waypoint_buffer()) <= 2:
            if self.debug:
                print('Destination Reset!')
            # in case the vehicle is disabled overtaking function
            # at the beginning
            self.overtake_allowed = True and self.overtake_allowed_origin
            self.lane_change_allowed = True
            self.destination_push_flag = 0
            self.set_destination(
                ego_vehicle_loc,
                self.end_waypoint.transform.location,
                clean=True,
                clean_history=True)
        # intersection behavior. if the car is near a intersection, no overtake is allowed
        if is_intersection:
            self.overtake_allowed = False
        else:
            self.overtake_allowed = True and self.overtake_allowed_origin

        # Debug: dump waypoint buffer and ego lane before path generation
        try:
            if self._local_planner.debug:
                ego_waypoint = self._map.get_waypoint(self._ego_pos.location)
                print(f"[Agent {self.vehicle.id}] Ego waypoint lane_id={ego_waypoint.lane_id} loc=({ego_waypoint.transform.location.x:.2f},{ego_waypoint.transform.location.y:.2f})")
                wb = list(self.get_local_planner().get_waypoint_buffer())[:8]
                print(f"[Agent {self.vehicle.id}] Waypoint buffer (first {len(wb)}):")
                for i, (wp, _) in enumerate(wb):
                    loc = wp.transform.location
                    print(f"  [{i}] lane={wp.lane_id} junction={wp.is_junction} loc=({loc.x:.2f},{loc.y:.2f})")
        except Exception:
            # safe-guard: don't break planner if debug printing fails
            pass

        # Path generation based on the global route
        rx, ry, rk, ryaw = self._local_planner.generate_path()

        # check whether lane change is allowed
        self.lane_change_allowed = self.check_lane_change_permission(lane_change_allowed, collision_detector_enabled,
                                                                     rk)

        # Predictive conflict check (oncoming / merge) using short-horizon trajectories
        conflict, ttc_min, actor_conflict, oncoming = self._predictive_conflict(
            rx, ry, self._ego_speed)
        self._update_interaction_state(conflict, ttc_min, actor_conflict)
        interaction_cap_speed = None
        ttc_str = f"{ttc_min:.2f}" if ttc_min is not None else "N/A"
        if self.interaction_state == "YIELD_BRAKE":
            print(f"[Agent {self.vehicle.id}] PredictiveConflict: YIELD_BRAKE (ttc={ttc_str}s) actor={actor_conflict.id if actor_conflict else 'N/A'}")
            if self._local_planner.debug or self.debug:
                self._draw_conflict_debug(actor_conflict, ttc_min)
            self._comm_manager.buffer_planning(self._agent_id, (0, None))
            return
        elif self.interaction_state == "PROCEED_CONFLICT":
            # allow a higher cap when the commanded target speed is above the base cap
            base_cap = self.predictive_cfg['proceed_cap_kmh']
            # if the vehicle manager set a per-vehicle constant speed, prefer not to clip below it
            requested = getattr(self, '_requested_target_speed_kmh', None)
            if requested is None:
                requested = getattr(self, '_target_speed', None)
            if requested is not None:
                try:
                    interaction_cap_speed = max(base_cap, float(requested))
                except Exception:
                    interaction_cap_speed = base_cap
            else:
                interaction_cap_speed = base_cap
            print(f"[Agent {self.vehicle.id}] PredictiveConflict: PROCEED_CAP (ttc={ttc_str}s cap={interaction_cap_speed} km/h, base={base_cap} km/h, requested={requested}) actor={actor_conflict.id if actor_conflict else 'N/A'}")
            if self._local_planner.debug or self.debug:
                self._draw_conflict_debug(actor_conflict, ttc_min)

        # 3. Collision check
        is_hazard = False
        if collision_detector_enabled:
            is_hazard, obstacle_vehicle, distance = self.collision_manager(
                rx, ry, ryaw, ego_vehicle_wp)
            
        print(f"[Agent {self.vehicle.id}] Collision: hazard={is_hazard}, distance={distance if is_hazard else 'N/A'}, overtake_allowed={self.overtake_allowed}, overtake_counter={self.overtake_counter}")
        
        car_following_flag = False

        if not is_hazard:
            self.hazard_flag = False
            
        # 4. push case. Push the car to a temporary destination when original lane change action can't be executed
        # The case that the vehicle is doing lane change as planned
        # but found vehicle blocking on the other lane
        if not self.lane_change_allowed and \
                self.get_local_planner().potential_curved_road \
                and not self.destination_push_flag \
                and self.overtake_counter <= 0:
            self.overtake_allowed = False
            # get push destination based on intersection flag and current waypoint (rule-based)
            reset_target = self.get_push_destination(ego_vehicle_wp, is_intersection)
            # set the flag, so the push operation is not allowed for the next few frames.
            self.destination_push_flag = 90
            self.set_destination(
                ego_vehicle_loc,
                reset_target.transform.location,
                clean=True,
                end_reset=False)
            rx, ry, rk, ryaw = self._local_planner.generate_path()


        # 5. the case that vehicle is blocking in front and overtake not
        # allowed or it is doing overtaking the second condition is to
        # prevent successive overtaking
        elif is_hazard and (not self.overtake_allowed or
                            self.overtake_counter > 0
                            or self.get_local_planner().potential_curved_road):
            car_following_flag = True
            print(f"[Agent {self.vehicle.id}] Decision: CAR_FOLLOWING (overtake blocked)")
        # 6. overtake handeling
        elif is_hazard and self.overtake_allowed and \
                self.overtake_counter <= 0:
            obstacle_speed = get_speed(obstacle_vehicle)
            obstacle_lane_id = self._map.get_waypoint(obstacle_vehicle.get_location()).lane_id
            ego_lane_id = self._map.get_waypoint(self._ego_pos.location).lane_id
            # overtake the obstacle vehicle only when speed is bigger and the
            # lane id is the same
            if ego_lane_id == obstacle_lane_id:
                # this flag is used for transition from cut-in joining to back
                # joining
                self.hazard_flag = is_hazard
                # we only consider overtaking when speed is faster than the
                # front obstacle
                if self._ego_speed >= obstacle_speed - 5:
                    car_following_flag = self.overtake_management(obstacle_vehicle)
                    print(f"[Agent {self.vehicle.id}] Decision: OVERTAKE_ATTEMPT (ego_speed={self._ego_speed:.1f}, obs_speed={obstacle_speed:.1f})")
                else:
                    car_following_flag = True
                    print(f"[Agent {self.vehicle.id}] Decision: CAR_FOLLOWING (too slow to overtake)")


        # 7. Car following behavior
        if car_following_flag:
            if distance < max(self.break_distance, 3):
                print(f"[Agent {self.vehicle.id}] Action: EMERGENCY_BRAKE (distance={distance:.2f}m < break_distance={self.break_distance:.2f}m)")
                # return 0, None
                self._comm_manager.buffer_planning(self._agent_id, (0, None))
                return

            target_speed = self.car_following_manager(obstacle_vehicle, distance, target_speed)
            if interaction_cap_speed is not None:
                target_speed = min(target_speed, interaction_cap_speed)
            print(f"[Agent {self.vehicle.id}] Action: CAR_FOLLOWING (target_speed={target_speed:.1f})")
            target_speed, target_loc = self._local_planner.run_step(
                rx, ry, rk, target_speed=target_speed)
            # return target_speed, target_loc
            self._comm_manager.buffer_planning(self._agent_id, (target_speed, target_loc))
            return

        # 8. Normal behavior
        if interaction_cap_speed is not None:
            target_speed = interaction_cap_speed if target_speed is None else min(target_speed, interaction_cap_speed)
        print(f"[Agent {self.vehicle.id}] Action: NORMAL_DRIVING (target_speed={target_speed if target_speed else self.max_speed - self.speed_lim_dist:.1f})")
        target_speed, target_loc = self._local_planner.run_step(
            rx, ry, rk, target_speed=self.max_speed - self.speed_lim_dist
            if not target_speed else target_speed)
        self._comm_manager.buffer_planning(self._agent_id, (target_speed, target_loc))
        return
        # return target_speed, target_loc
