#!/usr/bin/env python

# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Module used to parse all the route and scenario configuration parameters.
"""
from collections import OrderedDict
import json
import math
import xml.etree.ElementTree as ET
from typing import List

import carla
from agents.navigation.local_planner import RoadOption
from srunner.scenarioconfigs.route_scenario_configuration import RouteScenarioConfiguration

# TODO  check this threshold, it could be a bit larger but not so large that we cluster scenarios.
TRIGGER_THRESHOLD = 2.0  # Threshold to say if a trigger position is new or repeated, works for matching positions
TRIGGER_ANGLE_THRESHOLD = 10  # Threshold to say if two angles can be considering matching when matching transforms.

# for loading predefined weathers while parsing routes
WEATHERS = {
        '1': carla.WeatherParameters.ClearNoon,
        '2': carla.WeatherParameters.ClearSunset,
        '3': carla.WeatherParameters.CloudyNoon,
        '4': carla.WeatherParameters.CloudySunset,
        '5': carla.WeatherParameters.WetNoon,
        '6': carla.WeatherParameters.WetSunset,
        '7': carla.WeatherParameters.MidRainyNoon,
        '8': carla.WeatherParameters.MidRainSunset,
        '9': carla.WeatherParameters.WetCloudyNoon,
        '10': carla.WeatherParameters.WetCloudySunset,
        '11': carla.WeatherParameters.HardRainNoon,
        '12': carla.WeatherParameters.HardRainSunset,
        '13': carla.WeatherParameters.SoftRainNoon,
        '14': carla.WeatherParameters.SoftRainSunset,
}


class RouteParser(object):

    """
    Pure static class used to parse all the route and scenario configuration parameters.
    """

    @staticmethod
    def parse_annotations_file(annotation_filename):
        """
        Return the annotations of which positions where the scenarios are going to happen.
        :param annotation_filename: the filename for the anotations file
        :return:
        """
        with open(annotation_filename, 'r') as f:
            annotation_dict = json.loads(f.read(), object_pairs_hook=OrderedDict)

        final_dict = OrderedDict()

        for town_dict in annotation_dict['available_scenarios']:
            final_dict.update(town_dict)

        return final_dict  # the file has a current maps name that is an one element vec

    @staticmethod
    def _parse_waypoints(parent_elem):
        """
        Extract a list of carla.Location from all direct/descendant <waypoint> elements
        under the given parent element.
        """
        waypoint_list = []
        for waypoint in parent_elem.iter('waypoint'):
            waypoint_list.append(
                carla.Location(
                    x=float(waypoint.attrib['x']),
                    y=float(waypoint.attrib['y']),
                    z=float(waypoint.attrib['z'])
                )
            )
        return waypoint_list

    # @staticmethod
    # def parse_routes_file(route_filename, scenario_file, single_route=None):
    #     """
    #     Returns a list of route elements.
    #     :param route_filename: the path to a set of routes.
    #     :param single_route: If set, only this route shall be returned
    #     :return: List of dicts containing the waypoints, id and town of the routes
    #     """

    #     list_route_descriptions = []
    #     tree = ET.parse(route_filename)
        
    #     for route in tree.iter("route"):

    #         route_id = route.attrib['id']
    #         if single_route and route_id != single_route:
    #             continue

    #         new_config = RouteScenarioConfiguration()
    #         new_config.town = route.attrib['town']
    #         new_config.name = "RouteScenario_{}".format(route_id)
    #         new_config.weather = RouteParser.parse_weather(route) # default: parse_weather(route)
    #         new_config.scenario_file = scenario_file

    #         # Support two route formats:
    #         # 1) Flat: <route> has many <waypoint> (treated as vehicle waypoints)
    #         # 2) Grouped: <route> has <vehicle>, <rsu>, <drone>/<drones>, each with its own <waypoint> list

    #         vehicle_elem = route.find('vehicle')
    #         rsu_elem = route.find('rsu')
    #         drone_elem = route.find('drone') or route.find('drones')

    #         if vehicle_elem is None and rsu_elem is None and drone_elem is None:
    #             # Backward-compatible: only <waypoint> under <route>
    #             waypoint_list = RouteParser._parse_waypoints(route)
    #             new_config.trajectory = waypoint_list  # keep legacy field for vehicle
    #         else:
    #             # Grouped format
    #             vehicle_wps = RouteParser._parse_waypoints(vehicle_elem) if vehicle_elem is not None else []
    #             rsu_wps = RouteParser._parse_waypoints(rsu_elem) if rsu_elem is not None else []
    #             drone_wps = RouteParser._parse_waypoints(drone_elem) if drone_elem is not None else []

    #             # Preserve backward compatibility: set .trajectory to vehicle waypoints
    #             new_config.trajectory = vehicle_wps

    #             # Also attach explicit trajectories for other actor types.
    #             # These attributes are added dynamically to RouteScenarioConfiguration.
    #             setattr(new_config, 'vehicle_trajectory', vehicle_wps)
    #             setattr(new_config, 'rsu_trajectory', rsu_wps)
    #             setattr(new_config, 'drone_trajectory', drone_wps)

    #         list_route_descriptions.append(new_config)

    #     return list_route_descriptions
    
    
    @staticmethod
    def parse_routes_file(route_filename, scenario_file, single_route=None):
        """
        Returns a list of route elements.
        :param route_filename: the path to a set of routes.
        :param single_route: If set, only this route shall be returned
        :return: List of RouteScenarioConfiguration with vehicle/rsu/drone descriptions
        """
        def _elements(parent, name: str):
            """Return a list of child elements that match either a singular tag or
            a grouped container tag (e.g., <rsu> or <rsus>...<rsu>)."""
            if parent is None:
                return []
            direct = list(parent.findall(name))
            if direct:
                return direct
            container = parent.find(f"{name}s")
            if container is None:
                return []
            return list(container.findall(name))

        def _parse_rsus(route_elem):
            """
            Parse RSUs. Each <rsu> must contain exactly one <waypoint>,
            which is used as its spawn point.
            Returns: List[carla.Location]
            """
            rsu_spawns = []
            for rsu in _elements(route_elem, 'rsu'):
                wps = RouteParser._parse_waypoints(rsu)
                assert len(wps) == 1, "Each <rsu> must have exactly ONE <waypoint>."
                id = rsu.attrib['id']
                rsu_spawns.append({
                    'waypoints': wps,
                    'name': f"rsu_{id}"
                })
            return rsu_spawns

        def _parse_drones(route_elem):
            """
            Parse Drones. Supports:
            - <drone mode="hovor|patrol|escort" escort_id="vehicle_1"> ... </drone>
            - or <drones><drone ...> ... </drone>*</drones>
            Returns: List[dict] with keys: 'waypoints': List[carla.Location],
            'mode': str, 'escort_id': Optional[str]
            """
            
            drone_specs = []
            for drone in _elements(route_elem, 'drone'):
                mode = drone.attrib.get('mode', None).strip().lower()
                escort_id = drone.attrib.get('escort_id')
                wps = RouteParser._parse_waypoints(drone)
                id = drone.attrib['id']
                if mode not in ('hover', 'patrol', 'escort'):
                    raise ValueError(
                        f"Invalid drone mode '{mode}'. Expected 'patrol', 'escort', or 'hover'.")
                elif mode == 'escort' and escort_id:
                    drone_specs.append({
                        'waypoints': wps,
                        'mode': mode,
                        'escort_id': escort_id,
                        'name': f"UAV{id}",
                        'height': wps[0].z
                    })
                elif mode == 'hover':
                    assert len(wps) == 1, "<drone mode='hover'> must have exactly ONE <waypoint>."
                    drone_specs.append({
                        'waypoints': wps,
                        'mode': mode,
                        'name': f"UAV{id}",
                        'height': wps[0].z
                    })
                elif mode == 'patrol':
                    drone_specs.append({
                        'waypoints': wps,
                        'mode': mode,
                        'name': f"UAV{id}",
                        'height': wps[0].z,
                        'patrol_radius': float(drone.attrib.get('patrol_radius', 10.0))
                    })
                else:
                    raise ValueError(
                        f"Drone mode '{mode}' requires an 'escort_id' attribute.")
                
            return drone_specs

        def _parse_static_vehicles(route_elem):
            """
            Parse statically parked vehicles from a custom <static_vehicles> block.
            Supported forms:
              <static_vehicles>
                 <vehicle id="S1"><waypoint x=".." y=".." z=".." yaw=".." pitch=".." roll=".."/></vehicle>
                 ...
              </static_vehicles>
            Each vehicle must provide exactly one <waypoint> with x,y,z and yaw.
            Returns: List[dict] with keys: 'loc': carla.Location, 'yaw': float, 'name': str
            """
            static_spawns = []
            sv_container = route_elem.find('static_vehicles')
            if sv_container is None:
                return static_spawns
            for veh in list(sv_container.findall('vehicle')):
                id_attr = veh.attrib.get('id', None)
                wps = list(veh.findall('waypoint'))
                if len(wps) != 1:
                    raise AssertionError("Each <static_vehicles>/<vehicle> must contain exactly ONE <waypoint>.")
                wp = wps[0]
                # Extract location and yaw (required). Tolerate missing pitch/roll.
                loc = carla.Location(x=float(wp.attrib['x']),
                                     y=float(wp.attrib['y']),
                                     z=float(wp.attrib['z']))
                yaw = float(wp.attrib.get('yaw', 0.0))
                name = f"static_{id_attr}" if id_attr is not None else f"static_{len(static_spawns)+1}"
                static_spawns.append({'loc': loc, 'yaw': yaw, 'name': name})
            return static_spawns

        list_route_descriptions = []
        tree = ET.parse(route_filename)

        for route in tree.iter("route"):

            route_id = route.attrib['id']
            if single_route and route_id != single_route:
                continue

            new_config = RouteScenarioConfiguration()
            new_config.town = route.attrib['town']
            new_config.name = "RouteScenario_{}".format(route_id)
            new_config.weather = RouteParser.parse_weather(route)
            new_config.scenario_file = scenario_file

            # Support two route formats:
            # 1) Flat: <route> has many <waypoint> (vehicle waypoints)
            # 2) Grouped: <route> has <vehicle>, <rsu>/<rsus>, <drone>/<drones>

            vehicle_elems = []
            v_direct = route.findall('vehicle')
            if v_direct:
                vehicle_elems = v_direct
            else:
                v_container = route.find('vehicles')
                if v_container is not None:
                    vehicle_elems = list(v_container.findall('vehicle'))

            rsu_spawns = _parse_rsus(route)
            drone_specs = _parse_drones(route)
            static_vehicle_spawns = _parse_static_vehicles(route)

            if not vehicle_elems:
                # Backward-compatible: only <waypoint> under <route>
                waypoint_list = RouteParser._parse_waypoints(route)
                new_config.trajectory = waypoint_list  # legacy vehicle trajectory
                setattr(new_config, 'vehicle_trajectory', waypoint_list)
                # Also expose a multi-vehicle list with a single trajectory for downstream consumers
                setattr(new_config, 'vehicle_trajectories', [waypoint_list])
            else:
                # Collect ALL <vehicle> blocks. The first still serves as legacy .trajectory
                vehicle_trajs = [RouteParser._parse_waypoints(veh) for veh in vehicle_elems]
                # Parse optional per-vehicle constant speeds and parked flags
                vehicle_speeds = []
                vehicle_parked_flags = []
                vehicle_blueprints = []
                vehicle_colors = []
                for veh in vehicle_elems:
                    v = None
                    is_parked = False
                    bp_id = None
                    color_val = None
                    # Prefer common attribute names if provided directly on <vehicle>
                    for key in ("speed_kmh", "constant_speed_kmh", "target_speed", "speed"):
                        if key in veh.attrib:
                            try:
                                v = float(veh.attrib[key])
                            except Exception:
                                v = None
                            break
                    # Fallback: look for a child <speed kmh="..."/> element
                    if v is None:
                        speed_child = veh.find('speed')
                        if speed_child is not None:
                            for key in ("kmh", "kmph", "value"):
                                if key in speed_child.attrib:
                                    try:
                                        v = float(speed_child.attrib[key])
                                    except Exception:
                                        v = None
                                    break
                    # Optional blueprint and color
                    if 'blueprint' in veh.attrib:
                        bp_id = veh.attrib['blueprint']
                    else:
                        bp_node = veh.find('blueprint')
                        if bp_node is not None:
                            bp_id = bp_node.attrib.get('id', None) or bp_node.text
                    if 'color' in veh.attrib:
                        color_val = veh.attrib['color']
                    else:
                        color_node = veh.find('color')
                        if color_node is not None:
                            color_val = color_node.attrib.get('value', None) or color_node.text
                    # Explicit parked flag takes precedence
                    parked_attr = veh.attrib.get('parked', None)
                    if isinstance(parked_attr, str) and parked_attr.lower() in ("1", "true", "yes"):
                        is_parked = True
                    # Zero (or near-zero) speed implies parked if not explicitly overridden
                    if not is_parked and v is not None:
                        try:
                            is_parked = abs(float(v)) < 1e-2
                        except Exception:
                            is_parked = False
                    vehicle_speeds.append(v)
                    vehicle_parked_flags.append(is_parked)
                    vehicle_blueprints.append(bp_id)
                    vehicle_colors.append(color_val)
                first_traj = vehicle_trajs[0] if len(vehicle_trajs) > 0 else []
                new_config.trajectory = first_traj  # keep backward compatibility
                setattr(new_config, 'vehicle_trajectory', first_traj)
                setattr(new_config, 'vehicle_trajectories', vehicle_trajs)
                # Only set speeds attribute if there is at least one explicit value
                if any(s is not None for s in vehicle_speeds):
                    setattr(new_config, 'vehicle_constant_speeds_kmh', vehicle_speeds)
                # Always expose parked flags so downstream can filter active egos
                setattr(new_config, 'vehicle_parked_flags', vehicle_parked_flags)
                # Also expose optional blueprint and color arrays aligned to vehicle_trajectories
                setattr(new_config, 'vehicle_blueprints', vehicle_blueprints)
                setattr(new_config, 'vehicle_colors', vehicle_colors)

            # Attach RSU spawns and Drone specifications to the config for later consumption.
            setattr(new_config, 'rsu_spawns', rsu_spawns)          # List[carla.Location]
            setattr(new_config, 'drone_specs', drone_specs)        # List[{'waypoints','mode','escort_id'}]
            setattr(new_config, 'static_vehicle_spawns', static_vehicle_spawns)  # List[{'loc': Location, 'yaw': float, 'name': str}]

            # Convenience: first vehicle waypoint can act as a seed for multi-ego spawning logic.
            if getattr(new_config, 'vehicle_trajectory', None):
                setattr(new_config, 'vehicle_seed_waypoint', new_config.vehicle_trajectory[0])

            list_route_descriptions.append(new_config)

        return list_route_descriptions
        

    @staticmethod
    def _parse_single_waypoint(parent_elem):
        """
        Extract exactly one waypoint and return it as carla.Location.
        Raises AssertionError if the count is not exactly one.
        """
        wps = RouteParser._parse_waypoints(parent_elem)
        assert len(wps) == 1, "Exactly one <waypoint> is required."
        return wps[0]
    

    @staticmethod
    def parse_weather(route):
        """
        Returns a carla.WeatherParameters with the corresponding weather for that route. If the route
        has no weather attribute, the default one is triggered.
        """

        route_weather = route.find("weather")

        if route_weather is None:

            weather = carla.WeatherParameters(sun_altitude_angle=70, cloudiness=30)

        else:
            weather = carla.WeatherParameters()
            for weather_attrib in route.iter("weather"):

                if 'cloudiness' in weather_attrib.attrib:
                    weather.cloudiness = float(weather_attrib.attrib['cloudiness']) 
                if 'precipitation' in weather_attrib.attrib:
                    weather.precipitation = float(weather_attrib.attrib['precipitation'])
                if 'precipitation_deposits' in weather_attrib.attrib:
                    weather.precipitation_deposits =float(weather_attrib.attrib['precipitation_deposits'])
                if 'wind_intensity' in weather_attrib.attrib:
                    weather.wind_intensity = float(weather_attrib.attrib['wind_intensity'])
                if 'sun_azimuth_angle' in weather_attrib.attrib:
                    weather.sun_azimuth_angle = float(weather_attrib.attrib['sun_azimuth_angle'])
                if 'sun_altitude_angle' in weather_attrib.attrib:
                    weather.sun_altitude_angle = float(weather_attrib.attrib['sun_altitude_angle'])
                if 'wetness' in weather_attrib.attrib:
                    weather.wetness = float(weather_attrib.attrib['wetness'])
                if 'fog_distance' in weather_attrib.attrib:
                    weather.fog_distance = float(weather_attrib.attrib['fog_distance'])
                if 'fog_density' in weather_attrib.attrib:
                    weather.fog_density = float(weather_attrib.attrib['fog_density'])
                if 'fog_falloff' in weather_attrib.attrib:
                    weather.fog_falloff = float(weather_attrib.attrib['fog_falloff'])

        return weather

    @staticmethod
    def parse_preset_weather(route):
        """
        Returns one of the 14 preset weather condition. If the route
        has no weather attribute, the default one is triggered.
        """

        if 'weather' not in route.attrib:
            weather = carla.WeatherParameters(sun_altitude_angle=70, cloudiness=30)
        else:
            weather = WEATHERS[route.attrib['weather']]

        return weather

    @staticmethod
    def check_trigger_position(new_trigger: OrderedDict, existing_triggers: OrderedDict):
        """
        Check if this trigger position already exists or if it is a new one.
        :param new_trigger:
        :param existing_triggers:
        :return:
        """

        for trigger_id in existing_triggers.keys():
            trigger = existing_triggers[trigger_id]
            dx = trigger['x'] - new_trigger['x']
            dy = trigger['y'] - new_trigger['y']
            distance = math.sqrt(dx * dx + dy * dy)

            dyaw = (trigger['yaw'] - new_trigger['yaw']) % 360
            if distance < TRIGGER_THRESHOLD \
                and (dyaw < TRIGGER_ANGLE_THRESHOLD or dyaw > (360 - TRIGGER_ANGLE_THRESHOLD)):
                return trigger_id

        return None

    @staticmethod
    def convert_waypoint_float(waypoint):
        """
        Convert waypoint values to float
        """
        waypoint['x'] = float(waypoint['x'])
        waypoint['y'] = float(waypoint['y'])
        waypoint['z'] = float(waypoint['z'])
        waypoint['yaw'] = float(waypoint['yaw'])

    @staticmethod
    def match_world_location_to_route(world_location: OrderedDict, route_description: List):
        """
        We match this location to a given route.
            world_location: trigger point
            route_description: list of waypoints
        Return:
            The first waypoint that is close enough to the trigger point or None
        """
        def match_waypoints(waypoint1, wtransform):
            """
            Check if waypoint1 and wtransform are similar
            """
            dx = float(waypoint1['x']) - wtransform.location.x
            dy = float(waypoint1['y']) - wtransform.location.y
            dz = float(waypoint1['z']) - wtransform.location.z
            dpos = math.sqrt(dx * dx + dy * dy + dz * dz)

            dyaw = (float(waypoint1['yaw']) - wtransform.rotation.yaw) % 360

            return dpos < TRIGGER_THRESHOLD \
                and (dyaw < TRIGGER_ANGLE_THRESHOLD or dyaw > (360 - TRIGGER_ANGLE_THRESHOLD))

        match_position = 0
        # TODO this function can be optimized to run on Log(N) time
        for route_waypoint in route_description:
            if match_waypoints(world_location, route_waypoint[0]):
                return match_position
            match_position += 1

        return None

    @staticmethod
    def get_scenario_type(scenario, match_position, trajectory):
        """
        Some scenarios have different types depending on the route.
        :param scenario: the scenario name
        :param match_position: the matching position for the scenarion
        :param trajectory: the route trajectory the ego is following
        :return: tag representing this subtype

        Also used to check which are not viable (Such as an scenario
        that triggers when turning but the route doesnt')
        WARNING: These tags are used at:
            - VehicleTurningRoute
            - SignalJunctionCrossingRoute
        and changes to these tags will affect them
        """

        def check_this_waypoint(tuple_wp_turn):
            """
            Decides whether or not the waypoint will define the scenario behavior
            """
            if RoadOption.LANEFOLLOW == tuple_wp_turn[1]:
                return False
            elif RoadOption.CHANGELANELEFT == tuple_wp_turn[1]:
                return False
            elif RoadOption.CHANGELANERIGHT == tuple_wp_turn[1]:
                return False
            return True

        # Unused tag for the rest of scenarios,
        # can't be None as they are still valid scenarios
        subtype = 'valid'

        if scenario == 'Scenario4':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.LEFT == tuple_wp_turn[1]:
                        subtype = 'S4left'
                    elif RoadOption.RIGHT == tuple_wp_turn[1]:
                        subtype = 'S4right'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        if scenario == 'Scenario7':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.LEFT == tuple_wp_turn[1]:
                        subtype = 'S7left'
                    elif RoadOption.RIGHT == tuple_wp_turn[1]:
                        subtype = 'S7right'
                    elif RoadOption.STRAIGHT == tuple_wp_turn[1]:
                        subtype = 'S7opposite'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        if scenario == 'Scenario8':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.LEFT == tuple_wp_turn[1]:
                        subtype = 'S8left'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        if scenario == 'Scenario9':
            for tuple_wp_turn in trajectory[match_position:]:
                if check_this_waypoint(tuple_wp_turn):
                    if RoadOption.RIGHT == tuple_wp_turn[1]:
                        subtype = 'S9right'
                    else:
                        subtype = None
                    break  # Avoid checking all of them
                subtype = None

        return subtype

    @staticmethod
    def scan_route_for_scenarios(route_name, trajectory, world_annotations):
        """
        Just returns a plain list of possible scenarios that can happen in this route by matching
        the locations from the scenario into the route description
        Args:
            route_name: the town that route belongs to
            trajectory: list of fine grained waypoints location
            world_annotations: every possible scenario trigger point
        Return:  
            A list of scenario definitions with their correspondent parameters
            possible_scenarios: OrderedDict, len(possible_scenarios) is the number of position that is possible to trigger scenarios along this route, 
                                and possible_scenarios[i] is a list of scenarios that is possible to be triggered at the ith position
        """

        # the triggers dictionaries:
        existent_triggers = OrderedDict()
        # We have a table of IDs and trigger positions associated
        possible_scenarios = OrderedDict()

        # Keep track of the trigger ids being added
        latest_trigger_id = 0

        for town_name in world_annotations.keys():
            if town_name != route_name:
                continue

            scenarios = world_annotations[town_name]
            for scenario in scenarios:  # For each existent scenario
                scenario_name = scenario["scenario_type"]
                print('load all the {}'.format(scenario_name))
                for event in scenario["available_event_configurations"]:
                    waypoint = event['transform']  # trigger point of this scenario
                    RouteParser.convert_waypoint_float(waypoint)
                    # We match trigger point to the  route, now we need to check if the route affects
                    match_position = RouteParser.match_world_location_to_route(
                        waypoint, trajectory)
                    if match_position is not None:
                        # We match a location for this scenario, create a scenario object so this scenario
                        # can be instantiated later

                        if 'other_actors' in event:
                            other_vehicles = event['other_actors']
                        else:
                            other_vehicles = None
                        scenario_subtype = RouteParser.get_scenario_type(scenario_name, match_position,
                                                                         trajectory)
                        if scenario_subtype is None:
                            continue
                        scenario_description = {
                            'name': scenario_name,
                            'other_actors': other_vehicles,
                            'trigger_position': waypoint,
                            'scenario_type': scenario_subtype, # some scenarios have route dependent configurations
                        }

                        trigger_id = RouteParser.check_trigger_position(waypoint, existent_triggers)
                        if trigger_id is None:
                            # This trigger does not exist create a new reference on existent triggers
                            existent_triggers.update({latest_trigger_id: waypoint})
                            # Update a reference for this trigger on the possible scenarios
                            possible_scenarios.update({latest_trigger_id: []})
                            trigger_id = latest_trigger_id
                            # Increment the latest trigger
                            latest_trigger_id += 1

                        possible_scenarios[trigger_id].append(scenario_description)

        return possible_scenarios, existent_triggers
