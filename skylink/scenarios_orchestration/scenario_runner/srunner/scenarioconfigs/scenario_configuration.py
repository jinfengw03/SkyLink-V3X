#!/usr/bin/env python

# Copyright (c) 2019 Intel Corporation
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
This module provides the key configuration parameters for an XML-based scenario
"""

import carla


class ActorConfigurationData(object):

    """
    This is a configuration base class to hold model and transform attributes
    """

    def __init__(self, model, transform, rolename='other', speed=0, autopilot=False,
                 random=False, color=None, category="car", args=None):
        self.model = model
        self.rolename = rolename
        self.transform = transform
        self.speed = speed
        self.autopilot = autopilot
        self.random_location = random
        self.color = color
        self.category = category
        self.args = args
    
    @property
    def name(self):
        return self.rolename

    @staticmethod
    def parse_from_node(node, rolename):
        """
        static method to initialize an ActorConfigurationData from a given ET tree
        """

        model = node.attrib.get('model', 'vehicle.*')

        pos_x = float(node.attrib.get('x', 0))
        pos_y = float(node.attrib.get('y', 0))
        pos_z = float(node.attrib.get('z', 0))
        yaw = float(node.attrib.get('yaw', 0))

        transform = carla.Transform(carla.Location(x=pos_x, y=pos_y, z=pos_z), carla.Rotation(yaw=yaw))

        rolename = node.attrib.get('rolename', rolename)

        speed = node.attrib.get('speed', 0)

        autopilot = False
        if 'autopilot' in node.keys():
            autopilot = True

        random_location = False
        if 'random_location' in node.keys():
            random_location = True

        color = node.attrib.get('color', None)

        return ActorConfigurationData(model, transform, rolename, speed, autopilot, random_location, color)


class ScenarioConfiguration(object):

    """
    This class provides a basic scenario configuration incl.:
    - configurations for all actors
    - town, where the scenario should be executed
    - name of the scenario (e.g. ControlLoss_1)
    - type is the class of scenario (e.g. ControlLoss)
    """

    trigger_points = []
    ego_vehicles = []
    other_actors = []
    town = None
    name = None
    type = None
    route = None
    agent = None
    weather = carla.WeatherParameters()
    friction = None
    subtype = None
    route_var_name = None

    # --- serialization helpers and API ---
    @staticmethod
    def _to_jsonable(obj):
        """Convert common CARLA and OmegaConf objects into JSON-serializable structures.
        Falls back to string for unknown objects.
        """
        # local imports to avoid hard deps
        try:
            import carla  # noqa: F401
        except Exception:
            carla = None
        try:
            from omegaconf import OmegaConf, DictConfig, ListConfig  # type: ignore
        except Exception:
            OmegaConf = None
            DictConfig = tuple()  # type: ignore
            ListConfig = tuple()   # type: ignore

        # OmegaConf containers
        if OmegaConf is not None and isinstance(obj, (DictConfig, ListConfig)):
            return OmegaConf.to_container(obj, resolve=True)

        # CARLA primitives
        if carla is not None:
            if isinstance(obj, getattr(carla, "Location", tuple())):
                return {"x": float(obj.x), "y": float(obj.y), "z": float(obj.z)}
            if isinstance(obj, getattr(carla, "Rotation", tuple())):
                return {"pitch": float(obj.pitch), "yaw": float(obj.yaw), "roll": float(obj.roll)}
            if isinstance(obj, getattr(carla, "Transform", tuple())):
                return {
                    "location": ScenarioConfiguration._to_jsonable(obj.location),
                    "rotation": ScenarioConfiguration._to_jsonable(obj.rotation),
                }
            if isinstance(obj, getattr(carla, "WeatherParameters", tuple())):
                return {
                    "cloudiness": float(obj.cloudiness),
                    "precipitation": float(obj.precipitation),
                    "precipitation_deposits": float(obj.precipitation_deposits),
                    "wind_intensity": float(obj.wind_intensity),
                    "sun_azimuth_angle": float(obj.sun_azimuth_angle),
                    "sun_altitude_angle": float(obj.sun_altitude_angle),
                    "fog_density": float(obj.fog_density),
                    "fog_distance": float(obj.fog_distance),
                    "fog_falloff": float(obj.fog_falloff),
                    "wetness": float(obj.wetness),
                }

        # ActorConfigurationData (defined in this module)
        try:
            from srunner.scenarioconfigs.scenario_configuration import ActorConfigurationData  # type: ignore
        except Exception:
            ActorConfigurationData = tuple()  # type: ignore
        if isinstance(obj, ActorConfigurationData):
            return {
                "model": obj.model,
                "rolename": obj.rolename,
                "transform": ScenarioConfiguration._to_jsonable(obj.transform),
                "speed": obj.speed,
                "autopilot": obj.autopilot,
                "random_location": getattr(obj, "random_location", False),
                "color": obj.color,
                "category": getattr(obj, "category", None),
                "args": ScenarioConfiguration._to_jsonable(getattr(obj, "args", None)),
            }

        # containers
        if isinstance(obj, dict):
            return {k: ScenarioConfiguration._to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            seq = [ScenarioConfiguration._to_jsonable(v) for v in obj]
            return seq if not isinstance(obj, tuple) else tuple(seq)

        # primitives / fallback
        try:
            import json
            json.dumps(obj)
            return obj
        except Exception:
            return str(obj)

    def to_dict(self):
        """Return a JSON-serializable dict containing only important fields."""
        important_keys = [
            "town", "name", "type", "route", "agent", "weather", "friction",
            "subtype", "route_var_name", "trigger_points", "ego_vehicles",
            "other_actors",
        ]
        data = {k: self._to_jsonable(getattr(self, k)) for k in important_keys if hasattr(self, k)}
        data["_class"] = self.__class__.__name__
        return data

    def save(self, path):
        """Save the configuration to a file. Format is inferred from extension.
        Supports .json and .yml/.yaml. Falls back to JSON if YAML not available.
        """
        data = self.to_dict()
        lower = path.lower()
        if lower.endswith(".json"):
            import json
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            return
        if lower.endswith(".yml") or lower.endswith(".yaml"):
            # prefer OmegaConf if available, else PyYAML, else JSON
            try:
                from omegaconf import OmegaConf  # type: ignore
                conf = OmegaConf.create(data)
                OmegaConf.save(config=conf, f=path)
                return
            except Exception:
                try:
                    import yaml  # type: ignore
                    with open(path, "w") as f:
                        yaml.safe_dump(data, f, sort_keys=False)
                    return
                except Exception:
                    pass
        # fallback
        import json
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
