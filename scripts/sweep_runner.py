#!/usr/bin/env python3
"""
Parameter sweep runner for SkyLink-V3X.

What it does
- Randomizes: weather (clouds/rain/fog/sun), background densities, inclusion flags,
  ped/cyclist clearing radii, and per-ego constant speeds.
- Optionally adjusts drone specs in the routes XML (waypoint z and patrol radius).
- Writes a per-run routes.xml and scenario_parameter.yaml.
- Used by collect_variant_dataset.sh for batch data collection.

Usage (as a library from bash):
  python - << PY
  import json, random
  from pathlib import Path
  from scripts.sweep_runner import sample_weather, mutate_routes_xml, mutate_scenario_yaml
  # ... call functions ...
  PY

Notes
- This script is primarily used as a library by bash scripts
- Adapted for SkyLink-V3X folder structure
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, List, Optional

import yaml


def _ts() -> str:
    return dt.datetime.now().strftime('%Y%m%d_%H%M%S')


@dataclasses.dataclass
class WeatherSample:
    cloudiness: float
    precipitation: float
    precipitation_deposits: float
    wind_intensity: float
    sun_azimuth_angle: float
    sun_altitude_angle: float
    wetness: float
    fog_distance: float
    fog_density: float
    fog_falloff: float


def sample_weather(rng: random.Random, allow_night: bool = True, force_night: bool = False) -> WeatherSample:
    """Sample a WeatherSample.

    - If force_night is True, generate a night-time sun altitude.
    - Else if allow_night is False, avoid night by keeping sun above horizon.
    - Else (default), allow a broad range including dawn/dusk.
    """
    # Mildly diverse but reasonable ranges
    cloudiness = rng.uniform(0, 90)
    rain = rng.uniform(0, 60)
    puddles = rng.uniform(0, 50) if rain > 5 else rng.uniform(0, 10)
    wind = rng.uniform(0, 50) if rain > 0 else rng.uniform(0, 20)
    sun_az = rng.uniform(0, 360)
    if force_night:
        # Night: keep sun well below/near horizon
        sun_alt = rng.uniform(-15, 2)
    elif not allow_night:
        # Avoid night: keep sun comfortably above horizon
        sun_alt = rng.uniform(10, 80)
    else:
        # Default: allow dawn/dusk
        sun_alt = rng.uniform(-10, 80)
    wetness = rng.uniform(0, 70) if rain > 5 else rng.uniform(0, 20)
    fog_dist = rng.uniform(80, 600)
    fog_den = rng.uniform(0, 40)
    fog_falloff = rng.uniform(0.5, 2.0)
    return WeatherSample(
        cloudiness=cloudiness,
        precipitation=rain,
        precipitation_deposits=puddles,
        wind_intensity=wind,
        sun_azimuth_angle=sun_az,
        sun_altitude_angle=sun_alt,
        wetness=wetness,
        fog_distance=fog_dist,
        fog_density=fog_den,
        fog_falloff=fog_falloff,
    )


def mutate_routes_xml(base_routes: Path, out_routes: Path, weather: WeatherSample,
                      rng: random.Random, drone_altitude_jitter: float = 10.0,
                      patrol_radius_range: tuple[float, float] = (8.0, 20.0),
                      speed_ranges_by_id: Optional[Dict[str, tuple[float, float]]] = None) -> None:
    """Mutate routes XML with weather and optional per-vehicle speed ranges."""
    tree = ET.parse(str(base_routes))
    root = tree.getroot()

    for route in root.iter('route'):
        # Update or create a <weather> child
        weather_node = route.find('weather')
        if weather_node is None:
            weather_node = ET.SubElement(route, 'weather')
        weather_node.set('cloudiness', f"{weather.cloudiness:.1f}")
        weather_node.set('precipitation', f"{weather.precipitation:.1f}")
        weather_node.set('precipitation_deposits', f"{weather.precipitation_deposits:.1f}")
        weather_node.set('wind_intensity', f"{weather.wind_intensity:.1f}")
        weather_node.set('sun_azimuth_angle', f"{weather.sun_azimuth_angle:.1f}")
        weather_node.set('sun_altitude_angle', f"{weather.sun_altitude_angle:.1f}")
        weather_node.set('wetness', f"{weather.wetness:.1f}")
        weather_node.set('fog_distance', f"{weather.fog_distance:.1f}")
        weather_node.set('fog_density', f"{weather.fog_density:.1f}")
        weather_node.set('fog_falloff', f"{weather.fog_falloff:.2f}")

        # Optional: adjust drones (hover/patrol) z and patrol_radius
        drones_container = route.find('drones')
        drone_elems = []
        if drones_container is not None:
            drone_elems = list(drones_container.findall('drone'))
        else:
            drone_elems = list(route.findall('drone'))
        for d in drone_elems:
            mode = (d.attrib.get('mode') or '').strip().lower()
            # Waypoints children
            wps = list(d.findall('waypoint'))
            if not wps:
                continue
            # Jitter z around existing value
            for wp in wps:
                try:
                    z = float(wp.attrib.get('z', '40.0'))
                except Exception:
                    z = 40.0
                z += rng.uniform(-drone_altitude_jitter, drone_altitude_jitter)
                wp.set('z', f"{max(5.0, z):.2f}")
            if mode == 'patrol':
                d.set('patrol_radius', f"{rng.uniform(*patrol_radius_range):.1f}")

        # Optionally set per-vehicle <speed kmh="..."> based on provided ranges
        if speed_ranges_by_id:
            vehicles_container = route.find('vehicles')
            vehicle_elems: List[ET.Element] = []
            if vehicles_container is not None:
                vehicle_elems = list(vehicles_container.findall('vehicle'))
            else:
                vehicle_elems = list(route.findall('vehicle'))
            for veh in vehicle_elems:
                vid = (veh.attrib.get('id') or '').strip()
                if not vid or vid not in speed_ranges_by_id:
                    continue
                vmin, vmax = speed_ranges_by_id[vid]
                try:
                    v = rng.uniform(float(vmin), float(vmax))
                except Exception:
                    continue
                speed_node = veh.find('speed')
                if speed_node is None:
                    speed_node = ET.SubElement(veh, 'speed')
                speed_node.set('kmh', f"{float(v):.1f}")

    out_routes.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_routes))


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open('r') as f:
        return yaml.safe_load(f)


def dump_yaml(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def mutate_scenario_yaml(base_yaml: Path, out_yaml: Path, rng: random.Random,
                         vehicle_amount_range=(60, 180), ped_amount_range=(0, 120),
                         include_peds_prob=0.7, include_bikes_prob=0.5,
                         crazy_level_range=(0, 3), crazy_prop_range=(0, 60),
                         turn_off_light_prob=0.2,
                         remove_close_peds=True, remove_close_cyc=True,
                         close_ped_radius=(4.0, 7.0), close_cyc_radius=(4.0, 7.0),
                         ego_speed_kmh: Optional[List[float]] = None,
                         normal_drive: bool = False) -> Dict[str, Any]:
    """Mutate scenario parameter YAML with randomized background traffic and scenario settings."""
    cfg = load_yaml(base_yaml)
    bg = dict(cfg.get('Background', {}))

    # Heavier and more varied traffic densities via a mixture of ranges
    dens_mode = rng.random()
    if dens_mode < 0.25:
        veh_rng = (20, 80)     # light
    elif dens_mode < 0.7:
        veh_rng = (80, 200)    # medium-high
    else:
        veh_rng = (200, 400)   # heavy
    # Jitter using a simple skew to avoid always mid-range
    v_lo, v_hi = veh_rng
    veh_val = v_lo + (v_hi - v_lo) * (rng.random() ** 0.7)
    # Respect explicit call-time range if it's larger
    v2_lo, v2_hi = vehicle_amount_range
    veh_val = max(min(veh_val, max(v_hi, v2_hi)), min(v_lo, v2_lo))
    bg['vehicle_amount'] = int(veh_val)
    
    # Pedestrians
    include_peds = rng.random() < (include_peds_prob * rng.uniform(0.6, 1.4))
    bg['include_pedestrians'] = bool(include_peds)
    # Pedestrian density varies widely depending on mode
    ped_mode = rng.random()
    if ped_mode < 0.3:
        ped_rng = (0, 60)
    elif ped_mode < 0.8:
        ped_rng = (40, 160)
    else:
        ped_rng = (150, 300)
    p_lo, p_hi = ped_rng
    ped_val = int(p_lo + (p_hi - p_lo) * rng.random()) if include_peds else 0
    # Respect explicit arg range bounds if necessary
    ped_val = max(min(ped_val, max(p_hi, ped_amount_range[1])), 0)
    bg['pedestrian_amount'] = ped_val
    
    # Cyclists
    include_bikes = rng.random() < (include_bikes_prob * rng.uniform(0.6, 1.6))
    bg['include_bicycles'] = bool(include_bikes)
    # Keep cyclists amount roughly tied to ped_amount when enabled
    if include_bikes and bg['pedestrian_amount'] > 0:
        bg['bicycle_amount'] = max(1, int(bg['pedestrian_amount'] * rng.uniform(0.15, 0.8)))
    
    if normal_drive:
        # Calm background, normal traffic lights
        bg['CRAZY_LEVEL'] = 0
        bg['CRAZY_PROPORTION'] = 0
        bg['turn_off_light'] = False
    else:
        bg['CRAZY_LEVEL'] = int(rng.uniform(*crazy_level_range))
        bg['CRAZY_PROPORTION'] = int(rng.uniform(*crazy_prop_range))
        bg['turn_off_light'] = bool(rng.random() < turn_off_light_prob)
    
    # Randomize whether to keep actors away from egos and how far
    bg['remove_close_pedestrians'] = bool(remove_close_peds and (rng.random() < 0.6))
    bg['remove_close_cyclists'] = bool(remove_close_cyc and (rng.random() < 0.6))
    if bg['remove_close_pedestrians']:
        bg['close_pedestrian_radius_m'] = float(rng.uniform(2.0, 8.0))
    if bg['remove_close_cyclists']:
        bg['close_cyclist_radius_m'] = float(rng.uniform(2.0, 8.0))

    # Front-clear policy: mostly disabled, but occasionally enabled with varied distances
    if normal_drive:
        no_front = rng.random() < 0.2
    else:
        no_front = rng.random() < 0.1
    bg['no_front_for_heroes'] = bool(no_front)
    if bg['no_front_for_heroes']:
        bg['front_clear_distance_m'] = float(rng.uniform(8.0, 40.0))
        bg['front_clear_angle_deg'] = float(rng.uniform(70.0, 120.0))
    else:
        bg['front_clear_distance_m'] = float(rng.uniform(0.0, 5.0))
        bg['front_clear_angle_deg'] = float(rng.uniform(60.0, 120.0))
    cfg['Background'] = bg

    # If normal-drive requested, disable disruptive scenarios and keep FreeRide
    if normal_drive:
        for key, val in list(cfg.items()):
            if isinstance(key, str) and key.startswith('Scenario') and isinstance(val, dict):
                for scen_name, scen_cfg in list(val.items()):
                    if isinstance(scen_cfg, dict) and 'proportion' in scen_cfg:
                        # Only FreeRide stays active
                        scen_cfg['proportion'] = 1.0 if scen_name == 'FreeRide' else 0.0

    # Optional per-ego constant speeds (km/h); precedence over routes.xml speeds
    if ego_speed_kmh is not None and len(ego_speed_kmh) > 0:
        # Map as {0: v0, 1: v1, ...} using 0-based ego index as keys
        cfg['VehicleConstantSpeeds'] = {int(i): float(v) for i, v in enumerate(ego_speed_kmh)}

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, out_yaml)
    return cfg
