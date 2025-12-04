"""
Vehicle type classification utility for mapping CARLA blueprints to vehicle categories.
This helps select appropriate sensor configurations for different vehicle sizes.
"""

def get_vehicle_type_from_blueprint(blueprint_id: str) -> str:
    """
    Classify a CARLA vehicle blueprint into a vehicle type category.
    
    Args:
        blueprint_id: The CARLA blueprint ID (e.g., 'vehicle.tesla.model3')
    
    Returns:
        str: Vehicle type category - one of:
            - 'compact_car': Standard passenger cars (sedans, coupes, small SUVs)
            - 'van': Vans and minivans
            - 'truck': Trucks and large cargo vehicles
            - 'bus': Buses, firetrucks, ambulances (large emergency vehicles)
            - 'motorcycle': Motorcycles
            - 'bicycle': Bicycles
            - 'default': Fallback for unknown types
    """
    blueprint_lower = blueprint_id.lower()
    
    # Motorcycles
    if any(keyword in blueprint_lower for keyword in ['kawasaki', 'yamaha', 'harley', 'ninja', 'yzf', 'low_rider']):
        return 'motorcycle'
    
    # Bicycles
    if any(keyword in blueprint_lower for keyword in ['diamondback', 'gazelle', 'crossbike', 'omafiets', 'century', 'bh.']):
        return 'bicycle'
    
    # Buses and large emergency vehicles (firetruck, ambulance)
    if any(keyword in blueprint_lower for keyword in ['firetruck', 'ambulance', 'bus']):
        return 'bus'
    
    # Trucks and large cargo vehicles
    if any(keyword in blueprint_lower for keyword in ['carlacola', 'sprinter', 'european_hgv', 'fusorosa', 'patrol']):
        return 'truck'
    
    # Vans
    if any(keyword in blueprint_lower for keyword in ['volkswagen.t2', 't2_2021']):
        return 'van'
    
    # Compact cars / Standard passenger vehicles (default for most cars)
    # This includes: tesla, audi, bmw, mini, mercedes coupe, lincoln, ford mustang, 
    # dodge charger, toyota, seat, nissan micra, jeep, chevrolet, citroen, micro.microlino, etc.
    if 'vehicle.' in blueprint_lower:
        # If it's a vehicle but not matched above, treat as compact car
        return 'compact_car'
    
    # Fallback for anything else
    return 'default'


# Predefined mapping for quick reference (can be used for validation)
VEHICLE_TYPE_EXAMPLES = {
    'compact_car': [
        'vehicle.tesla.model3',
        'vehicle.tesla.cybertruck',
        'vehicle.audi.a2',
        'vehicle.audi.tt',
        'vehicle.audi.etron',
        'vehicle.bmw.grandtourer',
        'vehicle.mini.cooper_s',
        'vehicle.mini.cooper_s_2021',
        'vehicle.mercedes.coupe',
        'vehicle.mercedes.coupe_2020',
        'vehicle.lincoln.mkz_2017',
        'vehicle.lincoln.mkz_2020',
        'vehicle.ford.mustang',
        'vehicle.ford.crown',
        'vehicle.dodge.charger_2020',
        'vehicle.dodge.charger_police',
        'vehicle.dodge.charger_police_2020',
        'vehicle.chevrolet.impala',
        'vehicle.toyota.prius',
        'vehicle.seat.leon',
        'vehicle.nissan.micra',
        'vehicle.jeep.wrangler_rubicon',
        'vehicle.citroen.c3',
        'vehicle.micro.microlino',
    ],
    'van': [
        'vehicle.volkswagen.t2',
        'vehicle.volkswagen.t2_2021',
    ],
    'truck': [
        'vehicle.carlamotors.carlacola',
        'vehicle.mercedes.sprinter',
        'vehicle.carlamotors.european_hgv',
        'vehicle.mitsubishi.fusorosa',
        'vehicle.nissan.patrol',
        'vehicle.nissan.patrol_2021',
    ],
    'bus': [
        'vehicle.carlamotors.firetruck',
        'vehicle.ford.ambulance',
    ],
    'motorcycle': [
        'vehicle.kawasaki.ninja',
        'vehicle.yamaha.yzf',
        'vehicle.harley-davidson.low_rider',
        'vehicle.vespa.zx125',
    ],
    'bicycle': [
        'vehicle.diamondback.century',
        'vehicle.gazelle.omafiets',
        'vehicle.bh.crossbike',
    ],
}


def get_sensor_config_path(vehicle_type: str) -> str:
    """
    Get the sensor configuration file path for a given vehicle type.
    
    Args:
        vehicle_type: Vehicle type category (from get_vehicle_type_from_blueprint)
    
    Returns:
        str: Relative path to the sensor config file
    """
    config_map = {
        'compact_car': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_compact_car.yaml',
        'van': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_van.yaml',
        'truck': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_truck.yaml',
        'bus': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_bus.yaml',
        'motorcycle': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_motorcycle.yaml',
        'bicycle': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_bicycle.yaml',
        'default': 'skylink_v2x/core/autonomy_stack/config_files/perception/vehicle_base.yaml',
    }
    
    return config_map.get(vehicle_type, config_map['default'])
