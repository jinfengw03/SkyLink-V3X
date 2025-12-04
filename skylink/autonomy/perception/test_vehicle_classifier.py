"""
Test script to verify vehicle type classification and sensor config selection.
This can be run standalone to validate the classification logic.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from autonomy.perception.vehicle_type_classifier import (
    get_vehicle_type_from_blueprint,
    get_sensor_config_path,
    VEHICLE_TYPE_EXAMPLES
)


def test_vehicle_classification():
    """Test vehicle type classification for various CARLA blueprints."""
    
    print("=" * 80)
    print("Vehicle Type Classification Test")
    print("=" * 80)
    
    # Test all examples from the predefined mapping
    for vehicle_type, blueprints in VEHICLE_TYPE_EXAMPLES.items():
        print(f"\n{vehicle_type.upper()}:")
        print("-" * 40)
        for blueprint in blueprints:
            detected_type = get_vehicle_type_from_blueprint(blueprint)
            config_path = get_sensor_config_path(detected_type)
            status = "✓" if detected_type == vehicle_type else "✗"
            print(f"  {status} {blueprint}")
            print(f"    → Type: {detected_type}, Config: {config_path.split('/')[-1]}")
            
            if detected_type != vehicle_type:
                print(f"    WARNING: Expected {vehicle_type}, got {detected_type}")
    
    # Test some edge cases
    print("\n" + "=" * 80)
    print("Edge Cases:")
    print("-" * 40)
    
    edge_cases = [
        'vehicle.unknown.vehicle',
        'sensor.camera.rgb',
        'walker.pedestrian.0001',
        'static.prop.bin',
    ]
    
    for blueprint in edge_cases:
        detected_type = get_vehicle_type_from_blueprint(blueprint)
        config_path = get_sensor_config_path(detected_type)
        print(f"  {blueprint}")
        print(f"    → Type: {detected_type}, Config: {config_path.split('/')[-1]}")
    
    print("\n" + "=" * 80)
    print("Test Complete!")
    print("=" * 80)


if __name__ == "__main__":
    test_vehicle_classification()
