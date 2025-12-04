"""
The safety manager is used to collect the AV's hazard status and give the
control back to human if necessary
"""
import weakref
from collections import deque

from skylink_v2x.core.autonomy_stack.safety.sensors import CollisionSensor, \
    TrafficLightDector, StuckDetector, OffRoadDetector, IMUSensor
    
from collections import Counter


class SafetyManager:
    """
    A class that manages the safety of a given vehicle in a simulation environment.

    Parameters
    ----------
    vehicle: carla.Actor
        The vehicle that the SafetyManager is responsible for.
    params: dict
        A dictionary of parameters that are used to configure the SafetyManager.
    """

    def __init__(self, vehicle, params):
        self.vehicle = vehicle
        # self.cav_world = weakref.ref(cav_world)()
        self.print_message = params['print_message']
        self.imu_sensor = IMUSensor(vehicle)
        self.status_queue = deque()
        self.sensors = [CollisionSensor(vehicle, params['collision_sensor']),
                        StuckDetector(vehicle, params['stuck_dector']),
                        # TrafficLightDector(params['traffic_light_detector'], vehicle),
                        self.imu_sensor]


    def step(self) -> dict:
        status_dict = {}
        for sensor in self.sensors:
            sensor.tick()
            status_dict.update(sensor.return_status())
        # store the status every tick
        self.status_queue.append(status_dict)
        # print hazard message
        if self.print_message:
            print_flag = False
            # only print message when it has hazard
            for key, val in status_dict.items():
                if val:
                    print_flag = True
                    break
            if print_flag:
                print("Safety Warning from the safety manager:")
                print(status_dict)
                
    def log(self):
        counter = Counter()
        for status_dict in self.status_queue:
            for key, val in status_dict.items():
                if val:
                    counter[key] += 1
        print("Safety Status Log:")
        for key, val in counter.items():
            print(f"{key}: {val} times, percentage: {val / len(self.status_queue) * 100:.2f}%")
                
        

    def remove(self):
        for sensor in self.sensors:
            sensor.destroy()
            
            
VehicleSafetyManager = SafetyManager

class DroneSafetyManager:
    
    def __init__(self):
        pass
    
    def step(self):
        return
    
    def log(self):
        return


class RSUSafetyManager:
    
    def __init__(self):
        pass
    
    def step(self):
        return
    
    def log(self):
        return