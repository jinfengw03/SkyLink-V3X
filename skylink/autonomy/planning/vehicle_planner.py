# -*- coding: utf-8 -*-
"""
Vehicle planning manager module
"""

import math
import numpy as np
import carla
import airsim


from agents.navigation.behavior_agent import BehaviorAgent


class VehiclePlanner:
    
    def __init__(self, vehicle, config_yaml, comm_manager, **kwargs):
        self.vehicle = vehicle
        self.ba = BehaviorAgent(vehicle, "normal", opt_dict={
            'auto_lane_change': False
        })
        self._comm_manager = comm_manager
        self._agent_id = vehicle.id
        print(f"Vehicle planner initialized for vehicle {self._agent_id}")
        
        
    def update_information(self, 
                           ego_pos,
                           ego_speed,
                           objects,
                           **kwargs):
        pass
    
    def set_destination(self, end_location, **kwargs):
        """
        Set the destination for the drone
        
        Parameters
        ----------
        end_location : carla.Location
            The target location for the drone to reach
        """
        self.ba.set_destination(end_location)

    
    def run_step(self):
        """
        Execute one planning step based on the current mode
        """
        planning = self.ba.run_step()
        self._comm_manager.buffer_planning(self._agent_id, (planning,))
        
        