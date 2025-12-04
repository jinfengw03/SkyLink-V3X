# -*- coding: utf-8 -*-
"""
Scenario testing: Single vehicle driving in the customized 2 lane highway map.
"""
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

import os
import traceback
import carla
import gc

from skylink_v2x.scenario_manager.scenario_manager import ScenarioManager
from skylink_v2x.core.agent_stack.sim_scenario import SimScenario
from skylink_v2x.scenario_manager.yaml_utils import add_current_time


def run_scenario(opt, scenario_params):
    # Initialize to empty to ensure definitions exist in all cases
    agent_dict = {}
    bg_veh_list = []
    scenario_manager = None
    
    try:
        scenario_params = add_current_time(scenario_params)
        
        # Create the CAV world
        cav_world = SimScenario(opt.apply_ml)
        
        # Create the scenario manager
        scenario_params['communication']['enable_recording'] = opt.record
        scenario_manager = ScenarioManager(scenario_params,
                                           opt.apply_ml,
                                           opt.version,
                                           port=opt.port,
                                           cav_world=cav_world,
                                           eval_config=opt.eval_config if hasattr(opt, 'eval_config') else dict(),
                                           )

        if opt.record:
            try:
                scenario_manager.client.start_recorder(f"{scenario_params['scenario_name']}.log", True)
                print(f"Started recording to file: {scenario_params['scenario_name']}.log")
            except Exception as e:
                print(f"Failed to start recorder: {str(e)}")

        try:
            # Try to create agent managers
            agent_dict = scenario_manager.create_agent_managers()
            
            # Check if at least one agent was created successfully
            if not agent_dict:
                print("Warning: No agent created successfully, exiting scenario")
                return
                
            # Create background traffic
            traffic_manager, bg_veh_list = scenario_manager.create_traffic_carla()
        except Exception as e:
            print(f"Scenario initialization failed: {str(e)}")
            traceback.print_exc()
            # Exit early
            return

        spectator = scenario_manager.carla_world.get_spectator()
        
        # Add frame counter
        frame_count = 0
        
        # Add maximum frame count check
        max_frames = scenario_params.get('max_frames', 2500)
        if max_frames:
            print(f"Max frame limit set: {max_frames}")
        try:
            while True:
                scenario_manager.tick()
                
                # Check if cav1 exists
                if 'cav1' not in agent_dict:
                    print("Warning: cav1 does not exist, cannot set spectator view")
                else:
                    transform = agent_dict['cav1'].vehicle.get_transform()
                    spectator.set_transform(carla.Transform(
                        transform.location + carla.Location(z=70),
                        carla.Rotation(pitch=-90)))
                    
                    
                    # The following commented code is for ego vehicle visualization. Consider removing it or move it somewhere else.
                    # spectator.set_transform(carla.Transform(transform.location + carla.Location(x=-7, y=-9, z=6), carla.Rotation(yaw=65,pitch=-30)))
                    
                    
                    
                    # spectator.set_transform(carla.Transform(
                    #     transform.location +
                    #     carla.Location(
                    #         x=0,
                    #         y=-5,
                    #         z=1.3),
                    #     carla.Rotation(
                    #         yaw=90,
                    #         pitch=-
                    #         0)))
                    
                    # agent_dict['cav1'].perception_manager.visualize_sensors()
                    # import pdb; pdb.set_trace()
                
                # Execute scenario step with exception handling
                scenario_manager.run_step()
                frame_count += 1
                
                # Check if maximum frame count reached
                if max_frames and frame_count >= max_frames:
                    print(f"Reached max frame limit: {max_frames}")
                    break
                
        except KeyboardInterrupt:
            print("Execution interrupted by user")
        except Exception as e:
            print(f"Scenario execution error: {str(e)}")
            traceback.print_exc()

    except Exception as e:
        print(f"Error during scenario initialization: {str(e)}")
        traceback.print_exc()
        
    finally:
        scenario_manager.log()
        print("Cleaning up scenario resources...")
        
        # Stop recorder first
        if opt.record and scenario_manager:
            scenario_manager.client.stop_recorder()
            print("Recorder stopped")
        
        # Close scenario manager
        if scenario_manager:
            scenario_manager.close()
            print("Scenario manager closed")
        
        # Clean up agents
        for k, v in list(agent_dict.items()):
            v.remove()
        agent_dict.clear()
        
        # Clean up background vehicles
        for i, v in enumerate(bg_veh_list):
            v.destroy()
                
        print("Scenario resource cleanup complete")