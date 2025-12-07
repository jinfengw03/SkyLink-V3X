"""
Message buffering for V2X latency simulation.
Stores historical messages to simulate network delays.
"""

from collections import deque
from copy import deepcopy

class MessageBuffer:
    """
    Buffers messages for latency simulation in V2X communication.
    
    Each data type (perception, localization, etc.) has:
    - A temporary buffer for incoming data
    - A historical deque for latency simulation
    
    Workflow:
    1. buffer_X(data) - stores data temporarily
    2. sync_X() - moves buffer to history
    3. get_history_X() - retrieves history for latency simulation
    """
    
    def __init__(self, buffer_size=10):
        """
        Args:
            buffer_size: Maximum size of historical deque
        """
        # Historical data queues (for latency simulation)
        self._history_perception = deque(maxlen=buffer_size)
        self._history_localization = deque(maxlen=buffer_size)
        self._history_mapping = deque(maxlen=buffer_size)
        self._history_planning = deque(maxlen=buffer_size)
        self._history_control = deque(maxlen=buffer_size)
        
        # Temporary buffers (for current timestep)
        self._perception_buffer = None
        self._localization_buffer = None
        self._mapping_buffer = None
        self._planning_buffer = None
        self._control_buffer = None
    
    # Buffer methods (store data temporarily)
    def buffer_perception(self, data):
        self._perception_buffer = data
    
    def buffer_localization(self, data):
        self._localization_buffer = data
    
    def buffer_mapping(self, data):
        try:
            self._mapping_buffer = deepcopy(data)
        except Exception:
            self._mapping_buffer = data
    
    def buffer_planning(self, data):
        self._planning_buffer = data
    
    def buffer_control(self, data):
        try:
            self._control_buffer = deepcopy(data)
        except Exception:
            self._control_buffer = data
    
    # Sync methods (move buffer to history)
    def sync_perception(self):
        if self._perception_buffer is not None:
            self._history_perception.append(self._perception_buffer)
            self._perception_buffer = None
    
    def sync_localization(self):
        if self._localization_buffer is not None:
            self._history_localization.append(self._localization_buffer)
            self._localization_buffer = None
    
    def sync_mapping(self):
        if self._mapping_buffer is not None:
            self._history_mapping.append(self._mapping_buffer)
            self._mapping_buffer = None
    
    def sync_planning(self):
        if self._planning_buffer is not None:
            self._history_planning.append(self._planning_buffer)
            self._planning_buffer = None
    
    def sync_control(self):
        if self._control_buffer is not None:
            self._history_control.append(self._control_buffer)
            self._control_buffer = None
    
    # Get history (for latency simulation)
    def get_history_perception(self):
        return self._history_perception
    
    def get_history_localization(self):
        return self._history_localization
    
    def get_history_mapping(self):
        return self._history_mapping
    
    def get_history_planning(self):
        return self._history_planning
    
    def get_history_control(self):
        return self._history_control
    
    # Get latest (for immediate access)
    def get_latest_perception(self):
        return self._history_perception[-1] if len(self._history_perception) > 0 else None
    
    def get_latest_localization(self):
        return self._history_localization[-1] if len(self._history_localization) > 0 else None
    
    def get_latest_mapping(self):
        return self._history_mapping[-1] if len(self._history_mapping) > 0 else None
    
    def get_latest_planning(self):
        return self._history_planning[-1] if len(self._history_planning) > 0 else None
    
    def get_latest_control(self):
        return self._history_control[-1] if len(self._history_control) > 0 else None
    
    def clear(self):
        """Clear all buffers and history."""
        self._history_perception.clear()
        self._history_localization.clear()
        self._history_mapping.clear()
        self._history_planning.clear()
        self._history_control.clear()
        
        self._perception_buffer = None
        self._localization_buffer = None
        self._mapping_buffer = None
        self._planning_buffer = None
        self._control_buffer = None