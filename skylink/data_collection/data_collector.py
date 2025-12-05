"""
Data collector for logging autonomy stack outputs.
Completely independent from communication manager.
"""

from collections import deque

class DataCollector:
    """
    Collects autonomy stack outputs for data logging.
    
    This is SEPARATE from V2X communication - it's purely for
    recording simulation data to disk.
    
    Responsibilities:
    - Register agents for data collection
    - Store recent autonomy outputs (perception, localization, etc.)
    - Provide data to DataLogger for saving
    
    Does NOT:
    - Handle V2X communication
    - Apply latency or communication effects
    - Make range-based decisions
    """
    
    def __init__(self, buffer_size=10):
        """
        Args:
            buffer_size: How many recent timesteps to keep
        """
        self._agent_buffers = {}  # {agent_id: AgentDataBuffer}
    
    # ========== Agent Registration ==========
    
    def register_agent(self, agent_id, agent_type):
        """Register an agent for data collection."""
        self._agent_buffers[agent_id] = AgentDataBuffer(agent_type)
    
    # ========== Data Recording ==========
    
    def record_perception(self, agent_id, data):
        """Record perception data from an agent."""
        if agent_id in self._agent_buffers:
            self._agent_buffers[agent_id].add_perception(data)
    
    def record_localization(self, agent_id, data):
        """Record localization data from an agent."""
        if agent_id in self._agent_buffers:
            self._agent_buffers[agent_id].add_localization(data)
    
    def record_mapping(self, agent_id, data):
        """Record mapping data from an agent."""
        if agent_id in self._agent_buffers:
            self._agent_buffers[agent_id].add_mapping(data)
    
    def record_planning(self, agent_id, data):
        """Record planning data from an agent."""
        if agent_id in self._agent_buffers:
            self._agent_buffers[agent_id].add_planning(data)
    
    def record_control(self, agent_id, data):
        """Record control data from an agent."""
        if agent_id in self._agent_buffers:
            self._agent_buffers[agent_id].add_control(data)
    
    # ========== Data Retrieval (for logging) ==========
    
    def get_agent_buffer(self, agent_id):
        """Get the data buffer for an agent (for logging)."""
        return self._agent_buffers.get(agent_id, None)
    
    def get_all_agents(self):
        """Get all registered agent IDs."""
        return list(self._agent_buffers.keys())
    
    # ========== Cleanup ==========
    
    def clear_agent(self, agent_id):
        """Clear data for a specific agent."""
        if agent_id in self._agent_buffers:
            self._agent_buffers[agent_id].clear()
    
    def clear_all(self):
        """Clear all collected data."""
        for buffer in self._agent_buffers.values():
            buffer.clear()


class AgentDataBuffer:
    """
    Stores collected data for one agent.
    
    This is what DataLogger reads from to save to disk.
    """
    
    def __init__(self, agent_type, buffer_size=10):
        """
        Args:
            agent_type: 'vehicle', 'drone', or 'rsu'
            buffer_size: Number of recent timesteps to keep
        """
        self.agent_type = agent_type
        
        self._perception = deque(maxlen=buffer_size)
        self._localization = deque(maxlen=buffer_size)
        self._mapping = deque(maxlen=buffer_size)
        self._planning = deque(maxlen=buffer_size)
        self._control = deque(maxlen=buffer_size)
    
    # ========== Add Data ==========
    
    def add_perception(self, data):
        self._perception.append(data)
    
    def add_localization(self, data):
        self._localization.append(data)
    
    def add_mapping(self, data):
        self._mapping.append(data)
    
    def add_planning(self, data):
        self._planning.append(data)
    
    def add_control(self, data):
        self._control.append(data)
    
    # ========== Get Data (for logging) ==========
    
    def get_perception_data(self):
        """Get perception data deque."""
        return self._perception
    
    def get_localization_data(self):
        """Get localization data deque."""
        return self._localization
    
    def get_mapping_data(self):
        """Get mapping data deque."""
        return self._mapping
    
    def get_planning_data(self):
        """Get planning data deque."""
        return self._planning
    
    def get_control_data(self):
        """Get control data deque."""
        return self._control
    
    def get_agent_type(self):
        """Get agent type."""
        return self.agent_type
    
    # ========== Latest Data ==========
    
    def get_latest_perception(self):
        return self._perception[-1] if len(self._perception) > 0 else None
    
    def get_latest_localization(self):
        return self._localization[-1] if len(self._localization) > 0 else None
    
    def get_latest_mapping(self):
        return self._mapping[-1] if len(self._mapping) > 0 else None
    
    def get_latest_planning(self):
        return self._planning[-1] if len(self._planning) > 0 else None
    
    def get_latest_control(self):
        return self._control[-1] if len(self._control) > 0 else None
    
    # ========== Cleanup ==========
    
    def clear(self):
        """Clear all data."""
        self._perception.clear()
        self._localization.clear()
        self._mapping.clear()
        self._planning.clear()
        self._control.clear()