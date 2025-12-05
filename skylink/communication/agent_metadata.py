"""
Agent metadata for V2X communication
"""

class AgentMetadata:
    """
    Stores agent information for V2X communication decisions.
    
    Attributes:
        agent_id: Unique agent identifier
        agent_type: 'vehicle', 'drone', or 'rsu'
        position: Current 3D position (carla.Location or similar)
        velocity: Current velocity vector
        comm_range: Communication range in meters
    """
    
    def __init__(self, agent_id, agent_type, position=None, velocity=None, comm_range=float('inf')):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.position = position
        self.velocity = velocity
        self.comm_range = comm_range
    
    def update_state(self, position, velocity):
        """Update agent's position and velocity."""
        self.position = position
        self.velocity = velocity
    
    def get_position(self):
        return self.position
    
    def get_velocity(self):
        return self.velocity
    
    def get_comm_range(self):
        return self.comm_range
    
    def get_type(self):
        return self.agent_type