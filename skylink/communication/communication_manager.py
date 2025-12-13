"""
V2X Communication Manager.
Handles inter-agent communication with range checking, latency, and effects.
"""

import numpy as np
from .agent_metadata import AgentMetadata
from .message_buffer import MessageBuffer
from .effects.latency_creator import LatencyCreator
from .effects.attacker import (
    PerceptionAttacker, LocalizationAttacker, MappingAttacker,
    PlanningAttacker, ControlAttacker
)
from .effects.message_loss_creator import (
    PerceptionMessageLoss, LocalizationMessageLoss, MappingMessageLoss,
    PlanningMessageLoss, ControlMessageLoss
)
from .effects.error_creator import LocalizationError

class CommunicationManager:
    """
    Manages V2X communication between agents.
    
    Responsibilities:
    - Register agents with their metadata
    - Buffer messages for latency simulation
    - Apply communication effects (latency, loss, attacks, errors)
    - Provide range-based neighbor discovery
    - Route messages between agents
    
    Does NOT handle:
    - Data logging 
    - Agent's own data retrieval 
    """
    
    def __init__(self, comm_config):
        self._comm_config = comm_config

        def _cfg_get(obj, key, default=None):
            if obj is None:
                return default
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)
        
        # Agent tracking
        self._agents_metadata = {}    # {agent_id: AgentMetadata}
        self._message_buffers = {}    # {agent_id: MessageBuffer}
        self._connected_agents = {}   # {agent_id: AgentManager}
        
        # Simulation time bookkeeping (leaderboard pipeline expects ticks)
        self._timestamp = 0
        self._tickstep = 0
        logging_cfg = _cfg_get(self._comm_config, 'logging', None)
        self.save_freq = _cfg_get(logging_cfg, 'save_freq', 1)
        if self.save_freq is None:
            self.save_freq = _cfg_get(self._comm_config, 'save_freq', 1)
        self.min_data_required = _cfg_get(self._comm_config, 'min_data_required', 1)
        self._log_data = False  # Data logging handled by Scenario/DataCollector
        
        # Communication effects
        self.latency_creator = LatencyCreator(
            getattr(self._comm_config, 'latency', 0)
        )
        
        self.perception_attacker = PerceptionAttacker(
            getattr(self._comm_config, 'perception_attacker', None)
        )
        self.localization_attacker = LocalizationAttacker(
            getattr(self._comm_config, 'localization_attacker', None)
        )
        self.mapping_attacker = MappingAttacker(
            getattr(self._comm_config, 'mapping_attacker', None)
        )
        self.planning_attacker = PlanningAttacker(
            getattr(self._comm_config, 'planning_attacker', None)
        )
        self.control_attacker = ControlAttacker(
            getattr(self._comm_config, 'control_attacker', None)
        )
        
        self.perception_message_loss = PerceptionMessageLoss(
            getattr(self._comm_config, 'perception_message_loss', None)
        )
        self.localization_message_loss = LocalizationMessageLoss(
            getattr(self._comm_config, 'localization_message_loss', None)
        )
        self.mapping_message_loss = MappingMessageLoss(
            getattr(self._comm_config, 'mapping_message_loss', None)
        )
        self.planning_message_loss = PlanningMessageLoss(
            getattr(self._comm_config, 'planning_message_loss', None)
        )
        self.control_message_loss = ControlMessageLoss(
            getattr(self._comm_config, 'control_message_loss', None)
        )
        
        self.localization_error_creator = LocalizationError(
            getattr(self._comm_config, 'localization_error_creator', None)
        )
    
    # ========== Buffer accessors ==========

    def get_agent_buffer(self, agent_id):
        """Return the MessageBuffer for a given agent (or None if missing)."""
        return self._message_buffers.get(agent_id)

    def iter_agent_buffers(self):
        """Iterate over (agent_id, MessageBuffer) pairs."""
        return self._message_buffers.items()

    # ========== Agent Registration ==========
    
    def register(self, agent_manager):
        """Register an agent for V2X communication."""
        agent_id = agent_manager.get_id()
        
        self._agents_metadata[agent_id] = AgentMetadata(
            agent_id=agent_id,
            agent_type=agent_manager.type,
            position=None,  # Will be updated later
            velocity=None,
            comm_range=agent_manager.get_comm_range()
        )
        
        buffer_size = getattr(self._comm_config, 'data_buffer_size', 10)
        self._message_buffers[agent_id] = MessageBuffer(buffer_size)
        self._connected_agents[agent_id] = agent_manager
    
    def update_agent_state(self, agent_id, position, velocity):
        """Update agent's position and velocity."""
        if agent_id in self._agents_metadata:
            self._agents_metadata[agent_id].update_state(position, velocity)
    
    # ========== Broadcasting (agents send data) ==========
    
    def broadcast_perception(self, agent_id, data):
        """Agent broadcasts perception data to network."""
        self._message_buffers[agent_id].buffer_perception(data)
    
    def broadcast_localization(self, agent_id, data):
        """Agent broadcasts localization data to network."""
        self._message_buffers[agent_id].buffer_localization(data)
    
    def broadcast_mapping(self, agent_id, data):
        """Agent broadcasts mapping data to network."""
        self._message_buffers[agent_id].buffer_mapping(data)
    
    def broadcast_planning(self, agent_id, data):
        """Agent broadcasts planning data to network."""
        self._message_buffers[agent_id].buffer_planning(data)
    
    def broadcast_control(self, agent_id, data):
        """Agent broadcasts control data to network."""
        self._message_buffers[agent_id].buffer_control(data)

    # === Legacy Skylink APIs (buffer_* expected by managers) ===
    def buffer_perception(self, agent_id, data):
        self.broadcast_perception(agent_id, data)

    def buffer_localization(self, agent_id, data):
        self.broadcast_localization(agent_id, data)

    def buffer_mapping(self, agent_id, data):
        self.broadcast_mapping(agent_id, data)

    def buffer_planning(self, agent_id, data):
        self.broadcast_planning(agent_id, data)

    def buffer_control(self, agent_id, data):
        self.broadcast_control(agent_id, data)
    
    # ========== Synchronization (buffer → history) ==========
    
    def sync_all(self):
        """Sync all data types for all agents."""
        for buffer in self._message_buffers.values():
            buffer.sync_perception()
            buffer.sync_localization()
            buffer.sync_mapping()
            buffer.sync_planning()
            buffer.sync_control()
    
    def sync_perception(self):
        for buffer in self._message_buffers.values():
            buffer.sync_perception()
    
    def sync_localization(self):
        for buffer in self._message_buffers.values():
            buffer.sync_localization()
    
    def sync_mapping(self):
        for buffer in self._message_buffers.values():
            buffer.sync_mapping()
    
    def sync_planning(self):
        for buffer in self._message_buffers.values():
            buffer.sync_planning()
    
    def sync_control(self):
        for buffer in self._message_buffers.values():
            buffer.sync_control()
    
    # ========== Receiving (agents get neighbors' data) ==========
    
    def get_neighbors_perception(self, requester_id, max_range=None):
        """
        Get perception data from neighbors within communication range.
        
        Args:
            requester_id: Agent requesting the data
            max_range: Override default comm_range (None = use agent's range)
        
        Returns:
            dict: {neighbor_id: perception_data} for reachable neighbors only
                  Does NOT include requester's own data!
        """
        return self._get_neighbors_data(
            requester_id, 
            'perception', 
            max_range,
            attacker=self.perception_attacker,
            message_loss=self.perception_message_loss
        )
    
    def get_neighbors_localization(self, requester_id, max_range=None):
        """Get localization data from neighbors within range."""
        return self._get_neighbors_data(
            requester_id,
            'localization',
            max_range,
            attacker=self.localization_attacker,
            message_loss=self.localization_message_loss,
            error_creator=self.localization_error_creator
        )
    
    def get_neighbors_mapping(self, requester_id, max_range=None):
        """Get mapping data from neighbors within range."""
        return self._get_neighbors_data(
            requester_id,
            'mapping',
            max_range,
            attacker=self.mapping_attacker,
            message_loss=self.mapping_message_loss
        )
    
    def get_neighbors_planning(self, requester_id, max_range=None):
        """Get planning data from neighbors within range."""
        return self._get_neighbors_data(
            requester_id,
            'planning',
            max_range,
            attacker=self.planning_attacker,
            message_loss=self.planning_message_loss
        )
    
    def get_neighbors_control(self, requester_id, max_range=None):
        """Get control data from neighbors within range."""
        return self._get_neighbors_data(
            requester_id,
            'control',
            max_range,
            attacker=self.control_attacker,
            message_loss=self.control_message_loss
        )
    
    # ========== Internal Helpers ==========
    
    def _get_neighbors_data(self, requester_id, data_type, max_range=None,
                           attacker=None, message_loss=None, error_creator=None):
        """
        Core method to get neighbors' data with communication effects.
        
        Returns only data from agents within communication range,
        with latency, errors, attacks, and message loss applied.
        """
        if requester_id not in self._agents_metadata:
            return {}
        
        requester_meta = self._agents_metadata[requester_id]
        requester_pos = requester_meta.get_position()
        comm_range = max_range if max_range is not None else requester_meta.get_comm_range()
        
        neighbors_data = {}
        
        for agent_id, agent_meta in self._agents_metadata.items():
            # Don't include self!
            if agent_id == requester_id:
                continue
            
            # Check if within communication range
            agent_pos = agent_meta.get_position()
            if requester_pos is not None and agent_pos is not None:
                distance = self._compute_distance(requester_pos, agent_pos)
                if distance > comm_range:
                    continue  # Out of range, skip
            
            # Get historical data for latency simulation
            buffer = self._message_buffers[agent_id]
            history = getattr(buffer, f'get_history_{data_type}')()
            
            if len(history) == 0:
                continue  # No data available
            
            # Apply communication effects in order
            data = self.latency_creator.apply_latency(history)
            
            if error_creator is not None:
                data = error_creator.apply_error(data)
            
            if attacker is not None:
                data = attacker.attack(data)
            
            if message_loss is not None:
                data = message_loss.apply_loss(data)
            
            # If data survived all effects, include it
            if data is not None:
                neighbors_data[agent_id] = data
        
        return neighbors_data
    
    def _compute_distance(self, pos1, pos2):
        """Compute 3D Euclidean distance between two positions."""
        try:
            # Handle carla.Location or similar
            return np.sqrt(
                (pos1.x - pos2.x)**2 +
                (pos1.y - pos2.y)**2 +
                (pos1.z - pos2.z)**2
            )
        except AttributeError:
            # Handle numpy arrays or other formats
            return np.linalg.norm(np.array(pos1) - np.array(pos2))

    # ========== Data retrieval / processing helpers ==========

    def _extract_data(self, history, attacker=None, message_loss=None, error_creator=None):
        if history is None or len(history) == 0:
            return None
        data = self.latency_creator.apply_latency(history)
        if error_creator is not None and data is not None:
            data = error_creator.apply_error(data)
        if attacker is not None and data is not None:
            data = attacker.attack(data)
        if message_loss is not None and data is not None:
            data = message_loss.apply_loss(data)
        return data

    def process_history(self, data_type, history):
        """Apply communication effects for a specific data_type on the given history."""
        effect_map = {
            'perception': {
                'attacker': self.perception_attacker,
                'message_loss': self.perception_message_loss,
                'error_creator': None,
            },
            'localization': {
                'attacker': self.localization_attacker,
                'message_loss': self.localization_message_loss,
                'error_creator': self.localization_error_creator,
            },
            'mapping': {
                'attacker': self.mapping_attacker,
                'message_loss': self.mapping_message_loss,
                'error_creator': None,
            },
            'planning': {
                'attacker': self.planning_attacker,
                'message_loss': self.planning_message_loss,
                'error_creator': None,
            },
            'control': {
                'attacker': self.control_attacker,
                'message_loss': self.control_message_loss,
                'error_creator': None,
            },
        }
        cfg = effect_map.get(data_type, {})
        return self._extract_data(history,
                                  attacker=cfg.get('attacker'),
                                  message_loss=cfg.get('message_loss'),
                                  error_creator=cfg.get('error_creator'))

    def get_perception_data(self):
        data_dict = {}
        for agent_id, buffer in self._message_buffers.items():
            data = self.process_history('perception', buffer.get_history_perception())
            if data is not None:
                data_dict[agent_id] = data
        return data_dict

    def get_localization_data(self):
        data_dict = {}
        for agent_id, buffer in self._message_buffers.items():
            data = self.process_history('localization', buffer.get_history_localization())
            if data is not None:
                data_dict[agent_id] = data
        return data_dict

    def get_mapping_data(self):
        data_dict = {}
        for agent_id, buffer in self._message_buffers.items():
            data = self.process_history('mapping', buffer.get_history_mapping())
            if data is not None:
                data_dict[agent_id] = data
        return data_dict

    def get_planning_data(self):
        data_dict = {}
        for agent_id, buffer in self._message_buffers.items():
            data = self.process_history('planning', buffer.get_history_planning())
            if data is not None:
                data_dict[agent_id] = data
        return data_dict

    def get_control_data(self):
        data_dict = {}
        for agent_id, buffer in self._message_buffers.items():
            data = self.process_history('control', buffer.get_history_control())
            if data is not None:
                data_dict[agent_id] = data
        return data_dict

    # ========== Tick / timestamp helpers ==========

    def tick(self):
        self._timestamp += 1
        return self._timestamp

    def get_timestamp(self):
        return self._timestamp
    
    # ========== Cleanup ==========
    
    def clear_resources(self):
        """Clean up all resources."""
        for buffer in self._message_buffers.values():
            buffer.clear()
        
        self._message_buffers.clear()
        self._agents_metadata.clear()
        self._connected_agents.clear()
        
        import gc
        gc.collect()