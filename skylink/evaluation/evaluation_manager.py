from skylink.evaluation.object_detection.object_detection_evaluator import ObjectDetectionEvaluator
from skylink.evaluation.planning.planning_evaluator import PlanningEvaluator
from skylink.evaluation.tracking.tracking_evaluator import TrackingEvaluator
from skylink.evaluation.segmentation.segmentation_evaluator import SegmentationEvaluator
from skylink.evaluation.driving.driving_evaluator import DrivingEvaluator


class EvaluationManager(object):
    
    def __init__(self, carla_world, config):
        self.carla_world = carla_world
        self.config = config
        self.init_evaluators()
        
    def init_evaluators(self):
        self.object_detection_evaluator = ObjectDetectionEvaluator(self.carla_world, self.config.get('object_detection', {}))
        self.planning_evaluator = PlanningEvaluator(self.carla_world, self.config.get('planning', {}))
        self.tracking_evaluator = TrackingEvaluator(self.carla_world, self.config.get('tracking', {}))
        self.segmentation_evaluator = SegmentationEvaluator(self.carla_world, self.config.get('segmentation', {}))
        self.driving_evaluator = DrivingEvaluator(self.carla_world, self.config.get('driving', {}))
        
    def eval_localization(self, localization_data):
        pass
    
    
    # @fengze
    def eval_perception(self, perception_gt):
        self.object_detection_evaluator.evaluate(gt=perception_gt)
        
    # @fengze
    # @TODO Existing version do not support tracking outputs. 
    # Should be able to get from the perception_outpus or communincation manager.
    def eval_tracking(self, tracking_gt):
        self.tracking_evaluator.evaluate(gt=tracking_gt)
        
    # @xuewen
    def eval_mapping(self, mapping_gt):
        self.segmentation_evaluator.evaluate(gt=mapping_gt)
        
    # @xuewen
    def eval_planning(self, planning_gt):
        self.planning_evaluator.evaluate(gt=planning_gt)
       
    # @xuewen 
    def eval_timestamp(self):
        self.driving_evaluator.evaluate()
        
    def tick(self):
        pass
    
    def log_eval(self):
        
        self.object_detection_evaluator.log_results()
        self.tracking_evaluator.log_results()
        self.segmentation_evaluator.log_results()
        
        self.planning_evaluator.log_results()
        self.driving_evaluator.log_results()
    