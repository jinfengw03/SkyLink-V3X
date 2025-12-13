# @fengze
class ObjectDetectionEvaluator(object):
    def __init__(self, carla_world, config):
        self.carla_world = carla_world
        self.config = config
        '''
        self.evaluation_results = {
            timestamp: {
                agent_id: score
            }
        }
        '''
        self.evaluation_results = {}

    def evaluate(self, gt, pred=None):
        # Note that pred is not provided for now because the model part has not been implemented yet.
        # @TODO Please fake some prediction data and document the required prediction format.
        
        print("Evaluating object detection outputs...")
        pass
        
    def log_results(self):
        print("Logging object detection evaluation results...")
        pass