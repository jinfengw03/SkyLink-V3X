# @xuewen 
class DrivingEvaluator(object):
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

    def evaluate(self):
        # No GT or prediction data is needed. please evaluate the driving performance by collecting from the carla_world.
        # You may need to implmement some sensors such as collision sensors, etc.
        
        print("Evaluating driving outputs...")
        pass
        
    def log_results(self):
        print("Logging driving evaluation results...")
        pass