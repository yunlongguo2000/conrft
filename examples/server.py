import Pyro5.api
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from experiments.mappings import CONFIG_MAPPING
import Pyro5
import base64
import numpy as np
from io import BytesIO
import time
def numpy_to_b64(obj):
    if isinstance(obj, np.ndarray):
        buf = BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    elif isinstance(obj, dict):
        return {k: numpy_to_b64(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [numpy_to_b64(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(numpy_to_b64(v) for v in obj)
    else:
        return obj

@Pyro5.api.expose
class Service:
    def __init__(self):
        self.env = None
        self.last_time = time.time()

    def get_environment(self, exp_name, train_cfg, fake_env=False, save_video=False, classifier=True, stack_obs_num=2):
        env = CONFIG_MAPPING[exp_name].get_environment(train_cfg, fake_env=fake_env, save_video=save_video, classifier=classifier, stack_obs_num=stack_obs_num)
        self.env = RecordEpisodeStatistics(env)
        uri = daemon.register(self.env)  
        return uri

    def env_reset(self, options=None):
        obs, info = self.env.reset(options=options)
        obs = numpy_to_b64(obs)
        info = numpy_to_b64(info)
        return obs, info

    def env_action_space_sample(self):
        return numpy_to_b64(self.env.action_space.sample())
    
    def env_observation_space_sample(self):
        return numpy_to_b64(self.env.observation_space.sample())
    
    def env_step(self, actions):
        start = time.time()
        next_obs, reward, done, truncated, info = self.env.step(np.array(actions))
        print(f"Step time: {time.time() - start:.4f} seconds")
        next_obs = numpy_to_b64(next_obs)
        info = numpy_to_b64(info)
        print(f"transfer time: {time.time() - start:.4f} seconds")
        return next_obs, reward, done, truncated, info

    def env_request(self, name, param):
        self.env.request(name=name, param=param)
        return True 

daemon = Pyro5.api.Daemon(host="0.0.0.0", port=50003)
uri = daemon.register(Service, objectId="server")

try:
    daemon.requestLoop()
finally:
    print("Shutting down daemon...")
    daemon.close() 