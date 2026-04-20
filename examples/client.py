import Pyro5.api
import pickle
import time
import base64
import numpy as np
from io import BytesIO
from experiments.mappings import CONFIG_MAPPING
uri = "PYRO:server@127.0.0.1:50000"

def b64_to_numpy(obj):
    if isinstance(obj, str):
        try:
            bytes_data = base64.b64decode(obj)
            return np.load(BytesIO(bytes_data), allow_pickle=False)
        except Exception:
            return obj
    elif isinstance(obj, dict):
        return {k: b64_to_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [b64_to_numpy(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(b64_to_numpy(v) for v in obj)
    else:
        return obj
    
def wait_for_server(uri, retry_interval=1):
    while True:
        try:
            client = Pyro5.api.Proxy(uri)
            client._pyroBind() 
            print("Server is online!")
            return client
        except Exception as e:
            print("Wait for local server...", e)
            time.sleep(retry_interval)

client = wait_for_server(uri)
exp_name = "pick_insert_test_tube"
train_cls = CONFIG_MAPPING[exp_name].TrainConfig
train_config = train_cls()
env_uri = client.get_environment(exp_name, dict(train_cls.__dict__), fake_env=False, save_video=False, classifier=True, stack_obs_num=2)
env = Pyro5.api.Proxy(env_uri)
obs, info = client.env_reset()
actions = client.env_action_space_sample()
obs = client.env_observation_space_sample()
for i in range(8):
    start = time.time()
    next_obs, reward, done, truncated, info = client.env_step(b64_to_numpy(actions).tolist())
    print(time.time() - start)
client.env_request(name="reset", param=True)
start = time.time()
next_obs = b64_to_numpy(next_obs)
obs = b64_to_numpy(obs)
info = b64_to_numpy(info)
actions = b64_to_numpy(actions)
print(time.time() - start)

