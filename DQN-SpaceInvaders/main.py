import os
import random
import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from space_invaders import *
from model import AtariNet
from agent import Agent

#``` PowerShell
# py -3.12 -m venv .venv
# ```
# When first running this you will have to install all of the imports and make sure you are on python version 3.12
#
# ``` PowerShell
# .\.venv\Scripts\Activate.ps1
# ```
# This will start up the python environment
# ```venv
# python.exe -m pip install --upgrade pip
# ```
# Normal maintenance
# ```venv
# pip install "gymnasium[atari]"
# ```
# This is for installing the atari environment
#```venv
#python -c "import ale_py; print(ale_py.__version__)"
#```
#This is just to verify that it all worked it should print
#---
#0.12.1
#---
#If the ROM is missing you also need the game binaries:
#```venv
#pip install autorom
#autorom --accept-license
#```


os.environ['KMP_DUPLICATE_LIB_OK']='True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Reproducibility: seed Python/numpy/torch + the env's action space and first reset.
#(The ALE env's own RNG is seeded by the first reset(seed=); later resets draw from the
#seeded stream, so this is enough for deterministic rollouts given fixed weights.)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# render_mode='human' opens a window so you can actually WATCH the agent play.
# The original code used 'rgb_array' and never called render(), so nothing was shown.
environment = DQNSpaceInvaders(device=device)
environment.action_space.seed(SEED)

NUM_ACTIONS = environment.action_space.n

state, info = environment.reset(seed=SEED)

#Was hardcoded num_actions=4; use NUM_ACTIONS so a different game/ROM just works.
model = AtariNet(num_actions=NUM_ACTIONS)

model = model.to(device)

model.load_the_model()

agent = Agent(model=model,
              device=device,
              epsilon=1.0,
              num_actions_warmup=10000,
              num_actions=NUM_ACTIONS,
              learning_rate=0.00025,        # DQN paper value; was 1e-5 (100x too small)
              memory_capacity=1000000,
              batch_size=64)

agent.train(env = environment, epochs=200000)
environment.close()