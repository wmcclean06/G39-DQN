import os
import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from breakout import *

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


os.environ['KMP_DUPLICATE_LIB_OK']='True'

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

environment = DQNBreakout(device=device)

state, info = environment.env.reset()

for i in range(100):
    action = environment.action_space.sample()
    observation, reward, terminated, truncated, info = environment.step(action)
    if terminated or truncated:
        state,info = environment.reset()