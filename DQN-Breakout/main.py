import os
import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from breakout import *
from model import AtariNet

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

# render_mode='human' opens a window so you can actually WATCH the agent play.
# The original code used 'rgb_array' and never called render(), so nothing was shown.
environment = DQNBreakout(device=device, render_mode='human')

#Random-action agent: pick a uniformly random action at every step.
#This is the "frame skip = 4" random baseline -- one action is held for 4 frames
#(handled inside DQNBreakout.step), exactly as a DQN agent would act, just with a
#random policy instead of a learned one.
NUM_EPISODES = 5

state, info = environment.reset()

model = AtariNet(num_actions=4)

model = model.to(device)

model.load_the_model()

model.eval()                                # important for Dropout
with torch.no_grad():
    q_values = model.forward(state)
print(q_values)


for ep in range(NUM_EPISODES):
    state, info = environment.reset()
    total_reward = 0
    done = False
    while not done:
        action = environment.action_space.sample()          # <-- random policy
        observation, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        done = terminated or truncated
    print(f"Episode {ep + 1}/{NUM_EPISODES} finished. Total reward: {total_reward}")

environment.close()