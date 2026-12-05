#This is the custom gym environment
import collections
import gymnasium as gym
import numpy as np
import cv2
from PIL import Image
import torch
import ale_py

#Repeat 4 means we are taking the same action for 4 frames in a row
#Because of an issue with the gym environment we take the average of the last two frames
#The AI we are building has no concept of what a life is so we have to tell it what lives are so it can
#Think about them and act accordingly
#In this code state and observation are practically the same thing
#Theoretically state is a part of the environment such as lives and observation is the entire environment so the full game

#DQN paper preprocessing (Mnih et al., 2013, "Playing Atari with Deep Reinforcement Learning"):
#  - frame-skip k = 4 (one action repeated for 4 frames)
#  - max over the last 2 frames to remove Atari flicker
#  - grayscale + downsample to 84x84
#  - stack the last 4 processed frames
#
#BUG FIX: the original code passed frame_skip=4 to AtariPreprocessing AND then looped 4
#times inside step(), so every agent step advanced 16 ALE frames instead of 4.
#AtariPreprocessing now gets frame_skip=1 (it only does grayscale+resize+noop), and the
#frame-skip + max-pool is done here, exactly as the paper describes.




class DQNBreakout(gym.Wrapper):
    def __init__(self, render_mode='rgb_array', frame_skip=4,device='cpu'):
        gym.register_envs(ale_py)
        env = gym.make("ALE/Breakout-v5", frameskip=1, render_mode=render_mode)
        #Create environment, disable built-in frame skipping (frameskip=1) so the
        #frame-skip below is the ONLY one applied -- matches the DQN paper (k = 4).
        env = gym.wrappers.AtariPreprocessing(
            env,
            frame_skip=1,                 # <-- FIX: no skipping here; the wrapper does it
            screen_size=84,
            grayscale_obs=True,
            scale_obs=False,
            terminal_on_life_loss=True    # <-- handles life-loss terminal signal
        )
        env = gym.wrappers.FrameStackObservation(env, stack_size=4)  # stack last 4 frames
        super().__init__(env)
        self.frame_skip = frame_skip
        self.frame_buffer = collections.deque(maxlen=2)   # last 2 frames for max-pool

    def reset(self, **kwargs):
        self.frame_buffer.clear()
        obs, info = self.env.reset(**kwargs)
        self.frame_buffer.append(obs)
        return obs, info

    def step(self, action):
        total_reward = 0
        terminated = truncated = False
        #Frame-skip: repeat the chosen action for `frame_skip` (4) consecutive frames,
        #exactly as in the DQN paper. AtariPreprocessing no longer skips, so this is
        #the only place skipping happens (previously it was applied twice -> 16 frames/step).
        for i in range(self.frame_skip):
            observation, reward, terminated, truncated, info = self.env.step(action)
            # In the context of Breakout specifically An episode is one full game
            # terminated: indicates the episode has truly ended (e.g., the agent died, won, etc.)
            # truncated: indicates the episode was forcibly interrupted due to a time limit or other external
            done = terminated or truncated
            total_reward += reward
            self.frame_buffer.append(observation)
            if done:
                break

        #Max over the last 2 frames to remove Atari flickering (DQN paper, section 3).
        max_frame = np.max(np.stack(self.frame_buffer), axis=0)
        return max_frame, total_reward, terminated, truncated, info
