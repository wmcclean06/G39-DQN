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




class DQNBreakout(gym.Wrapper):
    def __init__(self, render_mode='rgb_array', frame_skip=4,device='cpu'):
        gym.register_envs(ale_py)
        env = gym.make("ALE/Breakout-v5", frameskip=1, render_mode=render_mode)
        #Create environment, disable built-in frame skipping
        env = gym.wrappers.AtariPreprocessing(
            env,
            frame_skip=frame_skip,
            screen_size=84,
            grayscale_obs=True,
            scale_obs=False,
            terminal_on_life_loss=True  # <-- handles life-loss terminal signal
        )
        env = gym.wrappers.FrameStackObservation(env, stack_size=4)  # optional, for stacking
        super().__init__(env)
        self.frame_buffer = collections.deque(maxlen=2)

    def reset(self, **kwargs):
        self.frame_buffer.clear()
        obs, info = self.env.reset(**kwargs)
        self.frame_buffer.append(obs)
        return obs, info

    def step(self, action):
        total_reward = 0
        terminated = truncated = False
        for i in range(4):
            observation, reward, terminated, truncated, info = self.env.step(action)
            # In the context of Breakout specifically An episode is one full game
            # terminated: indicates the episode has truly ended (e.g., the agent died, won, etc.)
            # truncated: indicates the episode was forcibly interrupted due to a time limit or other external
            done = terminated or truncated
            total_reward += reward
            self.frame_buffer.append(observation)
            if done:
                break

        max_frame = np.max(np.stack(self.frame_buffer), axis=0)
        return max_frame, total_reward, terminated, truncated, info