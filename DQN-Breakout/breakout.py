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
            scale_obs=False,
        )

        super().__init__(env)

        #This is arbitrary you can make it bigger or smaller, but the paper they are building off mentions this number
        self.image_shape = (84,84)

        self.device = device

        self.frame_skip = frame_skip
        self.frame_buffer = collections.deque(maxlen=2) # last 2 frames for max-pool
        self.lives = env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        #This is us clearing the frame buffer so we start on a blank slate
        self.frame_buffer.clear()
        #This is reseting all the variables we need from the environment so we don't remember something from the previous ep
        obs, info = self.env.reset(**kwargs)
        # fill the buffer so max-pool over 2 frames works on the very first step
        for _ in range(self.frame_buffer.maxlen):
            self.frame_buffer.append(obs)
        #This is reseting lives
        self.lives = self.env.unwrapped.ale.lives()
        #This is now processing the observation so the frame buffer is the same as the one output by step
        processed = self.process_observation(np.max(np.stack(self.frame_buffer), axis=0))
        return processed, info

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

            current_lives = self.env.unwrapped.ale.lives()


            # The number 1 was chosen as it would mean that losing a life is the same as a single score
            if current_lives < self.lives:
                total_reward = total_reward-1
                self.lives = current_lives

            print(f"lives: {current_lives} Total reward: {total_reward}")

            self.frame_buffer.append(observation)
            if done:
                break

        #Max over the last 2 frames to remove Atari flickering (DQN paper, section 3).
        max_frame = np.max(np.stack(self.frame_buffer), axis=0)
        max_frame = self.process_observation(max_frame)
        max_frame = max_frame.to(self.device)

        total_reward = torch.tensor(total_reward).view(1,-1).float()
        total_reward = total_reward.to(self.device)

        done = torch.tensor(done).view(1,-1).float()
        done = done.to(self.device)


        return max_frame, total_reward, terminated, truncated, info

    def process_observation(self, observation):

        img = Image.fromarray(observation)
        img = img.resize(self.image_shape)
        img = img.convert("L") # This is now handling the greyscale
        img = np.array(img)
        img = torch.from_numpy(img).float()
        img = img.unsqueeze(0) #This is done poorly and there is probably a better way of doing it
        img = img.unsqueeze(0)
        img = img / 255 # This is to make all of the values between 0 and 1

        img = img.to(self.device)

        return img
