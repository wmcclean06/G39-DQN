#This is the custom gym environment
import gymnasium as gym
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
#Frame-skip is delegated to AtariPreprocessing(frame_skip=4), which performs the k=4
#repeat + 2-frame max-pool in a single C-level call inside Gymnasium instead of a
#Python loop in step(). FrameStackObservation(4) stacks the last 4 processed frames so
#the network sees motion. This wrapper then only adds life-loss reward shaping on top of
#the already-processed (grayscale, 84x84, max-pooled, 4-frame-stacked) observation.




class DQNSpaceInvaders(gym.Wrapper):
    def __init__(self, render_mode='rgb_array', frame_skip=4,device='cpu'):
        gym.register_envs(ale_py)
        env = gym.make("ALE/SpaceInvaders-v5", frameskip=1, render_mode=render_mode)
        #Base env does 1 ALE frame per step (frameskip=1). AtariPreprocessing then does
        #the DQN paper's k=4 frame-skip + 2-frame max-pool natively, so we do NOT loop
        #in step() -- one env.step here advances exactly 4 ALE frames.
        env = gym.wrappers.AtariPreprocessing(
            env,
            frame_skip=frame_skip,        # native k=4 skip + max-pool (DQN paper)
            screen_size=84,
            scale_obs=False,
        )
        #Stack the last 4 processed frames so the network can see motion (invader/bullet motion).
        #The header comment claimed this all along but the original code never did it.
        #Output goes from (84,84) to (4,84,84); conv1 is bumped to in_channels=4 to match.
        #Gymnasium 1.0+ FrameStackObservation signature is (env, stack_size, *, padding_type);
        #there is NO `lazy` kwarg (LazyFrames/lz4 were removed), and the wrapped obs is a
        #plain ndarray, so torch.as_tensor handles it directly in process_observation.
        env = gym.wrappers.FrameStackObservation(env, stack_size=4)

        super().__init__(env)
        self.device = device
        self.frame_skip = frame_skip
        self.lives = env.unwrapped.ale.lives()

    def reset(self, **kwargs):
        #AtariPreprocessing.reset already returns the max-pooled, grayscale, 84x84 obs,
        #so we only need to wrap it as a tensor and reset the life counter.
        obs, info = self.env.reset(**kwargs)
        #This is reseting lives
        self.lives = self.env.unwrapped.ale.lives()
        #This is now processing the observation so the frame buffer is the same as the one output by step
        processed = self.process_observation(obs)
        return processed, info

    def step(self, action):
        #AtariPreprocessing does the k=4 frame-skip and 2-frame max-pool in one C-level
        #call, so a single env.step here advances exactly 4 ALE frames and returns the
        #already-processed (grayscale, 84x84, max-pooled) observation. No Python loop.
        prev_lives = self.lives
        observation, reward, terminated, truncated, info = self.env.step(action)
        # In the context of Space Invaders specifically An episode is one full game
        # terminated: indicates the episode has truly ended (e.g., the agent died, won, etc.)
        # truncated: indicates the episode was forcibly interrupted due to a time limit or other external

        #Life-loss reward shaping: subtract 1 per life lost during the skipped frames.
        #With the loop gone we compare lives before/after the single AtariPreprocessing
        #step instead of checking each frame. The number 1 was chosen as it would mean
        #that losing a life is the same as a single score.
        current_lives = self.env.unwrapped.ale.lives()
        lives_lost = prev_lives - current_lives
        if lives_lost > 0:
            reward = reward - lives_lost
        self.lives = current_lives

        max_frame = self.process_observation(observation)
        max_frame = max_frame.to(self.device)

        total_reward = torch.tensor(reward).view(1,-1).float()
        total_reward = total_reward.to(self.device)

        return max_frame, total_reward, terminated, truncated, info

    def process_observation(self, observation):
        #Input is a (4, 84, 84) uint8 stack of 4 grayscale frames coming straight out of
        #FrameStackObservation -- already grayscale, already 84x84, already channel-led.
        #So we just tensorize + normalize to [0,1] -> (4, 84, 84). No cvtColor (would
        #crash on grayscale, verified), no resize (no-op), no unsqueeze (channel dim
        #already present). The agent adds the batch dim; ReplayMemory stacks into (B,4,84,84).
        img = torch.as_tensor(observation).float() / 255.0
        return img.to(self.device)
