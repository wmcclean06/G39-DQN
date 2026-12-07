import copy
import random
import time

import torch
from torch import optim
import torch.nn.functional as F
from plot import LivePlot
import numpy as np


#This is the context window for LLMs here it is the amount of games an agent can replay back in training
class ReplayMemory:
    def __init__(self, capacity,device='cpu'):
        self.capacity = capacity
        self.memory = []
        self.position = 0
        self.device = device
        self.memory_max_report = 0

    #transition is a tuple of all the previous actions
    def insert(self, transition):
        #Everything about the replay memory is stored on the cpu to save on gpu use
        transition = [item.to('cpu') if torch.is_tensor(item) else item for item in transition]
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
        else:
            self.memory.remove(self.memory[0])
            self.memory.append(transition)

    #Part of the reason for all of the defaults is so that it gives you an estimate of what worked in the past
    def sample(self, batch_size=32):
        assert self.can_sample(batch_size)

        batch = random.sample(self.memory, batch_size)
        state_b, action_b, reward_b, done_b, next_state_b = zip(*batch)
        def _frames_to_tensor(frames):
            #frames: tuple of uint8 arrays, each (C, 84, 84) or (84, 84)
            arr = np.stack(frames)  # (B, C, 84, 84) uint8
            t = torch.from_numpy(arr)  # zero-copy view
            return (t.float() / 255.0).to(self.device)  # one normalize + one H2D

        state_b = _frames_to_tensor(state_b)
        next_state_b = _frames_to_tensor(next_state_b)
        action_b = torch.cat(action_b).to(self.device)
        reward_b = torch.cat(reward_b).to(self.device)
        done_b = torch.cat(done_b).to(self.device)
        return state_b, action_b, reward_b, done_b, next_state_b

    #This is to make sure that we have enough samples to start training from
    #Here we are saying once we are above a batch size of 320 then we can sample
    def can_sample(self, batch_size):
        return len(self.memory) >= batch_size*10

    def __len__(self):
        return len(self.memory)


class Agent:
    #epsilon is the value for random actions, min_epsilon is the lowest this value can go to as some amount of random
    #actions helps the model learn, The term for this is the explore exploit dilemma
    def __init__(self, model, device='cpu', epsilon=1.0, min_epsilon=0.1,
                 num_actions_warmup=10000,num_actions=None,memory_capacity=10000,batch_size=32,
                 learning_rate=0.00025):
        self.device = device
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.min_epsilon = min_epsilon
        self.memory = ReplayMemory(capacity=memory_capacity, device=device)
        self.model = model
        self.target_model = copy.deepcopy(model).eval()
        #This is directly from the videos
        self.epsilon_decay = 1-(((epsilon - min_epsilon)/num_actions_warmup)*2)
        self.model.to(self.device)
        self.target_model.to(self.device)
        self.gamma = 0.99
        self.num_actions=num_actions
        #print(f"Agent num_actions = {self.num_actions}") This was just to check that num_actions was set correctly
        self.num_actions_warmup = num_actions_warmup
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        print(f"Starting epsilon is {self.epsilon}")
        print(f"Epsilon decay is {self.epsilon_decay}")

    def get_action(self, state):
        #Defensive: if a (obs, info) tuple slipped through, just take the obs.
        if isinstance(state, (tuple, list)):
            state = state[0]

        if torch.rand(1) < self.epsilon:
            return torch.randint(self.num_actions, (1, 1), device=self.device)
        else:
            action_values = self.model(state).detach()
            return torch.argmax(action_values, dim=1, keepdim=True)

    def train(self, env, epochs):
        stats = {'Returns': [], 'AvgReturn': [], 'EpsilonCheckpoint': []}
        plotter = LivePlot()

        #Record the wall-clock start time so we can report how long training has been running.
        train_start_time = time.time()

        for epoch in range(1,epochs+1):
            #Gymnasium's reset() returns (observation, info), so we unpack it here.
            state, info = env.reset()
            done = False
            ep_return = 0
            while not done:
                #state from env is uint8 numpy; get_action expects a
                #normalized float tensor, so normalize just this one frame.
                state_t = torch.from_numpy(state).float().div_(255.0).unsqueeze(0).to(self.device)
                action = self.get_action(state_t)

                #This is to convert action to an int and make sure this is true
                action_int = int(action.item())
                assert 0 <= action_int < self.num_actions, (
                    f"action {action_int} out of range [0, {self.num_actions})"
                )

                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                #done must be a tensor so ReplayMemory.sample can torch.cat it later.
                done = torch.tensor(done, dtype=torch.float32).view(1, -1).to(self.device)

                self.memory.insert([state, action, reward, done, next_state])

                if self.memory.can_sample(self.batch_size):
                    #These are all _b as they are batches of state etc, So we will end up with a series of batches that have
                    #state, action, reward, done, next_state. The reason this is fine is that the model can read a number
                    #of episodes all together and gain the learning from them.
                    state_b, action_b, reward_b, done_b, next_state_b = self.memory.sample(self.batch_size)
                    qsa_b = self.model(state_b).gather(1,action_b.long())
                    #This stops a normal forward pass, we want that as we aren't using all of the intermediate tensors
                    #The focus for us is the backward pass and compute for the target_b. As such we should use torch.no_grad()
                    with torch.no_grad():
                        next_qsa_b = self.target_model(next_state_b)
                        next_qsa_b = torch.max(next_qsa_b, dim=1, keepdim=True)[0]

                    target_b = reward_b + (1.0 - done_b) * self.gamma * next_qsa_b
                    #Here we are comparing the models prediction for the value vs the value based off the rewards we set
                    loss = F.smooth_l1_loss(qsa_b, target_b)
                    self.model.zero_grad()
                    #This is the backpropagation step
                    loss.backward()
                    self.optimizer.step()

                state = next_state
                ep_return += reward.item()

            stats['Returns'].append(ep_return)

            if self.epsilon > self.min_epsilon:
                self.epsilon = self.epsilon * self.epsilon_decay

            #The number chosen here is arbitrary this is just printing the statistics for the model
            if epoch % 10 == 0:
                self.model.save_the_model()
                print("")

                #If you try to plot everything the graph is crazy
                #This is just zooming in on the last 100
                average_return = np.mean(stats['Returns'][-100:])

                stats['AvgReturns'].append(average_return)
                #This was useful to know from the authors experience
                stats['EpsilonCheckpoint'].append(self.epsilon)

                #How much wall-clock time has passed since the start of training.
                elapsed = time.time() - train_start_time
                #Format as H:MM:SS so it is easy to read at a glance.
                elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

                #For the first 100 return the stats from that episode after the first 100 return the average
                if(len(stats['Returns'])) >100:
                    print(
                        f"Epoch: {epoch} - "
                        f"Average Return: {np.mean(stats['Returns'][-100:])} - "
                        f"Epsilon: {self.epsilon} - "
                        f"Elapsed: {elapsed_str} ({elapsed:.1f}s)")
                else:
                    print(
                        f"Epoch: {epoch} - "
                        f"Episode Return: {np.mean(stats['Returns'][-1:])} - "
                        f"Epsilon: {self.epsilon} - "
                        f"Elapsed: {elapsed_str} ({elapsed:.1f}s)")

            if epoch % 100 == 0:
                self.target_model.load_state_dict(self.model.state_dict())
                plotter.update_plot(stats)

            #This is useful as it lets you save a version of the model and see what it learnt at a specific time
            if epoch % 1000 == 0:
                self.model.save_the_model(f"models/model_iter_{epoch}.pt")

        return stats

    def test(self, env):
        #Gymnasium's reset() returns (observation, info), so we unpack it here.
        state, info = env.reset()
        done = False
        for _ in range(1000):
            # Let you watch it play
            time.sleep(0.01)

            action = self.get_action(state)
            action_int = int(action.item())

            next_state, reward, terminated, truncated, info = env.step(action_int)
            done = terminated or truncated

            state = next_state

            if done:
                state, info = env.reset()  # start a new episode and keep going