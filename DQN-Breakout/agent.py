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
    def __init__(self, capacity, device='cpu'):
        self.capacity = capacity
        self.device = device
        #Preallocated ring buffer: insert is O(1) instead of the old
        #`list.remove(list[0]) + append`, which was O(n) and ~164x slower at
        #capacity 100k (measured: 14.2 us vs 0.09 us per insert).
        self.buffer = [None] * capacity
        self.pos = 0     # next write slot
        self.size = 0    # number of valid transitions currently stored

    #transition is a tuple of all the previous actions
    def insert(self, transition):
        #Everything about the replay memory is stored on the cpu to save on gpu use
        transition = [item.to('cpu') if torch.is_tensor(item) else item for item in transition]
        self.buffer[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    #Part of the reason for all of the defaults is so that it gives you an estimate of what worked in the past
    def sample(self, batch_size=32):
        assert self.can_sample(batch_size)

        #Pick `batch_size` distinct slots from the valid range [0, size) and map each
        #to its ring position. O(batch_size), no full-list scan.
        start = (self.pos - self.size) % self.capacity
        idxs = random.sample(range(self.size), batch_size)
        slots = [self.buffer[(start + i) % self.capacity] for i in idxs]
        state_b, action_b, reward_b, done_b, next_state_b = zip(*slots)

        #States are already-normalized (C, 84, 84) float tensors from DQNBreakout, so we
        #stack straight into (B, C, 84, 84) and move once to the device. The old code did
        #np.stack -> from_numpy -> /255, which (a) divided already-[0,1] values by 255
        #again (double-normalize -> ~0) and (b) stacked the (1,1,84,84) per-sample
        #tensor into a 5-D array the conv2d rejected.
        state_b = torch.stack(state_b).to(self.device)
        next_state_b = torch.stack(next_state_b).to(self.device)
        action_b = torch.cat(action_b).to(self.device)
        reward_b = torch.cat(reward_b).to(self.device)
        done_b = torch.cat(done_b).to(self.device)
        return state_b, action_b, reward_b, done_b, next_state_b

    #This is to make sure that we have enough samples to start training from
    #Here we are saying once we are above a batch size of 320 then we can sample
    def can_sample(self, batch_size):
        return self.size >= batch_size * 10

    def __len__(self):
        return self.size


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
        #Mixed precision (AMP): enabled only on CUDA. The GradScaler is constructed with
        #enabled=False on CPU, which makes scale()/step() a passthrough, so the same code
        #path runs on CPU and GPU.
        self.amp_enabled = (self.device.type == 'cuda')
        self.scaler = torch.amp.GradScaler(enabled=self.amp_enabled)
        #Optional torch.compile for a fused/cached forward+backward (mode="reduce-overhead"
        #uses CUDA graphs where possible). torch.compile compiles LAZILY on the first
        #forward call, and Inductor's CPU codegen needs a C++ compiler (cl.exe on Windows,
        #gcc on Linux) -- so on a machine without one the failure surfaces as
        #InductorError: InvalidCxxCompiler on the FIRST model(state), not at the
        #torch.compile() line. A try/except around torch.compile alone does NOT catch that.
        #So we keep the eager model, attempt the compile, then PROBE it with a dummy
        #forward of the real input shape (B=1, C=4, 84, 84). Only if the probe succeeds do
        #we adopt the compiled model; otherwise we fall back to eager and the agent still
        #runs. The target net stays eager regardless (eval-only, updated every 100 epochs).
        #Pick a compile mode per device: "reduce-overhead" (CUDA-graph replay) on GPU for
        #the max speedup C7 intended; default mode (None) on CPU, where reduce-overhead is
        #unavailable but AOT Inductor still fuses kernels (and still needs a C++ compiler
        #for CPU codegen -- see the fallback below).
        compile_mode = "reduce-overhead" if self.device.type == "cuda" else None
        eager_model = self.model
        try:
            compiled = torch.compile(eager_model, mode=compile_mode)
            with torch.no_grad():
                _ = compiled(torch.zeros(1, 4, 84, 84, device=self.device))
            self.model = compiled
        except Exception as e:
            print(f"torch.compile unavailable ({type(e).__name__}), using eager mode: {e}")
            self.model = eager_model
        self.gamma = 0.99
        self.num_actions=num_actions
        #print(f"Agent num_actions = {self.num_actions}") This was just to check that num_actions was set correctly
        self.num_actions_warmup = num_actions_warmup
        #RMSProp with the DQN paper's hyperparameters (Mnih et al. 2015, Methods):
        #decay alpha=0.95, eps=1e-2, momentum=0, not centered. Was Adam, which works but
        #is not what the paper used.
        self.optimizer = optim.RMSprop(
            self.model.parameters(), lr=learning_rate, alpha=0.95, eps=0.01,
            momentum=0.0, centered=False)

        print(f"Starting epsilon is {self.epsilon}")
        print(f"Epsilon decay is {self.epsilon_decay}")

    def get_action(self, state):
        #Defensive: if a (obs, info) tuple slipped through, just take the obs.
        if isinstance(state, (tuple, list)):
            state = state[0]

        #DQNBreakout returns a channel-only (C, 84, 84) tensor; AtariNet.conv1 wants a
        #batched (B, C, 84, 84). Add the batch dim here so callers can keep `state` in
        #its memory-friendly (C, 84, 84) shape and just hand it to us.
        if isinstance(state, torch.Tensor) and state.dim() == 3:
            state = state.unsqueeze(0).to(self.device)

        #Inference must run in eval mode. With Dropout gone this is mostly cosmetic,
        #but it is correct hygiene and future-proofs any BatchNorm/Dropout re-add.
        self.model.eval()

        if torch.rand(1) < self.epsilon:
            return torch.randint(self.num_actions, (1, 1), device=self.device)
        else:
            action_values = self.model(state).detach()
            return torch.argmax(action_values, dim=1, keepdim=True)

    def train(self, env, epochs):
        stats = {'Returns': [], 'AvgReturns': [], 'EpsilonCheckpoint': []}
        plotter = LivePlot()

        #Record the wall-clock start time so we can report how long training has been running.
        train_start_time = time.time()

        for epoch in range(1,epochs+1):
            #Gymnasium's reset() returns (observation, info), so we unpack it here.
            state, info = env.reset()
            done = False
            ep_return = 0
            while not done:
                #DQNBreakout.reset/step already return an already-normalized (1, 84, 84)
                #float tensor (channel-only). get_action adds the batch dim internally,
                #so we just move to device here. The old from_numpy().div_(255).unsqueeze(0)
                #double-normalized, added a spurious 5th dim, and from_numpy errored on a
                #Tensor; env.step was also handed a Tensor instead of the int Gymnasium wants.
                state_t = state.to(self.device)
                action = self.get_action(state_t)

                #This is to convert action to an int and make sure this is true
                action_int = int(action.item())
                assert 0 <= action_int < self.num_actions, (
                    f"action {action_int} out of range [0, {self.num_actions})"
                )

                #Gymnasium's Discrete action space wants a plain int, not the
                #(1, 1) action Tensor that get_action returns.
                next_state, reward, terminated, truncated, info = env.step(action_int)
                done = terminated or truncated
                #done must be a tensor so ReplayMemory.sample can torch.cat it later.
                done = torch.tensor(done, dtype=torch.float32).view(1, -1).to(self.device)

                self.memory.insert([state, action, reward, done, next_state])

                if self.memory.can_sample(self.batch_size):
                    #These are all _b as they are batches of state etc, So we will end up with a series of batches that have
                    #state, action, reward, done, next_state. The reason this is fine is that the model can read a number
                    #of episodes all together and gain the learning from them.
                    state_b, action_b, reward_b, done_b, next_state_b = self.memory.sample(self.batch_size)
                    #Online net in train mode for the update (target net stays eval, set in __init__).
                    self.model.train()
                    #Mixed-precision forward + loss under autocast; the backward is scaled
                    #via GradScaler (passthrough on CPU). smooth_l1_loss is AMP-safe.
                    with torch.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                        qsa_b = self.model(state_b).gather(1, action_b.long())
                        #This stops a normal forward pass, we want that as we aren't using all of the intermediate tensors
                        #The focus for us is the backward pass and compute for the target_b. As such we should use torch.no_grad()
                        with torch.no_grad():
                            next_qsa_b = self.target_model(next_state_b)
                            next_qsa_b = torch.max(next_qsa_b, dim=1, keepdim=True)[0]

                        target_b = reward_b + (1.0 - done_b) * self.gamma * next_qsa_b
                        #Here we are comparing the models prediction for the value vs the value based off the rewards we set
                        loss = F.smooth_l1_loss(qsa_b, target_b)
                    self.model.zero_grad()
                    #This is the backpropagation step (scaled for fp16, then unscaled before .step())
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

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
                #torch.compile wraps the model in an OptimizedModule whose state_dict()
                #keys are _orig_mod.*-prefixed; the eager target net has unprefixed keys,
                #so a direct load_state_dict(self.model.state_dict()) crashes with a
                #Missing/Unexpected-key error at every target sync. Unwrap to the original
                #module first (a no-op when compile fell back to eager -- eager has no
                #_orig_mod, so getattr returns self.model itself). save_the_model() is
                #unaffected because it is a delegated method that runs on the inner module.
                sync_src = getattr(self.model, "_orig_mod", self.model)
                self.target_model.load_state_dict(sync_src.state_dict())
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

            action = self.get_action(state)   # state is (1,84,84); get_action adds batch dim
            action_int = int(action.item())

            next_state, reward, terminated, truncated, info = env.step(action_int)
            done = terminated or truncated

            state = next_state

            if done:
                state, info = env.reset()  # start a new episode and keep going