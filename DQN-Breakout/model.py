import torch
import torch.nn as nn
import numpy as np
import os

class AtariNet(nn.Module):
    #num_actions could be hardcoded but allowing it to change makes it easier to change for different games
    def __init__(self,num_actions=4):

        super(AtariNet,self).__init__()

        self.relu = nn.ReLU()

        #The values for the convolutional layers comes from the paper
        #in_channels=4: the env now stacks 4 frames (FrameStackObservation) so the
        #network sees motion. Was 1 (single frame -> no velocity signal).
        self.conv1 = nn.Conv2d(4,32,kernel_size=(8,8),stride=(4,4))
        self.conv2 = nn.Conv2d(32,64,kernel_size=(4,4),stride=(2,2))
        self.conv3 = nn.Conv2d(64,64,kernel_size=(3,3),stride=(1,1))

        self.flatten = nn.Flatten()

        #Dropout removed: it is not in the DQN paper (Mnih et al. 2015), and the online
        #model was never toggled to eval(), so Dropout was also active during greedy
        #action selection -- silently perturbing inference every step.

        #Technically you can run the convs through a formula to get 3136 how the person doing the videos advises is
        #Run your code with a random value and the error will tell you the correct number
        #The 1024 is the amount of neurons and this whole layer will make a decision on which action should be taken
        self.action_value1 = nn.Linear(3136,1024)
        self.action_value2 = nn.Linear(1024, 1024)
        self.action_value3 = nn.Linear(1024, num_actions)

        #The video author suggest that these should be similar
        self.state_value1 = nn.Linear(3136,1024)
        self.state_value2 = nn.Linear(1024, 1024)
        self.state_value3 = nn.Linear(1024, 1)

    def forward(self,x):
        #We now make sure that x is a Tensor
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=next(self.parameters()).device)
        else:
            x = x.to(dtype=torch.float32, device=next(self.parameters()).device)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.flatten(x) #Turns a multidimensional array into a flat array

        state_value = self.relu(self.state_value1(x))
        state_value = self.relu(self.state_value2(state_value))
        state_value = self.relu(self.state_value3(state_value))

        action_value = self.relu(self.action_value1(x))
        action_value = self.relu(self.action_value2(action_value))
        action_value = self.relu(self.action_value3(action_value))

        #This means we get one number for the state_value and for action value it seems there is an amount of leakage
        #As such we remove the mean to get the action values that 'matter'
        output = state_value + (action_value-action_value.mean())
        return output

    def save_the_model(self,weights_filename="models/latest_weights.pt"):
        #makedirs(exist_ok=True) so it works even if "models/" already exists (os.mkdir
        #raised FileExistsError on the second save) or a parent is missing.
        os.makedirs(os.path.dirname(weights_filename) or ".", exist_ok=True)
        torch.save(self.state_dict(),weights_filename)

    def load_the_model(self,weights_filename="models/latest_weights.pt"):
        try:
            #map_location='cpu' so a checkpoint saved on a GPU box loads on a CPU-only
            #box; the caller moves the model to its device afterwards.
            state = torch.load(weights_filename, map_location='cpu')
            self.load_state_dict(state)
            print(f"Successfully loaded model file: {weights_filename}")
        except Exception as e:
            #Don't swallow KeyboardInterrupt / SystemExit, and actually report the cause
            #(the old bare `except:` + ".format()" on a placeholder-less string printed
            #a useless fixed message and never even showed the filename).
            print(f"Failed to load model file {weights_filename}: {e.__class__.__name__}: {e}")