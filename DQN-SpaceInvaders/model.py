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
        self.conv1 = nn.Conv2d(1,32,kernel_size=(8,8),stride=(4,4))
        self.conv2 = nn.Conv2d(32,64,kernel_size=(4,4),stride=(2,2))
        self.conv3 = nn.Conv2d(64,64,kernel_size=(3,3),stride=(1,1))

        self.flatten = nn.Flatten()

        #This is a layer that randomly drops out a number of the weights of the network, it is to add randomness so it
        #doesn't get stuck in a valley of doom, p=0.2 means about 20% will be dropped
        self.dropout = nn.Dropout(p=0.2)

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
        state_value = self.dropout(state_value)
        state_value = self.relu(self.state_value2(state_value))
        state_value = self.dropout(state_value)
        state_value = self.relu(self.state_value3(state_value))

        action_value = self.relu(self.action_value1(x))
        action_value = self.dropout(action_value)
        action_value = self.relu(self.action_value2(action_value))
        action_value = self.dropout(action_value)
        action_value = self.relu(self.action_value3(action_value))

        #This means we get one number for the state_value and for action value it seems there is an amount of leakage
        #As such we remove the mean to get the action values that 'matter'
        output = state_value + (action_value-action_value.mean())
        return output

    def save_the_model(self,weights_filename="models/latest_weights.pt"):
        if not os.path.exists("models"):
            os.mkdir("models")
        torch.save(self.state_dict(),weights_filename)

    def load_the_model(self,weights_filename="models/latest_weights.pt"):
        try:
            self.load_state_dict(torch.load(weights_filename))
            print("Successfully loaded Model file ".format(weights_filename))
        except:
            print("Failed to load Model file".format(weights_filename))