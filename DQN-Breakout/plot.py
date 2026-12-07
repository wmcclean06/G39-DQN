import matplotlib.pyplot as plt
import os
from datetime import datetime

class LivePlot():
    def __init__(self):
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlabel('Epochs x 10')
        self.ax.set_ylabel('Returns')
        self.ax.set_title('Returns over Epochs')

        self.data = None
        self.eps_data = None
        self.epochs = 0

    def update_plot(self, stats):
        #The agent writes 'AvgReturns' and 'EpsilonCheckpoint'; the old code read
        #'Epsilons' (KeyError) and there was no guard, so the first call could crash.
        self.data = stats.get('AvgReturns', [])
        self.eps_data = stats.get('EpsilonCheckpoint', [])

        self.epochs = len(self.data)
        if self.epochs == 0:
            return  # nothing to plot yet (e.g. called before the first checkpoint)

        self.ax.clear()
        self.ax.set_xlim(0, self.epochs)

        self.ax.plot(self.data, 'b-', label='Returns')
        self.ax.plot(self.eps_data, 'r-', label='Epsilon')
        self.ax.legend(loc='upper left')

        #Ensure the plots directory exists (exist_ok so a second call doesn't raise).
        os.makedirs('plots', exist_ok=True)

        current_date =  datetime.now().strftime('%Y%m%d-%H%M%S')

        self.fig.savefig(f'plots/{current_date}.png')