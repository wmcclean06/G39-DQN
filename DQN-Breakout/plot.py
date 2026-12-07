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
        self.data = stats['AvgReturns']
        self.eps_data = stats['Epsilons']

        self.epochs = len(self.data)

        self.ax.clear()
        self.ax.set_xlim(0, self.epochs)

        self.ax.plot(self.data, 'b-', label='Returns')
        self.ax.plot(self.eps_data, 'r-', label='Epsilons')
        self.ax.legend(loc='upper left')

        #Ensure the lots directory exists
        if not os.path.exists('plots'):
            os.makedirs('plots')

        current_date =  datetime.now().strftime('%Y%m%d-%H%M%S')

        self.fig.savefig(f'plots/{current_date}.png')