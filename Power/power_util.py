# from numba import njit
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd




def cumsum_with_limits_nb(values, uplimit):
    n = len(values)
    res = np.empty(n)
    sum_val = 0
    for i in range(n):
        x = values[i] + sum_val
        if (x <= uplimit):
            res[i] = x
            sum_val = x
        else:
            res[i] = uplimit
    sum_val = uplimit
    return res




class ES:
    def __init__(self, eta, battery_size, P_diff, soc_uplimit, soc_downlimit):
        self.eta = eta
        self.battery_size = battery_size
        self.P_diff = P_diff
        self.soc_uplimit = soc_uplimit
        self.soc_downlimit = soc_downlimit
        self.size = self.size_required  # Initialize with required size
        
    @property 
    def P_stored_hour(self):
        P_stored_hour = np.zeros(len(self.P_diff))
        for i in range(len(self.P_diff)):
            if self.P_diff[i]>0:
                P_stored_hour[i] = self.P_diff[i] * self.eta
            else:
                P_stored_hour[i] = self.P_diff[i] / self.eta
        P_stored_hour[0] += self.size # assuming the battery is fully charged at the start time
        return P_stored_hour

    @property 
    def P_stored_cum(self):
        P_stored_cum = cumsum_with_limits_nb(self.P_stored_hour, self.size * self.soc_uplimit)
        return P_stored_cum

    @property
    def size_required(self):
        self.size = self.battery_size
        temp_stored = np.cumsum(self.P_stored_hour)
        energy_range = np.max(temp_stored) - np.min(temp_stored)
        # Size required should accommodate the full range within SOC limits
        size_required = energy_range / (self.soc_uplimit - self.soc_downlimit)
        return size_required

    @property
    def soc(self):
        # Calculate required battery size based on most negative energy value
        required_size = abs(np.min(self.P_stored_cum))
        shifted_energy = self.P_stored_cum + required_size
        soc = (shifted_energy / required_size) * 100
        return np.clip(soc, 0, 100) 

    def plot_es(self):
        self.size = self.battery_size
        time = np.arange(len(self.P_stored_cum))
        plt.figure(figsize=(10, 6))
        plt.plot(time, self.P_stored_cum, label='Energy Storage')
        
        # Plot capacity limits
        plt.axhline(y=self.size * self.soc_uplimit, color='r', linestyle='-', label='Max Capacity')
        plt.axhline(y=self.size * self.soc_downlimit, color='r', linestyle='--', label='Min Capacity')
        
        plt.ylabel('Energy Storage [Wh]')
        plt.xlabel('Time [h]')
        plt.title('Energy Storage Profile')
        plt.legend()
        plt.grid(True)
        plt.savefig("Plots/Energy_storage.pdf")
        plt.close()

    def plot_soc(self):
        self.size = self.battery_size
        time = np.arange(len(self.soc))
        plt.figure(figsize=(10, 6))
        plt.plot(time, self.soc, label='State of Charge')
        
        # Plot SOC limits
        plt.axhline(y=self.soc_uplimit * 100, color='r', linestyle='-', label='Max SOC')
        plt.axhline(y=self.soc_downlimit * 100, color='r', linestyle='--', label='Min SOC')
        
        plt.ylabel('SOC [%]')
        plt.xlabel('Time [h]')
        plt.title('State of Charge Profile')
        plt.legend()
        plt.grid(True)
        plt.savefig("Plots/SOC.pdf")
        plt.close()