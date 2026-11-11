import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

class EnergyStorageManager:
    def __init__(self, eta_Batt, soc_uplimit, soc_downlimit):
        """
        Energy storage manager
        
        Parameters:
        -----------
        eta_Batt : float
            Battery charging/discharging efficiency
        soc_uplimit : float
            Upper SOC limit 
        soc_downlimit : float
            Lower SOC limit 
        """
        self.eta_Batt = eta_Batt
        self.soc_uplimit = soc_uplimit
        self.soc_downlimit = soc_downlimit
        
    def calculate_storage_requirements(self, net_power):
        """
        Storage calculation based on daily energy deficit.
        
        Parameters:
        -----------
        net_power : float
            Net power over 24 hours (W) - positive = surplus, negative = deficit
            
        Returns:
        --------
        required_storage : float
            Required storage capacity (Wh)
        storage_stats : dict
            Storage statistics
        """
        #  daily energy (Wh)
        daily_energy = net_power
        
        #I THINK THIS CAN GO IN CONSTRAINTS!!!!!
        # If net_power is negative, we have a deficit that needs storage
        if daily_energy < 0:
            # Energy deficit that needs to be stored (accounting for efficiency)
            energy_deficit = abs(daily_energy) / self.eta_Batt
            
            # Required storage capacity (with SOC limits)
            usable_fraction = self.soc_uplimit - self.soc_downlimit
            required_storage = energy_deficit / usable_fraction
            
            # Add 5% safety margin 
            required_storage *= 1.05
            
        else:
            # Net surplus - minimal storage needed for system stability
            required_storage = 100.0  # 100 Wh minimum for system stability
            print(f"Net surplus - using minimum storage: {required_storage:.2f} Wh")
        
        storage_stats = {
            'required_storage': required_storage,
            'daily_energy': daily_energy,
            'energy_deficit': abs(daily_energy) if daily_energy < 0 else 0.0,
            'usable_fraction': self.soc_uplimit - self.soc_downlimit
        }
        
        return required_storage, storage_stats
    
    
    def calculate_costs(self, nominal_capacity, required_storage):
        """
        Simplified cost calculation
        
        Parameters:
        -----------
        nominal_capacity : float
            Solar array nominal capacity (W)
        required_storage : float
            Required storage capacity (Wh)
            
        Returns:
        --------
        costs : dict
            Cost breakdown
        """
        # Solar panel cost: $0.50/W for premium marine panels
        panel_cost = 0.50 * nominal_capacity
        
        # Battery cost: $0.20/Wh of total capacity
        battery_cost = 0.20 * required_storage
        
        total_cost = panel_cost + battery_cost
        
        return {
            'panel_cost': panel_cost,
            'battery_cost': battery_cost,
            'total_cost': total_cost
        }
    
    def plot_storage_profile(self, soc, energy_stored, required_storage, save_path=None):
        """
        Plot storage state and energy profile
        
        Parameters:
        -----------
        soc : array
            State of charge over time
        energy_stored : array
            Energy stored over time
        required_storage : float
            Required storage capacity
        save_path : str, optional
            Path to save the plot
        """
        time = np.arange(len(soc))
        
        plt.figure(figsize=(15, 10))
        
        # Plot 1: State of Charge
        plt.subplot(2, 1, 1)
        plt.plot(time, soc * 100, 'b-', label='State of Charge', linewidth=2)
        plt.axhline(y=self.soc_uplimit * 100, color='r', linestyle='--',
                   label=f'Upper Limit ({self.soc_uplimit*100:.0f}%)')
        plt.axhline(y=self.soc_downlimit * 100, color='r', linestyle='--',
                   label=f'Lower Limit ({self.soc_downlimit*100:.0f}%)')
        
        plt.grid(True)
        plt.xlabel('Time (hours)')
        plt.ylabel('State of Charge (%)')
        plt.title('Battery State of Charge Profile')
        plt.legend()
        
        # Plot 2: Energy Storage
        plt.subplot(2, 1, 2)
        plt.plot(time, energy_stored, 'g-', label='Energy Stored', linewidth=2)
        plt.axhline(y=required_storage, color='r', linestyle='--',
                   label=f'Required Capacity ({required_storage:.1f} Wh)')
        
        plt.grid(True)
        plt.xlabel('Time (hours)')
        plt.ylabel('Energy (Wh)')
        plt.title('Energy Storage Profile')
        plt.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.close()
        
    def plot_storage_statistics(self, net_power, required_storage, save_path=None):
        """
        Plot storage statistics, including net power, energy profile, and SOC.
        If net_power is a scalar (average), it is converted to a constant array over a single cycle (e.g., 24 hours) for plotting.
        """
        if np.isscalar(net_power):
            cycle_hours = 24
            net_power = np.full(cycle_hours, net_power)
        time = np.arange(len(net_power))
        hourly_energy = np.zeros_like(net_power)
        for i in range(len(net_power)):
            if net_power[i] > 0:
                hourly_energy[i] = net_power[i] * self.eta_Batt
            else:
                hourly_energy[i] = net_power[i] / self.eta_Batt
        energy_profile = np.cumsum(hourly_energy)
        soc = (energy_profile - np.min(energy_profile)) / required_storage * 100
        plt.figure(figsize=(15, 10))
        plt.subplot(3, 1, 1)
        plt.plot(time, net_power, 'b-', label='Net Power', linewidth=2)
        plt.grid(True)
        plt.xlabel('Time (hours)')
        plt.ylabel('Power (W)')
        plt.title('Net Power Profile')
        plt.legend()
        plt.subplot(3, 1, 2)
        plt.plot(time, energy_profile, 'g-', label='Energy Profile', linewidth=2)
        plt.grid(True)
        plt.xlabel('Time (hours)')
        plt.ylabel('Energy (Wh)')
        plt.title('Energy Profile')
        plt.legend()
        plt.subplot(3, 1, 3)
        plt.plot(time, soc, 'r-', label='State of Charge', linewidth=2)
        plt.grid(True)
        plt.xlabel('Time (hours)')
        plt.ylabel('SOC (%)')
        plt.title('State of Charge Profile')
        plt.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        plt.close()
        
    def plot_storage_summary(self, soc, energy_stored, net_power, required_storage, stats, save_dir=None):
        """
        Create comprehensive storage analysis plots
        
        Parameters:
        -----------
        soc : array
            State of charge over time
        energy_stored : array
            Energy stored over time
        net_power : array
            Net power profile
        required_storage : float
            Required storage capacity
        stats : dict
            Storage statistics
        save_dir : str, optional
            Directory to save plots
        """
        if save_dir:
            import os
            profile_path = os.path.join(save_dir, 'storage_profile.pdf')
            stats_path = os.path.join(save_dir, 'storage_statistics.pdf')
        else:
            profile_path = None
            stats_path = None
            
        self.plot_storage_profile(soc, energy_stored, required_storage, profile_path)
        self.plot_storage_statistics(net_power, required_storage, stats_path) 