import numpy as np
from Power.SOC_utils import get_data
import matplotlib.pyplot as plt
import warnings

class SolarPowerManager:
    def __init__(self, surface_area, area_param, panel_power_density, eta_PV):
        """
        Initialize solar power manager
        
        Parameters:
        -----------
        surface_area : float
            Total surface area available (m²)
        area_param : float
            Fraction of surface area usable for PV
        panel_power_density : float
            Panel power density under STC (W/m²)
        eta_PV : float
            PV panel efficiency
        """
        self.surface_area = surface_area
        self.area_param = area_param
        self.panel_power_density = panel_power_density
        self.eta_PV = eta_PV
        
        self.available_area = surface_area * area_param
        self.array_power = self.available_area * panel_power_density
        self.nominal_capacity = self.array_power * eta_PV
        
    def Rx(self, psi):
        return np.array([
            [1, 0, 0],
            [0, np.cos(psi), -np.sin(psi)],
            [0, np.sin(psi), np.cos(psi)]
        ])

    def Ry(self, chi):
        """
        Pitch rotation matrix (about Y-axis) by angle chi (radians)
        """
        return np.array([
            [np.cos(chi), 0, np.sin(chi)],
            [0, 1, 0],
            [-np.sin(chi), 0, np.cos(chi)]
        ])

    def get_power_profile(self, time_window=(3624, 5832)):  # Changed to summer months (June-August)
        """
        Calculate solar power generation profile using PVWatts data
        Summer months: June (hour 3624) to August (hour 5832)
        
        Parameters:
        -----------
        time_window : tuple
            Start and end indices for PVWatts data window (default: summer months)
        
        Returns:
        --------
        solar_power : array
            Generated power over time (W)
        generation_stats : dict
            Statistics about power generation
        """
        # Get PVWatts reference data
        pv_data = get_data("Power/pvwatts_hourly.csv")
        irradiance = pv_data[:, 3] + pv_data[:, 4]  # Beam + diffuse irradiance
        irradiance = irradiance[time_window[0]:time_window[1]]
        
        # Calculate daytime and nighttime hours
        daytime_hours = np.sum(irradiance > 0)
        total_hours = len(irradiance)
        nighttime_hours = total_hours - daytime_hours
        
        # Calculate average daytime irradiance
        irradiance_day = irradiance[irradiance > 0]
        avg_daytime_irradiance = np.mean(irradiance_day)
        
       
        print(f"Average summer daytime irradiance: {avg_daytime_irradiance:.1f} W/m^2")

        # Calculate nominal capacity using panel power density (STC)
        nominal_capacity_stc = self.available_area * self.panel_power_density * self.eta_PV
        
        # Calculate actual power during daytime (accounting for real irradiance vs STC)
        # STC is 1000 W/m², so we scale by actual irradiance
        daytime_power = nominal_capacity_stc * (avg_daytime_irradiance / 1000.0)
        
        # Calculate 24-hour average power
        # Power = (daytime_power * daytime_hours + 0 * nighttime_hours) / total_hours
        avg_24h_power = (daytime_power * daytime_hours) / total_hours
        
        # Create power profile (for compatibility, but we only use the average)
        solar_power = np.full(total_hours, avg_24h_power)

        stats = {
            'average_power': avg_24h_power,
            'daytime_power': daytime_power,
            'capacity_factor': avg_24h_power / nominal_capacity_stc,
            'nominal_capacity': nominal_capacity_stc,
            'daytime_hours': daytime_hours,
            'nighttime_hours': nighttime_hours,
            'analysis_period': 'Summer Days'
        }

        return solar_power, stats
    
    def compute_effective_cos(self, roll_vals, pitch_vals, degrees=True):
        if degrees:
            roll_vals = np.deg2rad(roll_vals)
            pitch_vals = np.deg2rad(pitch_vals)
        Roll, Pitch = np.meshgrid(roll_vals, pitch_vals)
        n0 = np.array([0, 0, 1])
        effective_cos = np.zeros_like(Roll)
        for i in range(Roll.shape[0]):
            for j in range(Roll.shape[1]):
                psi = Roll[i, j]
                chi = Pitch[i, j]
                n_panel = self.Ry(chi) @ self.Rx(psi) @ n0
                effective_cos[i, j] = n_panel[2]
        return np.clip(effective_cos, 0, 1)

    def apply_motion_effects(self, solar_power, roll_rms, pitch_rms):
        effective_cos = self.compute_effective_cos([roll_rms], [pitch_rms])
        power_factor = np.mean(effective_cos)
        self.adjusted_power = power =  solar_power * power_factor
        print(f"Adjusted power factor: {power_factor:.3f}")
        return power

    def plot_power_motion(self, roll_range=np.linspace(0, 20, 50), pitch_range=np.linspace(0, 20, 50)):
        power_factor = self.compute_effective_cos(roll_range, pitch_range)
        power_output = self.nominal_capacity * power_factor
        plt.figure(figsize=(8, 6))
        cp = plt.contourf(roll_range, pitch_range, power_output, levels=30, cmap='viridis')
        plt.colorbar(cp, label='Solar Power Output (W)')
        plt.xlabel('Roll (deg)')
        plt.ylabel('Pitch (deg)')
        plt.title('Solar Power Output vs. Platform Roll and Pitch')
        plt.tight_layout()
        plt.savefig('Plots/solar_power_with_motion.png')
        plt.close()
        
   
       