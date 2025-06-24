import numpy as np

class AUVPowerManager:
    def __init__(self, E_AUV, eta_AUV, max_charge_rate=300.0):
        """
        AUV power manager
        
        Parameters:
        -----------
        E_AUV : float
            Energy requirement for AUV per charge (Wh) - typically 1900Wh
        eta_AUV : float
            AUV charging efficiency (typically 0.85-0.95)
        max_charge_rate : float
            Maximum charging power (W) - default 300W
        """
        self.E_AUV = E_AUV  # 1900Wh for full AUV charge but depends on the AUV
        self.eta_AUV = eta_AUV
        self.max_charge_rate = max_charge_rate
        
    def calculate_charging_time(self):
        """
        Calculate time required to charge AUV at max_charge_rate
        
        Returns:
        --------
        charging_hours : float
            Hours required to fully charge AUV
        """
        energy_to_charge = self.E_AUV / self.eta_AUV
        charging_hours = energy_to_charge / self.max_charge_rate
        return charging_hours
    
    def calculate_charging_profile(self, solar_power, base_load):
        """
        Calculate AUV charging profile
        
        Parameters:
        -----------
        solar_power : float
            Average available solar power (W)
        base_load : float
            Average base system load (W)
            
        Returns:
        --------
        auv_load : float
            AUV charging power (W)
        charging_stats : dict
            Statistics about charging performance
        """
        # Use maximum charge rate (300W)
        auv_load = self.max_charge_rate
        
        charging_hours = self.calculate_charging_time()
        total_charging_time_24h = charging_hours * 2
        feasible_2_recharges = total_charging_time_24h <= 24.0
        
        stats = {
            'charging_power': auv_load,
            'charging_hours': charging_hours,
            'total_energy': self.E_AUV,
            'charging_efficiency': self.eta_AUV,
            'max_charge_rate': self.max_charge_rate,
            'energy_to_charge': self.E_AUV / self.eta_AUV,
            'total_charging_time_24h': total_charging_time_24h,
            'feasible_2_recharges': feasible_2_recharges,
            'recharges_per_24h': 2 if feasible_2_recharges else 1
        }
        
        return auv_load, stats
    
    def print_analysis(self):
        """
        Print detailed charging analysis
        """
        charging_hours = self.calculate_charging_time()
        energy_to_charge = self.E_AUV / self.eta_AUV
        total_charging_time_24h = charging_hours * 2
        
        print("\n=== AUV Charging Analysis ===")
        print(f"AUV Battery Capacity: {self.E_AUV:.0f} Wh")
        print(f"Charging Efficiency: {self.eta_AUV:.2f}")
        print(f"Energy to Charge (with losses): {energy_to_charge:.0f} Wh")
        print(f"Charge Rate: {self.max_charge_rate:.0f} W")
        print(f"Charging Time per Recharge: {charging_hours:.1f} hours")
        print(f"Total Charging Time (2 recharges): {total_charging_time_24h:.1f} hours")
        
        if total_charging_time_24h <= 24.0:
            print(f"✓ 2 recharges per 24 hours is FEASIBLE")
            print(f"  Available time for operations: {24.0 - total_charging_time_24h:.1f} hours")
        else:
            print(f"✗ 2 recharges per 24 hours is NOT FEASIBLE")
            print(f"  Would require: {total_charging_time_24h:.1f} hours")
            print(f"  Recommended: 1 recharge per 24 hours")
        
        print("===") 