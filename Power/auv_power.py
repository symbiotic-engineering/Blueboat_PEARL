import numpy as np

class AUVPowerManager:
    def __init__(self, eta_AUV, max_charge_rate):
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
        #self.E_AUV = E_AUV  # 1900Wh for full AUV charge but depends on the AUV
        self.eta_AUV = eta_AUV
        self.max_charge_rate = max_charge_rate
        
    def calculate_charging_time(self, E_AUV):
        """
        Calculate time required to charge AUV at max_charge_rate
        
        Returns:
        --------
        charging_hours : float
            Hours required to fully charge AUV
        """
        energy_to_charge = E_AUV / self.eta_AUV
        charging_hours = energy_to_charge / self.max_charge_rate
        return energy_to_charge, charging_hours
    
    def calculate_charging_profile(self, E_AUV):
        """
        Calculate AUV charging profile
        
        Parameters:
        -----------
            energy_per_auv : float
                Energy requirement for each AUV (Wh)

        Returns:
        --------
        auv_load : float
            AUV charging power (W)
        charging_stats : dict
            Statistics about charging performance
        """
        # Use maximum charge rate (300W)
        auv_load = self.max_charge_rate
        energy_to_charge, charging_hours = self.calculate_charging_time(E_AUV)
        
        stats = {
            'charging_hours': charging_hours,
            'charging_efficiency': self.eta_AUV,
            'max_charge_rate': auv_load,
            'energy_to_charge': energy_to_charge
        }
        
        return auv_load, stats
    
    def print_analysis(self,E_AUV):
        """
        Print detailed charging analysis
        """
        energy_to_charge, charging_hours = self.calculate_charging_time(E_AUV)
        
        print("\n=== AUV Charging Analysis ===")
        print(f"AUV Battery Capacity: {E_AUV:.0f} Wh")
        print(f"Charging Efficiency: {self.eta_AUV:.2f}")
        print(f"Energy to Charge (with losses): {energy_to_charge:.0f} Wh")
        print(f"Charge Rate: {self.max_charge_rate:.0f} W")
        print(f"Charging Time per Recharge: {charging_hours:.1f} hours")