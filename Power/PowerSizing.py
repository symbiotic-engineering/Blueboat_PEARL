import warnings
warnings.filterwarnings("ignore")

import os
import sys

import openmdao.api as om
import numpy as np
from Power.solar_power import SolarPowerManager
from Power.auv_power import AUVPowerManager
from Power.energy_storage import EnergyStorageManager

class PowerSizing(om.ExplicitComponent):
    """
    Combined component for power system sizing, including:
    - Solar panel power generation from NREL data
    - Battery storage modeling
    - Cost calculations
    
    Time scales: all are 24-hour averages for a typical day in the summer months.
    """
    
    def initialize(self):
        pass
    
    def setup(self):
        # Solar panel inputs
        self.add_input('Surface_Area', val=25, units="m**2",
                      desc="Total surface area available for PV")
        self.add_input('area_param', val=0.5,
                      desc="Fraction of surface area used for PV (0-1)")
        self.add_input('panel_power_density', val=200.0, units="W/m**2",
                      desc="Panel power density - rated power per m² under STC")
        self.add_input('eta_PV', val=0.95,
                      desc="PV panel efficiency")
        self.add_input('tilt_angle', val=15.0, units="deg",
                      desc="Static tilt angle of panels")
        
        # Battery inputs
        self.add_input('eta_Batt', val=0.95,
                      desc="Battery efficiency")
        self.add_input('soc_uplimit_Batt', val=0.95,
                      desc="Battery SOC upper limit")
        self.add_input('soc_downlimit_Batt', val=0.1,
                      desc="Battery SOC lower limit")
        
        # Load inputs
        self.add_input('P_avg', val=5.0, units="W",
                      desc="Average power consumption (24-hour average)")
        self.add_input('E_AUV', val=1900.0, units="W*h",
                      desc="Energy requirement for AUV per charge (1900Wh)")
        self.add_input('eta_AUV', val=0.85,
                      desc="AUV charging efficiency")
        
        self.add_input('P_move', val=10.0, units="W",
                      desc="Power required for motion (24-hour average)")
        self.add_input('P_base', val=10.0, units="W",
                      desc="Base sensor and system load (24-hour average)")
        self.add_input('max_charge_rate', val=300.0, units="W",
                      desc="Maximum AUV charging power (300W)")
        
        # Motion inputs
        self.add_input('position_roll', units="deg", val=0.0, 
                      desc="Roll angular position rms for motion effects")
        self.add_input('position_pitch', units="deg", val=0.0,  
                      desc="Pitch angular position rms for motion effects")
        self.add_input('position_heave', units="m", val=0.0,  
                      desc="Heave angular position rms for motion effects")
        
        # Outputs
        self.add_output('P_generated', val=0.0, units="W",
                       desc="Average power generated over 24 hours")
        self.add_output('Energy_storage', val=0.0, units="W*h",
                       desc="Required energy storage capacity")
        self.add_output('power_system_cost', val=0.0,
                       desc="Total power system cost")
        self.add_output('net_power', val=0.0, units="W",
                       desc="Net power available after loads")
        
    def compute(self, inputs, outputs):
        solar_mgr = SolarPowerManager(
            surface_area=inputs['Surface_Area'][0],
            area_param=inputs['area_param'][0],
            panel_power_density=inputs['panel_power_density'][0],
            eta_PV=inputs['eta_PV'][0]
        )
        
        auv_mgr = AUVPowerManager(
            E_AUV=inputs['E_AUV'][0],  # 1900Wh
            eta_AUV=inputs['eta_AUV'][0],
            max_charge_rate=inputs['max_charge_rate'][0]  # 300W
        )
        
        storage_mgr = EnergyStorageManager(
            eta_Batt=inputs['eta_Batt'][0],
            soc_uplimit=inputs['soc_uplimit_Batt'][0],
            soc_downlimit=inputs['soc_downlimit_Batt'][0]
        )
        
        # Calculate 24-hour solar power profile
        solar_power, solar_stats = solar_mgr.get_power_profile()
        
        # Calculate average solar power over 24 hours
        solar_power_avg = np.mean(solar_power)
        
        # Apply motion effects due to roll and pitch to average solar power
        solar_power_avg = solar_mgr.apply_motion_effects(
            solar_power_avg, 
            inputs['position_roll'], 
            inputs['position_pitch']
        )
        
        # Calculate 24-hour base load
        P_move = inputs['P_move'][0] 
        P_base = inputs['P_base'][0] 
        comm_power_24h = inputs['P_avg'][0] * 4  # Convert 6-hour communicatioin cycle to 24-hour average
        base_load_24h = comm_power_24h + P_move + P_base
        
        # Calculate AUV charging requirements
        auv_load, auv_stats = auv_mgr.calculate_charging_profile(
            solar_power=solar_power_avg,
            base_load=base_load_24h
        )
        
        # Calculate average AUV load over 24 hours
        # AUV charging time is now calculated based on charge rate
        charging_hours = auv_stats['charging_hours']
        recharges_per_24h = auv_stats['recharges_per_24h']
        total_charging_time_24h = charging_hours * recharges_per_24h
        
        # Calculate 24-hour average AUV power
        auv_load_24h_avg = auv_load * total_charging_time_24h
        
        # Calculate total average load over 24 hours
        total_load_24h_avg = base_load_24h + auv_load_24h_avg
        
        # Calculate net power over 24 hours
        net_power_24h = solar_power_avg - total_load_24h_avg
        
        # Add detailed debugging for power balance
        print(f"\n=== Power Balance Debug ===")
        print(f"Solar Power Average: {solar_power_avg:.2f} W")
        print(f"Base Load 24h: {base_load_24h:.2f} W")
        print(f"AUV Load 24h Average: {auv_load_24h_avg:.2f} W")
        print(f"Total Load 24h Average: {total_load_24h_avg:.2f} W")
        print(f"Net Power 24h: {net_power_24h:.2f} W")
        
        if net_power_24h < 0:
            print(f"⚠️  POWER DEFICIT DETECTED!")
            print(f"   Daily energy deficit: {abs(net_power_24h):.2f} Wh")
            print(f"   This will require large battery storage")
        
        # Calculate required storage using 24-hour average net power
        required_storage, storage_stats = storage_mgr.calculate_storage_requirements(net_power_24h)
        
        # Add bounds checking and relaxation for energy storage
        if required_storage < 0:
            print("Warning: Negative required storage, using minimum value")
            required_storage = 100.0  # Minimum storage capacity
        elif required_storage > 10000:  # Unreasonably large storage
            print(f"Warning: Required storage too large ({required_storage:.1f} Wh), capping at 10000 Wh")
            required_storage = 10000.0
        
        costs = storage_mgr.calculate_costs(solar_stats['nominal_capacity'], required_storage)
        
        outputs['P_generated'] = solar_power_avg
        outputs['Energy_storage'] = required_storage
        outputs['power_system_cost'] = costs['total_cost']
        outputs['net_power'] = net_power_24h
        
        # Print analysis summary
        print("\n=== Power System Analysis ===")
        print(f"Solar Generation (24-hour average):")
        print(f"- Available Area: {solar_mgr.surface_area:.2f} m²")
        print(f"- Usable Area: {solar_mgr.available_area:.2f} m²")
        print(f"- Panel Power Density: {solar_mgr.panel_power_density:.1f} W/m²")
        print(f"- Nominal Capacity (STC): {solar_stats['nominal_capacity']:.2f} W")
        print(f"- Daytime Power: {solar_stats['daytime_power']:.2f} W")
        print(f"- 24h Average Generation: {solar_stats['average_power']:.2f} W")

        
        print(f"\nAUV Charging:")
        print(f"- Energy per Charge: {auv_stats['total_energy']:.1f} Wh")
        print(f"- Charging Hours per Recharge: {auv_stats['charging_hours']:.2f}")
        print(f"- Charging Power: {auv_stats['charging_power']:.1f} W")
        print(f"- Recharges per 24h: {auv_stats['recharges_per_24h']}")
        print(f"- Total Charging Time: {auv_stats['total_charging_time_24h']:.2f} hours")
        print(f"- 24h Average Power: {auv_load_24h_avg:.1f} W")
        print(f"- Charging Efficiency: {auv_stats['charging_efficiency']:.2f}")
        
        if auv_stats['feasible_2_recharges']:
            print(f"- ✓ 2 recharges per 24h is FEASIBLE")
        else:
            print(f"- ✗ 2 recharges per 24h is NOT FEASIBLE")
        
        print(f"\nBase Load (24-hour average):")
        print(f"- Average Power 24h: {comm_power_24h:.3f} W")
        print(f"- Motion Power: {P_move:.3f} W")
        print(f"- System Power: {P_base:.3f} W")
        print(f"- Total Base Load: {base_load_24h:.3f} W")
        
        print(f"\nPower Balance:")
        print(f"- Solar Generation: {solar_power_avg:.2f} W")
        print(f"- Total Load: {total_load_24h_avg:.2f} W")
        print(f"- Net Power: {net_power_24h:.2f} W")
        
        print(f"\nEnergy Storage:")
        print(f"- Required Capacity: {required_storage:.2f} Wh")
        print(f"- Energy Deficit: {storage_stats['energy_deficit']:.1f} Wh")
        print(f"- Usable Fraction: {storage_stats['usable_fraction']:.2f}")
        
        print(f"\nPower System Cost:")
        print(f"- Solar Panels: ${costs['panel_cost']:.2f}")
        print(f"- Battery: ${costs['battery_cost']:.2f}")
        print(f"- Total: ${costs['total_cost']:.2f}")
        print("===")
        