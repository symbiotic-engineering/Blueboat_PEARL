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
    - Solar panel power generation
    - Battery storage modeling
    - Cost calculations
    
    Time scales: all are 24-hour averages for a typical day in the summer months.
    """
    
    def initialize(self):
        pass
    
    def setup(self):
        
        #Design Variables
        self.add_input('ws', val = 1, desc="Solar panel width")
        self.add_input('ls', val = 1, desc="Solar panel length")
        self.add_input('Bwh', val = 0.444, desc="Battery power")
        self.add_input('E_AUV', val = 0.04, desc="Energy per AUV")
        #From Geometry
        #From Hydrostatics
        #From Hydrodynamics
        self.add_input('position_roll', units="deg", val=0.0, 
                      desc="Roll angular position rms for motion effects")
        self.add_input('position_pitch', units="deg", val=0.0,  
                      desc="Pitch angular position rms for motion effects")
        #From Comms
        self.add_input('transmission_energy', val=0.0, units="W*h",desc="Energy consumed during transmission") #THIS IS AN OUTPUT FROM ANOTHER SECTION
        self.add_input('idle_energy', val=0.0, units="W*h",desc="Energy consumed during idle time") #THIS IS AN OUTPUT FROM ANOTHER SECTION
        self.add_input('t_comms_hr', val = 0.0, desc="Communication time in hours", units='h')
        #From Propulsion
        self.add_input('P_move', val=10.0, units="W*h", desc="Total Power required for motion (for percent_travel*t_op)")
        #Parameters
        self.add_input('auv_connect_time', val = 12, desc="Hour at which AUV connects")
        self.add_input('eta_PV', val=0.95, desc="PV panel efficiency")
        self.add_input('eta_AUV', val=0.85, desc="AUV charging efficiency")
        self.add_input('P_base', val=10.0, units="W", desc="Base sensor and system load (24-hour average)")
        self.add_input('max_charge_rate', val=300.0, units="W", desc="Maximum AUV charging power (300W)")  
        self.add_input('t_op', val = 24, units="h", desc = "Operating time")
        self.add_input('starting_time', val = 0, desc = "Time at which mission starts") 
        self.add_input('solperday', val = 5627, desc = "Solar energy recieved per m^2 per day")

        # Outputs
        self.add_output('P_generated', val=0.0, units="W",
                       desc="Average power generated over 24 hours")
        self.add_output('energy_balance', val=0.0, units="W",
                       desc="Net power available after loads")
        self.add_output('max_watts', val = 90, units='W')
        self.add_output('charging_hours', val = 2, units='h')

        self.declare_partials(of="*",wrt="*",method='fd')

    def compute(self, inputs, outputs):

        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])
            
        ws = inputs['ws'][0]*(xus[2]-xls[2])+xls[2]
        ls = inputs['ls'][0]*(xus[3]-xls[3])+xls[3]
        Bwh = inputs['Bwh'][0]*(xus[4]-xls[4])+xls[4]
        E_AUV = inputs['E_AUV'][0]*(xus[5]-xls[5])+xls[5]
    


        solar_mgr = SolarPowerManager(
            eta_PV =inputs['eta_PV'][0],
            t_op = inputs['t_op'][0],
            starting_time =inputs['starting_time'][0],
            auv_connect_time =inputs['auv_connect_time'][0],
            solperday =inputs['solperday'][0]
            ) #This is a class... doesn't actually do anything
            
        auv_mgr = AUVPowerManager(
            eta_AUV=inputs['eta_AUV'][0],
            max_charge_rate=inputs['max_charge_rate'][0]  # 300W
        ) #This is also a class & doesn't actually do anything
            
        
        #Calculate 24-hour base load (not including moving or charging or transfering AUV data)
        base_load_24h = inputs['P_base'][0] #general input hotel load (10W)

        # Calculate AUV charging requirements
        auv_load, auv_stats = auv_mgr.calculate_charging_profile(E_AUV = E_AUV) 
        charging_hours = auv_stats['charging_hours']  
 
        max_watts,energy_balance, energy_solar = solar_mgr.battery_energy_balance(
            surface_area=ws*ls,
            Bwh=Bwh,
            base_load_24h=base_load_24h,
            P_move=inputs['P_move'][0],
            energy_to_charge=auv_stats['energy_to_charge'],
            charging_hours=charging_hours,
            roll_rms=inputs['position_roll'][0],
            pitch_rms=inputs['position_pitch'][0],
            transmission_energy=inputs['transmission_energy'][0],
            idle_energy=inputs['idle_energy'][0],
            t_comms_hr=inputs['t_comms_hr'][0]
        )
        
        # DETAILED DEBUGGING FOR POWER BALANCE
        print(f"\n=== Power Balance Debug ===")
        print(f"Solar Power Input: {energy_solar:.2f} W")
        print(f"Max Solar Power Input: {max_watts:.2f} W")
        print(f"Base Load 24h: {base_load_24h:.2f} W")
        print(f"AUV Load: {auv_load:.2f} W")
        print(f"Propulsion Load 24h: {inputs['P_move'][0]:.2f} W")
        print(f"Net Power after 24h: {energy_balance:.2f} W")

        if energy_balance < 0.25*Bwh: 
            print(f"⚠️  POWER DEFICIT DETECTED!")
            print(f"   Daily energy deficit: {abs(energy_balance):.2f} Wh")
            print(f"   This will require large battery storage")

    
        outputs['P_generated'] = energy_solar
        outputs['energy_balance'] = energy_balance
        outputs['max_watts'] = max_watts
        outputs['charging_hours'] = charging_hours
            