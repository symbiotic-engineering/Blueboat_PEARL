
from openmdao.api import ExplicitComponent
import numpy as np
from BASEPEARL import *  # Import base dimensions

class SystemCost(ExplicitComponent):
    """
    Calculates the total system cost based on dimensions and materials.
    Uses scaling factors relative to base dimensions.
    """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(SystemCost,self).__init__(**kwargs)
        self.derivative_method = derivative_method

    def setup(self):
        # Design variables as scaling factors (dimensionless)
      
        
        #material properties
        self.add_input('rho_fiber_glass', val=700, units='kg/m**3')
        self.add_input('rho_steel', val=2700, units="kg/m**3")
        self.add_input('wall_thickness', val=0.01, units='m')
        self.add_input('plate_thickness', val=0.02, units='m')
        self.add_input('top_mass', val=10.0, desc="Top mass")
        self.add_input('support_mass', val=10.0, desc="Support mass")
        self.add_input('damping_plate_mass', val=10.0, desc="Damping plate mass")
        self.add_input('data_transferred', val=1.0e9, units='byte')
        
        # Cost parameters
        self.add_input('cost_per_kg_fg', val=50, units='USD/kg')  # Fiberglass cost
        self.add_input('cost_per_kg_steel', val=30, units='USD/kg')  # Steel cost
        #to penalize hydrostatics cost
        self.add_input('hydro_cost', val=1.0, units='USD')

        #power system cost
        self.add_input('power_system_cost', val=100,units='USD')
    
        self.add_output('cost', units='USD')

    def compute(self, inputs, outputs):
        print("=== Computing System Cost ===")
        
        # Calculate masses
        float_mass =  inputs['top_mass'] 
        support_mass = inputs['support_mass']
        plate_mass = inputs['damping_plate_mass']
        
        # Calculate costs
        float_cost = float_mass * inputs['cost_per_kg_fg']
        support_cost = support_mass * inputs['cost_per_kg_fg']
        plate_cost = plate_mass * inputs['cost_per_kg_steel']
        
        # Total cost
        total_cost = float_cost + support_cost + plate_cost + inputs['power_system_cost']
        print(f"Total cost: {total_cost[0]} USD , TRANSFERRED {inputs['data_transferred']/1e6} MB")
        outputs['cost'] = total_cost * (inputs['hydro_cost'][0]) #hydro is just to penalize bad hydrostatic design solver when it crashes. this val is usually one

