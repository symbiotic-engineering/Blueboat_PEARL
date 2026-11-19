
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
        # Design variables
        self.add_input('Bwh', val = 0.444)
        #From Geometry
        #From Hydrostatics
        self.add_input('support_mass', val=10.0, desc="Support mass")
        self.add_input('charging_box_mass', val=2.0, desc="Charging box mass")
        self.add_input('hydro_cost', val=1.0, units='USD')
        #From Hydrodynamics
        #From Comms
        #From Propulsion
        #From Power
        self.add_input('max_watts', val = 90, desc="Max possible watts collected")
        #Parameters
        self.add_input('cost_per_kg_fg', val=50, units='USD/kg')  # Fiberglass cost
        self.add_input('BB_cost', val=4400, desc="Cost of Blueboat")
        self.add_input('Charger_cost', val=200, desc="Random Cost for Charger")
        #Outputs
        self.add_output('cost', units='USD')

        self.declare_partials(of="*",wrt="*",method='fd')

    def compute(self, inputs, outputs):
        print("=== Computing System Cost ===")
        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])


        Bwh = inputs['Bwh'][0]*(xus[4]-xls[4])+xls[4]
        
        support_mass = inputs["support_mass"]
        charging_box_mass = inputs["charging_box_mass"]
        cost_per_kg_fg = inputs["cost_per_kg_fg"]
        max_watts = inputs["max_watts"]
        BB_cost = inputs["BB_cost"] 
        Charger_cost = inputs["Charger_cost"]

        # Calculate costs
        support_cost = support_mass*cost_per_kg_fg
        charging_box_cost = charging_box_mass*cost_per_kg_fg
        battery_cost = 0.538*Bwh
        solar_panel_cost = 0.187*max_watts
        
        # Total cost
        total_cost = support_cost + charging_box_cost + battery_cost + solar_panel_cost + BB_cost + Charger_cost
        print(f"Total cost: {total_cost[0]} USD")
        outputs['cost'] = total_cost * (inputs['hydro_cost'][0]) #hydro is just to penalize bad hydrostatic design solver when it crashes. this val is usually one

