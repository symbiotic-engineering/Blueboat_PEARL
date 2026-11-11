from bokeh.models.widgets import inputs
import openmdao.api as om

from openmdao.api import Problem, Group, ExplicitComponent,ImplicitComponent, IndepVarComp, ExecComp,\
    NonlinearBlockGS, ScipyOptimizeDriver,NewtonSolver,DirectSolver,ScipyKrylov
import os
import numpy as np


class Propulsion(ExplicitComponent):
    """  
    calculates the power required to move PEARL

    """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Propulsion,self).__init__(**kwargs)
        self.derivative_method = derivative_method

    def setup(self):
        #Design Variables
        self.add_input('percent_travel', val = 0.12) # Fraction of travel
        self.add_input('Vt',val=0.3,units="m/s")
        #From Geometry
        self.add_input('Surface_Area', units= "m**2", val = 25) #surface area of pearl
        #From Hydrostatics
        #From Hydrodynamics
        #From Comms
        #Parameters
        self.add_input('C_D', val = 1.2)
        self.add_input('F_t', units= "N", val = 40) # Thrust force
        self.add_input('t_op', units= "h", val = 24) #24hours
        self.add_input('rho_water',units= "kg/m**3",val = 1023)
        self.add_input("eta_m",val = 75, units= 'percent')
        #Outputs
        self.add_output('P_move', units= "W*h") 
        self.add_output('max_speed', units='m/s')



    def compute(self, inputs, outputs):
        
        Surface_Area = inputs['Surface_Area']
        C_D = inputs['C_D']
        F_t = inputs['F_t']
        rho_water = inputs['rho_water']
        percent_travel = inputs['percent_travel']
        t_op = inputs['t_op']
        eta_m = inputs['eta_m']
        Vt = inputs['Vt']


        max_speed= np.sqrt(F_t / (0.5*rho_water*C_D*Surface_Area))
        power_propulsion= 0.5*rho_water*C_D*Surface_Area*Vt**3
        P_move = (power_propulsion*percent_travel*t_op)/eta_m

        outputs['max_speed'] = max_speed
        outputs['P_move'] = P_move

    def setup_partials(self):
        self.declare_partials('P_move',['Surface_Area'])

    def compute_partials(self, inputs,partials):
        partials['P_move','Surface_Area'] = 1.5* (inputs['Surface_Area']**(0.5))



