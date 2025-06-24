import openmdao.api as om

from openmdao.api import Problem, Group, ExplicitComponent,ImplicitComponent, IndepVarComp, ExecComp,\
    NonlinearBlockGS, ScipyOptimizeDriver,NewtonSolver,DirectSolver,ScipyKrylov
import os
import numpy as np


class Propulsion(ExplicitComponent):
    """  
    calcualtes the power required to move PEARL



    """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Propulsion,self).__init__(**kwargs)
        self.derivative_method = derivative_method

    def setup(self):
        #self.add_input('C_D')
        self.add_input('Vs', units= "m/s", val = 0.4) #assuming it has to go against current speed 0.3m/s 0.5 cruise speed from pearl paper
        self.add_input('S_w', units = "m**2") # water surface area?
        self.add_input('rho',units= "kg/m**3",val = 1023)
        self.add_input("eta_m",val = 75, units= 'percent')
        self.add_output('P_move', units= "W") 



    def compute(self, inputs, outputs):
        
        Vs = inputs['Vs']
        Sw = inputs['S_w']/4 #should actually be the projected area. Read the https://arxiv.org/pdf/1109.0595.pdf for reason why 1/4
        C_D = 1.2 #arbitariy
        outputs['P_move']  = (0.5 * C_D * inputs['rho'] * (Vs**3)* Sw )/inputs['eta_m'] #this assumes just to move for one hour

    def setup_partials(self):
        self.declare_partials('P_move',['Vs','S_w'])

    def compute_partials(self, inputs,partials):
        partials['P_move','Vs'] = 3 * (inputs['Vs']**2)
        partials['P_move','S_w'] = 1



