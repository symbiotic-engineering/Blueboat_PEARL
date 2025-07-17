import openmdao.api as om
from Geometry.geom_utils import *
import sys
from openmdao.api import Problem, Group, ExplicitComponent,ImplicitComponent, IndepVarComp, ExecComp,\
    NonlinearBlockGS, ScipyOptimizeDriver,NewtonSolver,DirectSolver,ScipyKrylov
import os
import numpy as np
from types import FunctionType
from capytaine.meshes.meshes import Mesh
from pprint import pprint
from PEARLMDA import *
from omxdsm import write_xdsm

#check if the scaler of dv and constraint and objective are on the same scale..scaling report

if __name__ == '__main__':
    prob = Problem()
    model = prob.model = MDA()
    
    # Design variables as scaling factors relative to base dimensions
    prob.model.add_design_var('float_radius', lower=1.0, upper=2.5)  
    prob.model.add_design_var('disk_thickness', lower=0.2, upper=2.5)  
    prob.model.add_design_var('support_length', lower=0.2, upper=2.5)  
    prob.model.add_design_var('support_radius', lower=0.1, upper=2.5)   
    prob.model.add_design_var('plate_radius', lower=0.5, upper=2.0)     
    prob.model.add_design_var('Vs', lower=0.1, upper=0.6, units='m/s')
    prob.model.add_design_var('data_per_AUV', lower=0.5e9, upper=3e9, units='byte')
    

    # constraints with reference values for better scaling
    prob.model.add_constraint('Mlink', lower=0.0) 
    prob.model.add_constraint('GM_t', lower=0.0)  # Reference at unity for stability metrics
    prob.model.add_constraint('GM', lower=0.0)
    prob.model.add_constraint('slam_constraint', upper=1.0)
    

    # Update objective to include power system cost
    prob.model.add_objective('cost', ref=100.0)  # Reference at 1k cost units
    prob.driver = om.ScipyOptimizeDriver(optimizer='SLSQP')
    prob.driver.options['maxiter'] = 20
    
   
    prob.model.approx_totals(method='fd', step=1e-4, form='central', step_calc='rel')

    # sqlite file to record the intermediate calculations 
    r = om.SqliteRecorder("pearl_computations_new.sql") 
    prob.add_recorder(r)
    prob.driver.add_recorder(r)
    prob.driver.recording_options["includes"] = ["*"]
    prob.driver.recording_options['record_objectives'] = True
    prob.driver.recording_options['record_constraints'] = True
    prob.driver.recording_options['record_desvars'] = True
    prob.set_solver_print(level=2)
    prob.setup(check=True)
    
    # Set initial values centered in feasible ranges
    prob.set_val('float_radius', 3.0)    
    prob.set_val('disk_thickness', 2.0)   
    prob.set_val('support_length', 4.0)   
    prob.set_val('support_radius', 2.0)  
    prob.set_val('plate_radius', 1.0)   
    prob.set_val('Vs', 0.4)             
    prob.set_val('data_per_AUV', 2.0e9)  
    

    prob.run_driver() #comment for xdsm view / uncomment to actually run
    #write_xdsm(prob, filename='pearl',out_format='pdf')
    #prob.run_model()
    prob.record("final_state")
    