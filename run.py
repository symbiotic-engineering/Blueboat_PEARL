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
    prob.model.add_constraint('uptime', lower=0.9, ref=1.0)  # Reference at 100% uptime
    prob.model.add_constraint('t_comms', upper=6, ref=6.0)  # Reference at max allowed time
    prob.model.add_constraint('data_transferred', lower=0.5e9, ref=1e9)  # Reference at 1GB
    prob.model.add_constraint('GM_t', lower=0.1, ref=1.0)  # Reference at unity for stability metrics
    prob.model.add_constraint('GM', lower=0.1, ref=1.0)
    prob.model.add_constraint('slam_constraint', upper=0.0, ref=1.0)
    
    #  power system constraints 
    prob.model.add_constraint('P_generated', lower=0.0, ref=100.0) 
    prob.model.add_constraint('Energy_storage', lower=0.0, ref=1000.0) 
    
    # Update objective to include power system cost
    prob.model.add_objective('cost', ref=10000.0)  # Reference at 10k cost units
    
    # Setup SimpleGADriver for better design space exploration
    prob.driver = om.SimpleGADriver()
    prob.driver.options['max_gen'] = 10
    prob.driver.options['pop_size'] = 50  # Larger population for better exploration
    prob.driver.options['Pc'] = 0.9       # High crossover probability
    prob.driver.options['Pm'] = 0.1       # Reasonable mutation rate
    prob.driver.options['elitism'] = True
    prob.driver.options['penalty_parameter'] = 10.0  # Reduced from 30 to allow more exploration
    prob.driver.options['penalty_exponent'] = 1
    prob.driver.options['procs_per_model'] = 10
    prob.driver.options['run_parallel'] = True
    
    # Define bits for discrete variables
    prob.driver.options['bits'] = {
        'float_radius': 6,
        'disk_thickness': 6,
        'support_length': 6,
        'support_radius': 6,
        'plate_radius': 6,
        'Vs': 6,
        'data_per_AUV': 6
    }
    
    # sqlite file to record the intermediate calculations 
    r = om.SqliteRecorder("pearl_computations_new.sql") 
    prob.add_recorder(r)
    prob.driver.add_recorder(r)
    # Attach recorder to a subsystem
    model.add_recorder(r)
    model.nonlinear_solver.add_recorder(r)
    prob.driver.recording_options["includes"] = ["*"]
    prob.driver.recording_options['record_objectives'] = True
    prob.driver.recording_options['record_constraints'] = True
    prob.driver.recording_options['record_desvars'] = True
    prob.driver.recording_options['record_inputs'] = True
    prob.driver.recording_options['record_outputs'] = True
    prob.set_solver_print(level=2)
    prob.setup(check=True)
    
    # Set initial values centered in feasible ranges
    prob.set_val('float_radius', 1.75)    
    prob.set_val('disk_thickness', 1.35)  
    prob.set_val('support_length', 1.35)   
    prob.set_val('support_radius', 1.3)    
    prob.set_val('plate_radius', 1.25)    
    prob.set_val('Vs', 0.35)              
    prob.set_val('data_per_AUV', 1.75e9)  
    
    #prob.run_driver() #comment for xdsm view / uncomment to actually run
    #write_xdsm(prob, filename='pearl',out_format='pdf')
    prob.run_model()
    prob.record("final_state")
    