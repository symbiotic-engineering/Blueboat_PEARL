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

    model.set_input_defaults('support_length', val=0.78, units='m')     
    model.set_input_defaults('data_per_AUV', val= 2.0e9)  
    model.set_input_defaults('ws', val=0.93, units='m')
    model.set_input_defaults('ls', val=1.20, units='m')
    model.set_input_defaults('Bwh',val=850, units='W*h')
    model.set_input_defaults('E_AUV',val=250, units="W*h")
    model.set_input_defaults('Vt', val=0.3, units="m/s")
    model.set_input_defaults('percent_travel', val=0.12)
    
    # Design variables as scaling factors relative to base dimensions
    prob.model.add_design_var('support_length', lower=0.56, upper=0.8)
    prob.model.add_design_var('data_per_AUV', lower=0.5e9, upper=3e9, units='byte')
    prob.model.add_design_var('ws', lower=0.1, upper=1.2) #0.93  # Width scaling factor
    prob.model.add_design_var('ls', lower=0.1, upper=1.4) #1.2
    prob.model.add_design_var('Bwh', lower = 150, upper = 1500)#Battery Wh
    prob.model.add_design_var('E_AUV', lower=250, upper=1500)#Energy per AUV
    prob.model.add_design_var('Vt', lower=0.1, upper=0.6, units='m/s')
    prob.model.add_design_var('percent_travel', lower=0.01, upper=1.0)
    

    #Constraints
    prob.model.add_constraint('massCon', upper=0.0)  # Mass constraint
    prob.model.add_constraint('GMtCon', lower=0.0)  # GM constraint
    prob.model.add_constraint('GMlCon', lower=0.0)
    prob.model.add_constraint('net_power_marginCon', lower=0.0)  # Power margin constraint
    prob.model.add_constraint('link_margin_dB', lower=0.0)  # Communication constraint
    prob.model.add_constraint('propulsion_con', lower = 0.0)
    prob.model.add_constraint('propulsion_con2', upper = 0.0)
    prob.model.add_constraint('slam_constraint', upper=1.5)  # Slamming constraint 

    # Update objective to include power system cost
    prob.model.add_objective('cost', ref=1000.0)  # Reference at 1k cost units
    prob.driver = om.ScipyOptimizeDriver(optimizer='SLSQP')
    prob.driver.options['maxiter'] = 30
    
    prob.model.approx_totals(method='fd', step=1e-4, form='central', step_calc='rel')

    # sqlite file to record the intermediate calculations 
    r = om.SqliteRecorder("pearl_computations_no_opt.sql") 
    prob.add_recorder(r)
    prob.driver.add_recorder(r)
    prob.driver.recording_options["includes"] = ["*"]
    prob.driver.recording_options['record_objectives'] = True
    prob.driver.recording_options['record_constraints'] = True
    prob.driver.recording_options['record_desvars'] = True
    prob.set_solver_print(level=2)
    prob.setup(check=True)



    #print("\n--- SOLVER CONFIGURATION ---")
    #print("Nonlinear solver:", prob.model.nonlinear_solver)
    #print("Linear solver:", prob.model.linear_solver)
    #print("Assembled Jacobian:",prob.model.options['assembled_jac_type'])

    # Set initial values centered in feasible ranges
    prob.set_val('support_length', 0.7)     
    prob.set_val('data_per_AUV', 2.0e9)  
    prob.set_val('ws', 1.2)
    prob.set_val('ls', 1.40)
    prob.set_val('Bwh', 750)
    prob.set_val('E_AUV',300)
    prob.set_val('Vt', 0.1)
    prob.set_val('percent_travel', 0.12)





    prob.run_model() #comment for xdsm view / uncomment to actually run
    #write_xdsm(prob, filename='pearl',out_format='pdf')
    #prob.run_model()

    print("\n========== OPTIMIZED DESIGN VARIABLES ==========")

    design_vars = [
        'support_length',
        'data_per_AUV',
        'ws',
        'ls',
        'Bwh',
        'E_AUV',
        'Vt',
        'percent_travel']

    for dv in design_vars:
        print(f"{dv}: {prob.get_val(dv)}")

    print("================================================")

    print("\n========== OBJECTIVE ==========")
    print(prob.get_val('cost'))

    print("\n========== CONSTRAINTS ==========")

    constraints = [
        'massCon',
        'GMtCon',
        'GMlCon',
        'net_power_marginCon',
        'link_margin_dB',
        'propulsion_con',
        'propulsion_con2',
        'slam_constraint']

    for con in constraints:
        print(f"{con}: {prob.get_val(con)}")


    prob.record("final_state")

