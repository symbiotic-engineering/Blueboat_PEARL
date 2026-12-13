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


if __name__ == '__main__':
    prob = Problem()
    model = prob.model = MDA()

    model.set_input_defaults('support_length', val=0.7, units='m')     
    model.set_input_defaults('data_per_AUV', val= 2.0e9)  
    model.set_input_defaults('ws', val=1.2, units='m')
    model.set_input_defaults('ls', val=1.40, units='m')
    model.set_input_defaults('Bwh',val=750, units='W*h')
    model.set_input_defaults('E_AUV',val=300, units="W*h")
    model.set_input_defaults('Vt', val=0.1, units="m/s")
    model.set_input_defaults('percent_travel', val=0.12)
    
    # Design variables as scaling factors relative to base dimensions
    prob.model.add_design_var('support_length', lower=0, upper=1) #Length of support structure
    prob.model.add_design_var('data_per_AUV', lower=0, upper=1, units='byte') #Data transfer per AUV
    prob.model.add_design_var('ws', lower=0, upper=1) #Solar panel width
    prob.model.add_design_var('ls', lower=0, upper=1) #Solar panel length
    prob.model.add_design_var('Bwh', lower = 0, upper = 1)#Battery Wh
    prob.model.add_design_var('E_AUV', lower=0, upper=1)#Energy per AUV
    prob.model.add_design_var('Vt', lower=0, upper=1, units='m/s') #Travel speed of boat
    prob.model.add_design_var('percent_travel', lower=0, upper=1) #Percentage of time spent traveling
    

    #Constraints
    prob.model.add_constraint('massCon', upper=0.0)  # Vehicle Floats
    prob.model.add_constraint('GMtCon', upper=0.0)  # Metacentric height (Transverse) shows stable
    prob.model.add_constraint('GMlCon', upper=0.0)  # Metacentric height (Longitudinal) shows stable
    prob.model.add_constraint('net_power_marginCon', upper=0.0)  # Battery has at least 25% charge at end of day
    prob.model.add_constraint('link_margin_dB', upper=0.0)  # Communication is possible
    prob.model.add_constraint('propulsion_con', upper = 0.0) #Hours spent traveling + hours spent charging/transfering data add to less than 24 hours
    prob.model.add_constraint('propulsion_con2', upper = 0.0) #Vehicle speed doesn't exceed Blueboat's max speed
    prob.model.add_constraint('slam_constraint', upper=0.0)  # Vehicle does not slam 

    # Update objective to include power system cost
    prob.model.add_objective('cost', ref=1000.0)
    prob.driver = om.ScipyOptimizeDriver(optimizer='SLSQP')
    prob.driver.options['maxiter'] = 100 #Can be increased for more accurate results, but takes longer to run

    # Defining derivatives for entire model:
    # Approx total is a group level method that overrides component level derivatives.
    # It treats the model as a black box, perturbs the top level design variables and records the effect on the objectives and constraints
    # This can be commented out & the model will take derivatives at the component level but will take much longer to run.
    prob.model.approx_totals(method='fd', step=1e-4, form='central', step_calc='rel')

    # sqlite file to record the intermediate calculations 
    r = om.SqliteRecorder("pearl_computations_new.sql") 
    prob.add_recorder(r)
    prob.driver.add_recorder(r)
    prob.driver.recording_options["includes"] = ["*"]
    prob.driver.recording_options['record_derivatives']=True
    prob.driver.recording_options['record_objectives'] = True
    prob.driver.recording_options['record_constraints'] = True
    prob.driver.recording_options['record_desvars'] = True
    prob.set_solver_print(level=2)
    prob.setup(check=True)


    #print("\n--- SOLVER CONFIGURATION ---")
    #print("Nonlinear solver:", prob.model.nonlinear_solver)
    #print("Linear solver:", prob.model.linear_solver)
    #print("Assembled Jacobian:",prob.model.options['assembled_jac_type'])

    # Set initial (scaled) values
    prob.set_val('support_length', .583)     
    prob.set_val('data_per_AUV', .6)  
    prob.set_val('ws', 1)
    prob.set_val('ls', 1)
    prob.set_val('Bwh', 0.444)
    prob.set_val('E_AUV',0.04)
    prob.set_val('Vt', 0)
    prob.set_val('percent_travel', 0.111)

    #Here are the unscaled bounds for reference:
    xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01]) #Lower bound
    xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])  #Upper bound
    


    prob.run_driver()

    #Print the results...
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

    iteration = 0
    for dv in design_vars:
        print(f"Scaled {dv}: {prob.get_val(dv)}")
        dv1 = prob.get_val(dv)*(xus[iteration]-xls[iteration])+xls[iteration]
        iteration = iteration+1
        print(f"Unscaled {dv}: {dv1}")

    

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
    
