import openmdao.api as om
from Power.PowerSizing import PowerSizing
from HydroDynamics.HydroDynamics import *
from Communication.SatelliteComms import *
from Propulsion.Propulsion import *
from Constraints.Constraints import *
from SystemCost import *
from Geometry.geometry import *
from HydroStatics.Hydrostatics import *
from BASEPEARL import *

class MDA(om.Group):
    """Multidisciplinary Analysis Group for PEARL"""

    def __init__(self,  derivative_method='fd', **kwargs):
        super(MDA, self).__init__(**kwargs)

    def setup(self):
        # Create a coupled group for Power and Hydrostatics
        self.add_subsystem('Geometry', Geometry(), promotes=["*"])
        self.add_subsystem('Hydrostatics', Hydrostatics(), promotes=['*'])
        self.add_subsystem('HydroDynamics', Hydrodynamics(), promotes=['*'])
        self.add_subsystem("Communications", SatelitteComs(), promotes=["*"])
        self.add_subsystem('Propulsion', Propulsion(), promotes=["*"])
        self.add_subsystem('Power', PowerSizing(), promotes=['*'])
        self.add_subsystem('Cost', SystemCost(), promotes=['*'])
      
        
        # Initial point as scaling factors (dimensionless)   
        #self.set_input_defaults('float_radius', val=1.0)  # Fixed at base value
        #self.set_input_defaults('support_length', val=0.58) #0.7
        #self.set_input_defaults('data_per_AUV', val=0.6) # 2e9
        #self.set_input_defaults('ws', val=1) # 0.93
        #self.set_input_defaults('ls', val=1) #1.2
        #self.set_input_defaults('Bwh', val=0.4) #750
        #self.set_input_defaults('E_AUV', val=0.2) # 500
        #self.set_input_defaults('Vt', val=0.4) #0.3
        #self.set_input_defaults('percent_travel', val=0.1) #0.12

        # Add constraints and cost
        self.add_subsystem('BodyConstraint', BodyConstraint(), promotes=['*'])
        self.add_subsystem('PowerConstraint', PowerConstraint(), promotes=['*'])
        self.add_subsystem('CommsConstraint', CommsConstraint(), promotes=['*'])
        self.add_subsystem('PropulsionConstraint', PropulsionConstraint(), promotes=['*'])
        self.add_subsystem('SlamConstraint', SlamConstraint(), promotes=['*'])
   
    #def configure(self):
        ## Configure the top level solver
        #self.nonlinear_solver = om.NewtonSolver(solve_subsystems=True)
        #self.nonlinear_solver.options['maxiter'] = 5 
        #self.nonlinear_solver.options['atol'] = 1e-4    
        #self.nonlinear_solver.options['rtol'] = 1e-4   
        
        # Add line search to help with convergence
        #self.nonlinear_solver.linesearch = om.BoundsEnforceLS()
        #self.nonlinear_solver.linesearch.options['bound_enforcement'] = 'scalar'
        #self.nonlinear_solver.linesearch.options['print_bound_enforce'] = True
        #self.nonlinear_solver.options['iprint'] = 2  # More verbose output for debugging
        
        ## Add fallback solver for robustness
        ## self.nonlinear_solver.options['solve_subsystems'] = True
        #self.nonlinear_solver.options['err_on_non_converge'] = False  # Don't fail on non-convergence
        
        ## Alternative: Nonlinear Gauss-Seidel for comparison
        
        ## self.nonlinear_solver = om.NonlinearBlockGS()
        ## self.nonlinear_solver.options['maxiter'] = 10
        ## self.nonlinear_solver.options['atol'] = 1e-5
        ## self.nonlinear_solver.options['rtol'] = 1e-5
        ## self.nonlinear_solver.options['iprint'] = 2
        
        #self.linear_solver = om.DirectSolver()
    
  