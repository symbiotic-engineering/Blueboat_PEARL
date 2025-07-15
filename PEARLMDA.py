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
        self.add_subsystem('HydroDynamics', Hydro(), promotes=['*'])
        self.add_subsystem("Communications", SatelitteComs(), promotes=["*"])
        self.add_subsystem('Propulsion', Propulsion(), promotes=["*"])
        self.add_subsystem('Power', PowerSizing(), promotes=['*'])
      
        # Set defaults using base values
        self.set_input_defaults('gravity', val=9.8, units="m/s**2")
        self.set_input_defaults('gamma', val=1)  # dimensionless
        
        # Initial point as scaling factors (dimensionless)
        self.set_input_defaults('float_radius', val=1.0)  # Fixed at base value
        self.set_input_defaults('disk_thickness', val=0.8)
        self.set_input_defaults('support_length', val=0.95)
        self.set_input_defaults('support_radius', val=0.6)
        self.set_input_defaults('plate_radius', val=0.6)
        self.set_input_defaults('area_param', val=0.80)
        
        # Add constraints and cost
        self.add_subsystem('Slamming', SlamConstraint(), promotes=['*'])
        self.add_subsystem('Cost', SystemCost(), promotes=['*'])

    def configure(self):
        # Configure the top level solver
        # self.nonlinear_solver = om.NewtonSolver(solve_subsystems=True)
        # self.nonlinear_solver.options['maxiter'] = 5 
        # self.nonlinear_solver.options['atol'] = 1e-1    
        # self.nonlinear_solver.options['rtol'] = 1e-1   
        
        # # Add line search to help with convergence
        # self.nonlinear_solver.linesearch = om.BoundsEnforceLS()
        # self.nonlinear_solver.linesearch.options['bound_enforcement'] = 'scalar'
        # self.nonlinear_solver.linesearch.options['print_bound_enforce'] = True
        # self.nonlinear_solver.options['iprint'] = 2  # More verbose output for debugging
        
        # # Add fallback solver for robustness
        # # self.nonlinear_solver.options['solve_subsystems'] = True
        # self.nonlinear_solver.options['err_on_non_converge'] = False  # Don't fail on non-convergence
        
        # Alternative: Nonlinear Gauss-Seidel for comparison
        
        self.nonlinear_solver = om.NonlinearBlockGS()
        self.nonlinear_solver.options['maxiter'] = 5
        self.nonlinear_solver.options['atol'] = 1e-4
        self.nonlinear_solver.options['rtol'] = 1e-4
        self.nonlinear_solver.options['iprint'] = 2
        
        self.linear_solver = om.DirectSolver()
    
  