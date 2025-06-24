import wecopttool as wot
from parameters import parameters as params
import autograd.numpy as np
from typing import Callable, Mapping, Union, Optional, Iterable
from xarray import DataArray
from wecopttool.core import frequency, degrees_to_radians, frequency_parameters

class Hydro(ExplicitComponent):

    """Take in the input geometry represented as mesh after getting perturbed or changed dimension and use meshmagick 
    for hydrostatics ability. Getting hydrostatics property of the mesh and use the same clipped mesh to calcualte the hydrodynamic forces """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Hydro,self).__init__(**kwargs)
        

    def setup(self):
        self.add_input('vertices',val=np.zeros((3831,3))) #what size? body.mesh.vertices
        self.add_input('faces',val=np.zeros((3876,4)) ) 
        #self.add_input('C55',val = 0) 
        self.add_input('pearl_cog',val = np.zeros(3))
        self.add_input('all_mass',val =0,units = 'kg')
        self.add_input('M',val = np.zeros((6,6)))
        self.add_input('stiffness_matrix',val = np.zeros((3,3)))
        self.add_input('inertia_matrix',val = np.zeros((3,3)))

        self.add_output('Pitch_con',val = 0.2) 
        self.add_output("pitch_response",val = np.zeros(11)) #see how many omega..fix in a global param file
        self.add_output("roll_double_amplitude")
        self.add_output('heave_double_amplitude',val = 0.2)
        self.add_output('wp_wn_con',val = 0.05,ref0 = 0.01, ref = 3.1) 

        
        self.add_input('float_radius',desc ="", val  = 2., units= "m")
        self.add_input('support_length',desc ="", val  = 6, units= "m") # is at minimum the maximum+tol of docking station
        self.add_input('support_radius',desc ="", val  = 0.5, units= "m")
        self.add_input('hexagon_length',desc ="", val  = 1., units= "m")
        self.add_input('plate_radius',desc ="", val  = 1., units= "m")


    def compute(self,inputs, outputs):
      

# def wec_dyn(bem_data,bodies,Hs):
    #pto 
        name = [f"PTO_Heave{body.name}" for body in bodies] #for pto
        ndof = sum([body.nb_dofs for body in bodies])
        kinematics = np.eye(ndof)
        controller = None
        loss = None
        pto_impedance = None
        pto = wot.pto.PTO(ndof, kinematics, controller, pto_impedance, loss, name)
        f_add = {'PTO': pto.force_on_wec}

        #waves - wavedir = 0 assumed. can we change it or maybe take Hs and Tp as random?
        Hs = Hs
        Tp = params.Tp
        nrealizations = 1
        f1 = params.f1 #hz first omega of the omega_range
        fp = 1/Tp
        spectrum = lambda f: wot.waves.pierson_moskowitz_spectrum(f, fp, Hs)
        direction = bem_data.wave_direction.values[0]
        efth = wot.waves.omnidirectional_spectrum(f1, len(params.omega_range), spectrum, "Pierson-Moskowitz")

        waves = wot.waves.long_crested_wave(efth, nrealizations=nrealizations,direction=[direction])
        f_max = params.F_max
        nsubsteps = 4

    
        constraints = [ineq_cons]
        obj_fun = pto.average_power
        nstate_opt = 1
        options = {'maxiter': 1}
        scale_x_wec = 1e1
        scale_x_opt = 1e-3
        scale_obj = 1e-4

        wec = wot.WEC.from_bem(
                    bem_data,
                    constraints=constraints,
                    friction=None,
                    f_add=f_add,
                )

        results = wec.solve(
                waves, 
                obj_fun, 
                nstate_opt,
                optim_options=options,
                scale_x_wec=scale_x_wec,
                scale_x_opt=scale_x_opt,
                scale_obj=scale_obj,
            )

        opt_average_power = results[0].fun #outputs the optimal power 
        #slamming constraint? take position or velocity?

        return opt_average_power / (len(bodies)*bodies[0].volume) #normalized by the total volume
