import openmdao.api as om
from Geometry.geom_utils import *
from openmdao.api import  ExplicitComponent
import numpy as np
from capytaine.meshes.meshes import Mesh
from capytaine import FloatingBody
import wecopttool as wot
import matplotlib.pyplot as plt
from wavespectra.construct.frequency import pierson_moskowitz


class Hydrodynamics(ExplicitComponent):

    """Take in the input geometry represented as mesh after getting perturbed or changed dimension and use meshmagick 
    for hydrostatics ability. Getting hydrostatics property of the mesh and use the same clipped mesh to calcualte the hydrodynamic forces """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Hydrodynamics,self).__init__(**kwargs)
        

    def setup(self):
        # Design variables 

        # Inputs from Geometry
        self.add_input('vertices',val = np.zeros((6920,3)))#np.zeros((4236,3)))#val=np.zeros((3831,3)))# val = np.zeros((10524,3)))
        self.add_input('faces', val=np.zeros((9608,4)))#np.zeros((6044,4)))#val=np.zeros((3876,4)))#val = np.zeros((18516,4)))#
                
        # Inputs from Hydrostatics
        self.add_input('pearl_cog', val=np.zeros(3))
        self.add_input('inertia_matrix', val=np.zeros((3,3)))

        # Outputs length is dependent on the range of wave frequencies
        self.add_output('position_pitch', val=0.0)
        self.add_output('position_roll', val=0.0)
        self.add_output('position_heave', val=0.0)
        self.add_output('wave_elevation_ts', val=np.zeros(60), desc="Wave elevation at device center", units="m")
        self.add_output('position_heave_ts', val=np.zeros(60), desc="Heave position at device center", units="m")

        self.declare_partials(of="*",wrt="*",method='fd')
        
    def compute(self, inputs, outputs):
        print("======Computing HydroDynamics==============")
        
        #Prepare floating body
        mesh = Mesh(inputs['vertices'], inputs['faces'])
        pearl_cog = inputs['pearl_cog']
        cogX, cogY, cogZ = pearl_cog[0], pearl_cog[1], pearl_cog[2]
        body = FloatingBody(mesh=mesh,dofs = cpt.rigid_body_dofs(rotation_center=[cogX,cogY,cogZ])) 
        body.hydrostatic_inertia = inputs['inertia_matrix'][0]
        body.add_all_rigid_body_dofs()
        body.keep_immersed_part()
        body.center_of_mass = (cogX, cogY, cogZ)
        
        #Run bem
        fend = 3.2
        nfreq_irreg = 3
        f1_irreg = 0.1
        omega_range = wot.frequency(f1_irreg, nfreq_irreg, False)
        dir = [0]
        bem_data = wot.run_bem(body, omega_range,dir)

        # pearl dynamics  - no need for PTO 
        name = f"PTO_Heave{body.name}"
        ndof =body.nb_dofs #tells us degrees of freedom for our body
        kinematics = np.eye(ndof)
        controller = None
        loss = None
        pto_impedance = None
        pto = wot.pto.PTO(ndof, kinematics, controller, pto_impedance, loss, name)

        # Wave parameters for a location to be deployed.
        Hs = 2  # Significant wave height
        Tp = 5  # Peak period #hour 
        
        # Build irregular waves spectrum
        nrealizations = 2
        fp = 1/Tp
        direction = bem_data.wave_direction.values[0]
        efth = pierson_moskowitz(freq=omega_range, hs=Hs, fp=fp)
        print(efth)
        waves = wot.waves.long_crested_wave(efth, nrealizations,direction=0)
       
    
       
        #Build dummy objective for dynamics solver to solve for motion
        def obj_fun(wec, x_wec, x_opt, waves): 
            return 0.0
        
        #Solve for motion
        wec = wot.WEC.from_bem(
            bem_data,
            friction=None,
        )
        nstate_opt = 0
        results = wec.solve(
            waves, 
            obj_fun, 
            nstate_opt
        )

        #Pull out/analyze motion results
        wec_fdom, wec_tdom = wec.post_process(wec, results, waves, nsubsteps=10)

        t_domain = wec_tdom['time'].values
        
        wave_fd = waves.sel(realization=0)
        amplitudes = np.abs(wave_fd.values)
        phases = np.angle(wave_fd.values)

        #Convert waves to time domain
        wave_elevation = np.zeros(len(t_domain))
        for i, time in enumerate(t_domain):
            for j, omega in enumerate(omega_range):
                wave_elevation[i] += amplitudes[j] * np.cos(omega * time + phases[j])
        
        # Get motion data : dof order is [surge, sway, heave, roll, pitch, yaw]
        pitch_position = wec_tdom['pos'][0, 4, :].values
        roll_position = wec_tdom['pos'][0, 3, :].values
        heave_position = wec_tdom['pos'][0, 2, :].values
     
        # Calculate and print RMS (in degrees) for roll and pitch
        roll_rms_deg = np.sqrt(np.mean(np.square(np.degrees(roll_position))))
        pitch_rms_deg = np.sqrt(np.mean(np.square(np.degrees(pitch_position))))
        heave_rms_deg = np.sqrt(np.mean(np.square(np.degrees(heave_position))))

        outputs['wave_elevation_ts'] = wave_elevation
        outputs['position_heave_ts'] = heave_position
        outputs['position_heave'] = heave_rms_deg
        outputs['position_pitch'] = pitch_rms_deg
        outputs['position_roll'] = roll_rms_deg

        print(f"Roll RMS: {roll_rms_deg:.2f} deg, Pitch RMS: {pitch_rms_deg:.2f} deg")

       