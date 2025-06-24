import openmdao.api as om
from Geometry.geom_utils import *
from openmdao.api import  ExplicitComponent
import numpy as np

# from numba import *
from capytaine.meshes.meshes import Mesh
from capytaine import FloatingBody
import wecopttool as wot
import matplotlib.pyplot as plt
from wavespectra.construct.frequency import pierson_moskowitz


class Hydro(ExplicitComponent):

    """Take in the input geometry represented as mesh after getting perturbed or changed dimension and use meshmagick 
    for hydrostatics ability. Getting hydrostatics property of the mesh and use the same clipped mesh to calcualte the hydrodynamic forces """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Hydro,self).__init__(**kwargs)
        

    def setup(self):
        
        #  inputs
        self.add_input('vertices', val=np.zeros((3831,3)))
        self.add_input('faces', val=np.zeros((3876,4)))
        self.add_input('pearl_cog', val=np.zeros(3))
        self.add_input('all_mass', val=0, units='kg')
        self.add_input('M', val=np.zeros((6,6)))
        self.add_input('stiffness_matrix', val=np.zeros((3,3)))
        self.add_input('inertia_matrix', val=np.zeros((3,3)))

        # Outputs length is dependent on the range of wave frequencies
        self.add_output('position_pitch', val=0.0)
        self.add_output('position_roll', val=0.0)
        self.add_output('position_heave', val=0.0)
       # self.add_output('wave_frequencies', val=np.zeros(5), desc="Wave frequencies from spectrum", units="rad/s")
      #  self.add_output('wave_spectrum', val=np.zeros(5), desc="Wave energy spectrum", units="m**2/Hz")
        self.add_output('wave_elevation_ts', val=np.zeros(160), desc="Wave elevation at device center", units="m")
        self.add_output('position_heave_ts', val=np.zeros(160), desc="Heave motion time series", units="m")

    def compute(self, inputs, outputs):
        print("======Computing HydroDynamics==============")
        
        # Rest of the compute function using actual dimensions
        mesh = Mesh(inputs['vertices'], inputs['faces'])
        pearl_cog = inputs['pearl_cog']
        cogX, cogY, cogZ = pearl_cog[0], pearl_cog[1], pearl_cog[2]
        body = FloatingBody(mesh=mesh,dofs = cpt.rigid_body_dofs(rotation_center=[cogX,cogY,cogZ])) 
        body.hydrostatic_inertia = inputs['inertia_matrix'][0]
        body.add_all_rigid_body_dofs()
        body.keep_immersed_part()
        body.center_of_mass = (cogX, cogY, cogZ)
        
        #run bem
        fend = 3.2
        nfreq_irreg = 8
        f1_irreg = 0.1
        #fend / nfreq_irreg
        omega_range = wot.frequency(f1_irreg, nfreq_irreg, False)
        bem_data = wot.run_bem(body, omega_range)
        wot.utilities.plot_hydrodynamic_coefficients(bem_data)
        plt.savefig("bem_data.png")
        plt.close()
        
        # pearl dynamics  - no need for PTO 
        name = f"PTO_Heave{body.name}"#for pto
        ndof =body.nb_dofs
        kinematics = np.eye(ndof)
        controller = None
        loss = None
        pto_impedance = None
        pto = wot.pto.PTO(ndof, kinematics, controller, pto_impedance, loss, name)

        # Wave parameters for a location to be deployed.
        Hs = 2  # Significant wave height
        Tp = 5    # Peak period #hour 
        
        #using irregular waves for Hs, Tp of a location
        nrealizations = 2
        f1 = omega_range[0]
        fp = 1/Tp
        direction = bem_data.wave_direction.values[0]
        efth = pierson_moskowitz(freq=omega_range, hs=Hs, fp=fp)
        waves = wot.waves.long_crested_wave(efth, nrealizations=nrealizations)
       
        
        # outputs['wave_frequencies'] = omega_range
        # outputs['wave_spectrum'] = np.array([spectrum(f) for f in omega_range/(2*np.pi)])
        
        f1 = omega_range[0]/(2*np.pi)  # Convert to Hz
        nfreq = len(omega_range)
        wave_elevation_fd = wot.waves.elevation_fd(
            f1=f1,
            nfreq=nfreq,
            directions=[direction],
            nrealizations=nrealizations,
            seed=42
        )
        
        dt = 60/160  # 160 points for 1 minute: 60 seconds
        t = np.arange(0, 60, dt)
        
        wave_fd = waves.sel(realization=0)
        amplitudes = np.abs(wave_fd.values)
        phases = np.angle(wave_fd.values)
        #to time domain
        wave_elevation = np.zeros(len(t))
        for i, time in enumerate(t):
            for j, omega in enumerate(omega_range):
                wave_elevation[i] += amplitudes[j] * np.cos(omega * time + phases[j])
        
        outputs['wave_elevation_ts'] = wave_elevation
       
        
        # # Plot wave elevation
        # plt.close()
        # plt.figure(figsize=(10, 6))
        # plt.plot(t, wave_elevation)
        # plt.xlabel('Time (s)')
        # plt.ylabel('Wave Elevation (m)')
        # plt.title('Wave Elevation at Device Center')
        # plt.savefig('Plots/wave_elevation.png')
        # plt.close()
        
        def obj_fun(wec, x_wec, x_opt, waves): #dummy objective for dynamics solver to only solve for motion
            return 0
        
        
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
        
        plt.close()
        wec_fdom, wec_tdom = wec.post_process(wec, results, waves, nsubsteps=10)

        print(wec_tdom)
        
        # Get motion data : dof order is [surge, sway, heave, roll, pitch, yaw]
        pitch_position = wec_tdom['pos'][0, 4, :].values
        roll_position = wec_tdom['pos'][0, 3, :].values
        heave_position = wec_tdom['pos'][0, 2, :].values
                
        
     
        # Calculate and print RMS (in degrees) for roll and pitch
        roll_rms_deg = np.sqrt(np.mean(np.square(np.degrees(roll_position))))
        pitch_rms_deg = np.sqrt(np.mean(np.square(np.degrees(pitch_position))))
        heave_rms_deg = np.sqrt(np.mean(np.square(np.degrees(heave_position))))

        outputs['position_heave'] = heave_rms_deg
        outputs['position_pitch'] = pitch_rms_deg
        outputs['position_roll'] = roll_rms_deg

        print(f"Roll RMS: {roll_rms_deg:.2f} deg, Pitch RMS: {pitch_rms_deg:.2f} deg")

       