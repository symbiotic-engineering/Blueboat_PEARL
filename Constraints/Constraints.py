import openmdao.api as om
import numpy as np
from scipy import integrate
from openmdao.api import Problem, Group, ExplicitComponent,ImplicitComponent, IndepVarComp, ExecComp,\
    NonlinearBlockGS, ScipyOptimizeDriver,NewtonSolver,DirectSolver,ScipyKrylov

class BodyConstraint(ExplicitComponent):  #Put volume contraint?

    """This component has all the constraints from all other disciplines. This is structured this way to bring them to g(x) = 0 format and keep all together"""

    def setup(self):
        #From Hydrostatics
        self.add_input('bforce',desc =  "Bouyant Force", units = "N")
        self.add_input('GM_t',desc =  "Metacentric Height", units = "m")
        self.add_input('GM_l', desc = "Metacentric Height", units = "m")
        self.add_input('all_mass', units = 'kg')
        #Parameters
        self.add_input('gravity', units = 'm/s**2', val = 9.8)

        #Outputs
        self.add_output('massCon', units = 'kg')
        self.add_output('GMtCon', units = 'm')
        self.add_output('GMlCon', units = 'm')

        self.declare_partials(of="*",wrt="*",method='fd')
      
    def compute(self, inputs, outputs):
        bforce = inputs['bforce']
        weight = inputs['all_mass'] * inputs['gravity']

        outputs['massCon'] = weight-bforce #plot this upper should be zero ..values can be negative but if formulation is correct and answer is then it should be close to zer
        outputs['GMtCon'] =  -inputs['GM_t']#floats upright positive GM
        outputs['GMlCon'] = -inputs['GM_l']
        
        #Keep displaced volume constant?
    #def setup_partials(self):
    #    self.declare_partials('massCon',['all_mass','bforce'],method = 'fd',step = 1e-6)
       
class PowerConstraint(om.ExplicitComponent):
    """This component ensures that the vehicle has enough net energy to avoid damaging the battery"""
    def setup(self):
        self.add_input('Bwh', desc="Battery Energy")
        #self.add_input('net_power', desc="Power balance at end of day")
        self.add_input('energy_balance', desc="Net power available after loads")
        self.add_output('net_power_marginCon', units = "W")

        self.declare_partials(of="*",wrt="*",method='fd')

    def compute(self, inputs, outputs):
        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])
        Bwh = inputs['Bwh']*(xus[4]-xls[4])+xls[4]

        net_power = inputs['energy_balance']
        print('net_power',net_power)
        net_power_margin = net_power - 0.25*Bwh
        outputs['net_power_marginCon']=-net_power_margin

class CommsConstraint(om.ExplicitComponent):
    def setup(self):
        self.add_input('Mlink', desc="Link margin in dB")
        self.add_output('link_margin_dB')

        self.declare_partials(of="*",wrt="*",method='fd')

    def compute(self, inputs, outputs):
        link_margin_dB = inputs['Mlink']
        outputs['link_margin_dB'] = -link_margin_dB

class PropulsionConstraint(om.ExplicitComponent):
    def setup(self):
        self.add_input('percent_travel', desc="Fraction of travel")
        self.add_input('charging_hours', desc="Charging hours")
        self.add_input('t_comms_hr', desc="Communication time in hours")
        self.add_input('max_speed', desc = 'Max possible speed with shape')
        self.add_input('Vt', desc = 'travelling speed')

        self.add_output('propulsion_con', val=0.0)
        self.add_output('propulsion_con2',val=0.0)

        self.declare_partials(of="*",wrt="*",method='fd')

    def compute(self, inputs, outputs):
        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])
        percent_travel = inputs['percent_travel']*(xus[7]-xls[7])+xls[7]
        Vt = inputs['Vt']*(xus[6]-xls[6])+xls[6]

        charging_hours = inputs['charging_hours']
        t_comms_hr = inputs['t_comms_hr']
        max_speed = inputs['max_speed']

        # Constraint: percent_travel * charging_hours >= t_comms_hr
        outputs['propulsion_con'] = -(24 - 24*percent_travel - max(charging_hours, t_comms_hr))
        outputs['propulsion_con2'] = Vt - max_speed

class SlamConstraint(om.ExplicitComponent):
    """
    Calculates the slamming constraint for the PEARL device.
    For irregular waves, we use RMS values to implement the constraint w(t) = ζ(t) - η(t) ≤ d
    https://www.sciencedirect.com/science/article/pii/S0021999123005739#se0150
    where d is the draft, ζ is the device motion, and η is the wave height.
    """
    
    def setup(self):
        # Inputs
        self.add_input('draft_height', val=1.0, units='m', desc='Device draft')
        self.add_input('position_heave_ts', val=np.zeros(60), units='m', desc='Heave motion rms')
        self.add_input('wave_elevation_ts', val=np.zeros(60), units='m', desc='Wave elevation time series at device center')
        
        # Outputs
        #self.add_output('slam_metric_rms', val=0.0, desc='RMS of relative motion between device and waves')
        self.add_output('slam_constraint', val=0.0, desc='Normalized slamming constraint (should be <= 1)')

        self.declare_partials(of="*",wrt="*",method='fd')

    def compute(self, inputs, outputs):
      
        draft_height = inputs['draft_height']
        position_heave = inputs['position_heave_ts']  #  m
        wave_elevation = inputs['wave_elevation_ts']
       
        # Use RMS of relative motion for slamming constraint
        w_rms = np.sqrt(np.mean(np.square(wave_elevation - position_heave)))
        
        #outputs['slam_metric_rms'] = w_rms
        outputs['slam_constraint'] = w_rms / draft_height-1.5
        #print(f"Slamming constraint <= 1 ?: {outputs['slam_constraint'][0]}")
        
    #def compute_partials(self, inputs, partials):
    #    pass #dont forget this georgia



# class NaturalFrequencies(ExplicitComponent):
#     """Calculate natural frequencies from meshmagick hydrostatic data"""
    
#     def setup(self):
#         # Hydrostatic stiffness from meshmagick
#         self.add_input('K33', val=1.0, desc="Heave stiffness", units="N/m")  # From meshmagick hydrostatic.stiffness[2,2]
#         self.add_input('K44', val=1.0, desc="Roll stiffness", units="N*m")   # From meshmagick hydrostatic.stiffness[3,3]
#         self.add_input('K55', val=1.0, desc="Pitch stiffness", units="N*m")  # From meshmagick hydrostatic.stiffness[4,4]
        
#         # Mass properties
#         self.add_input('mass', val=10, desc="Total mass", units="kg")
#         self.add_input('I44', val=1.0, desc="Roll moment of inertia", units="kg*m**2")  # From meshmagick calc_inertia()
#         self.add_input('I55', val=1.0, desc="Pitch moment of inertia", units="kg*m**2") # From meshmagick calc_inertia()
        
#         # inf added mass 
#         self.add_input('A33', val=1.0, desc="Heave added mass", units="kg")
#         self.add_input('A44', val=1.0, desc="Roll added mass", units="kg*m**2")
#         self.add_input('A55', val=1.0, desc="Pitch added mass", units="kg*m**2")
        
#         # Natural frequencies outputs
#         self.add_output('heave_natural_freq', desc="Heave natural frequency", units="rad/s")
#         self.add_output('roll_natural_freq', desc="Roll natural frequency", units="rad/s")
#         self.add_output('pitch_natural_freq', desc="Pitch natural frequency", units="rad/s")
        
#     def compute(self, inputs, outputs):
#         # Calculate natural frequencies including added mass effects
#         # ω_n = sqrt(K/(M + A))
        
#         # Debug prints
#         print("\nNatural Frequency Calculation Debug:")
#         print(f"K33: {inputs['K33']}, Mass: {inputs['mass']}, A33: {inputs['A33']}")
#         print(f"K44: {inputs['K44']}, I44: {inputs['I44']}, A44: {inputs['A44']}")
#         print(f"K55: {inputs['K55']}, I55: {inputs['I55']}, A55: {inputs['A55']}")
        
#         # Heave natural frequency
#         total_mass_heave = inputs['mass'] + inputs['A33']
#         if total_mass_heave <= 0:
#             print(f"Warning: Total heave mass <= 0: {total_mass_heave}")
#             outputs['heave_natural_freq'] = 0.0
#         elif inputs['K33'] < 0:
#             print(f"Warning: Negative heave stiffness: {inputs['K33']}")
#             outputs['heave_natural_freq'] = 0.0
#         else:
#             outputs['heave_natural_freq'] = np.sqrt(inputs['K33'] / total_mass_heave)
        
#         # Roll natural frequency
#         total_inertia_roll = inputs['I44'] + inputs['A44']
#         if total_inertia_roll <= 0:
#             print(f"Warning: Total roll inertia <= 0: {total_inertia_roll}")
#             outputs['roll_natural_freq'] = 0.0
#         elif inputs['K44'] < 0:
#             print(f"Warning: Negative roll stiffness: {inputs['K44']}")
#             outputs['roll_natural_freq'] = 0.0
#         else:
#             outputs['roll_natural_freq'] = np.sqrt(inputs['K44'] / total_inertia_roll)
        
#         # Pitch natural frequency
#         total_inertia_pitch = inputs['I55'] + inputs['A55']
#         if total_inertia_pitch <= 0:
#             print(f"Warning: Total pitch inertia <= 0: {total_inertia_pitch}")
#             outputs['pitch_natural_freq'] = 0.0
#         elif inputs['K55'] < 0:
#             print(f"Warning: Negative pitch stiffness: {inputs['K55']}")
#             outputs['pitch_natural_freq'] = 0.0
#         else:
#             outputs['pitch_natural_freq'] = np.sqrt(inputs['K55'] / total_inertia_pitch)
        
#         print("\nCalculated Natural Frequencies:")
#         print(f"Heave: {outputs['heave_natural_freq']} rad/s")
#         print(f"Roll: {outputs['roll_natural_freq']} rad/s")
#         print(f"Pitch: {outputs['pitch_natural_freq']} rad/s")
        
#     def setup_partials(self):
#         self.declare_partials('*', '*', method='fd')


#class MotionConstraint(ExplicitComponent):
#    """Component to evaluate motion-based constraints for hydrodynamic stability"""
    
    #def setup(self):
        # Motion inputs from Hydro component
    #    self.add_input('position_roll', shape_by_conn=True, desc="Roll motion time series", units="rad")
    #    self.add_input('position_pitch', shape_by_conn=True, desc="Pitch motion time series", units="rad")
        # self.add_input('velocity_roll', shape_by_conn=True, desc="Roll velocity time series", units="rad/s")
        # self.add_input('velocity_pitch', shape_by_conn=True, desc="Pitch velocity time series", units="rad/s")
        
        # Wave spectrum characteristics
    #    self.add_input('wave_frequencies', shape_by_conn=True, desc="Wave frequencies", units="rad/s")
    #    self.add_input('wave_spectrum', shape_by_conn=True, desc="Wave spectrum", units="m**2/Hz")
        
        # Natural frequencies (from hydrostatics/mass properties)
    #    self.add_input('heave_natural_freq', val=1.0, desc="Heave natural frequency", units="rad/s")
    #    self.add_input('roll_natural_freq', val=1.0, desc="Roll natural frequency", units="rad/s")
    #    self.add_input('pitch_natural_freq', val=1.0, desc="Pitch natural frequency", units="rad/s")
        
        # Motion limits
    #    self.add_input('max_heave_rms', val=0.5, desc="Maximum allowable heave RMS", units="m")
    #    self.add_input('max_roll_rms', val=np.radians(5), desc="Maximum allowable roll RMS", units="rad")
    #    self.add_input('max_pitch_rms', val=np.radians(5), desc="Maximum allowable pitch RMS", units="rad")
        
        # Constraints
    #    self.add_output('heave_rms_con', desc="Heave RMS motion constraint")
    #    self.add_output('roll_rms_con', desc="Roll RMS motion constraint")
    #    self.add_output('pitch_rms_con', desc="Pitch RMS motion constraint")
    #    self.add_output('resonance_con', desc="Resonance avoidance constraint")

    #def compute(self, inputs, outputs):
        # Calculate RMS values of motions using positions
    #    roll_rms = np.sqrt(np.mean(np.square(inputs['position_roll'])))
    #    pitch_rms = np.sqrt(np.mean(np.square(inputs['position_pitch'])))
        
        # RMS constraints (should be <= 0 for feasibility)
    #    outputs['roll_rms_con'] = roll_rms/inputs['max_roll_rms'] - 1
    #    outputs['pitch_rms_con'] = pitch_rms/inputs['max_pitch_rms'] - 1
        #outputs['heave_rms_con'] = 0.0  # Heave not currently computed - add later
        
        # Find peak frequency of wave spectrum
    #    peak_idx = np.argmax(inputs['wave_spectrum'])
    #    wave_peak_freq = inputs['wave_frequencies'][peak_idx]
        
        # Resonance avoidance constraint
        # Check if natural frequencies are sufficiently far from wave peak frequency
        # Using 20% margin from wave peak frequency as a rule of thumb
    #    margin = 0.2
    #    roll_res = np.abs(inputs['roll_natural_freq'] - wave_peak_freq)/wave_peak_freq
    #    pitch_res = np.abs(inputs['pitch_natural_freq'] - wave_peak_freq)/wave_peak_freq
    #    heave_res = np.abs(inputs['heave_natural_freq'] - wave_peak_freq)/wave_peak_freq
        
        # Constraint should be <= 0 for feasibility
        # If any natural frequency is too close to wave peak frequency, this will be positive
    #    outputs['resonance_con'] = margin - min(heave_res, roll_res, pitch_res)

    #def setup_partials(self):
        # Use finite differences for derivatives
    #    self.declare_partials('*', '*', method='fd')
