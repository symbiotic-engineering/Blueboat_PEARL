import numpy as np
from openmdao.api import ExplicitComponent
from scipy.stats import norm

class SatelitteComs(ExplicitComponent):
    def setup(self):
        #https://www.waves.utoronto.ca/prof/svhum/ece422/notes/22-linkbudget.pdf
        #Design Variables
        self.add_input('data_per_AUV', val=0.6, units='byte', desc="Data collected per AUV per 6-hour mission")
        #From Geometry
        #From Hydrostatics
        #From Hydrodynamics
        self.add_input('position_pitch', 
                              desc="Pitch angle statistics from hydrodynamics", 
                              val=0.0,
                              units="rad")
        #Parameters
        self.add_input('theta_com', desc="Communication angle", units="deg", val=90)
        self.add_input('R', desc="Data rate", val=625000, units='byte/s')  # 5 Mbps 
        self.add_input('gamma', val=1, desc="Number of AUVs")
        self.add_input('L_t', val=2.0, desc="Transmit circuit loss in dB")
        self.add_input('G_nr', val=35.1, desc="Receive antenna gain in dB ")
        self.add_input('L_r', val=2.0, desc="Receive loss in dB")
        self.add_input('G_t', val=51.6, desc="Transmit antenna gain in dB")
        self.add_input('L_fs', val=195, desc="Free-space path loss in dB")
        self.add_input('L_m', val=5.0, desc="Miscellaneous losses (fade + other) in dB")
        self.add_input('T_s', val=150, units='K', desc="System noise temperature")
        self.add_input('P_idle', val=10, units='W', desc="Power consumption in idle/standby mode")
        self.add_input('P_peak', val=100, units='W', desc="Peak power consumption during transmission")
        self.add_input('Eb_No_BER', val=10.0, desc="Required Eb/N0 in dB")
        
        #Outputs
        self.add_output('Mlink', val=0.0, desc="Link margin")
        self.add_output('P_comms', val=15, desc="Average power consumption", units='W')
        self.add_output('transmission_energy', val=0.0, desc="Energy consumed during transmission", units='W*h')
        self.add_output('idle_energy', val=0.0, desc="Energy consumed during idle time", units='W*h')
        self.add_output('t_comms_hr', val=0.0, desc="Communication time in hours", units='h')
        self.add_output('data_transferred', val=0.0, desc="Total data transferred per cycle", units='byte')

        self.declare_partials(of="*",wrt="*",method='fd')
        
    def compute(self, inputs, outputs):
        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])

        pitch_rms = inputs['position_pitch']
        theta_com = inputs['theta_com']
        effective_theta = np.deg2rad(theta_com) - np.deg2rad(pitch_rms)
        
        # Calculate link margin 
        link_margin_dB = self.compute_simplified_link_margin(inputs, effective_theta)
        outputs['Mlink'] = link_margin_dB
        
        # Calculate data transfer and timing for 24-hour period

        data_per_AUV = inputs['data_per_AUV'][0]*(xus[1]-xls[1])+xls[1]
        data_to_transfer = inputs['gamma'] * data_per_AUV  # Data from 1 AUV visit per day
        
        # Time required for communication considering statistical uptime
        t_comms_sec = data_to_transfer / (inputs['R']) # in seconds
        t_comms_hr = t_comms_sec / 3600  # convert to hours
        
        # Calculate energy consumption based on the time required to transmit data
        active_time = t_comms_hr  # in hours
        idle_time = 24 - active_time  # 24 hours minus active time in hours
        
        transmission_energy = inputs['P_peak'] * active_time  # Wh
        idle_energy = inputs['P_idle'] * idle_time           # Wh
        
        total_energy_24h = transmission_energy + idle_energy # Wh
        
        # 24-hour total power consumption
        outputs['P_comms'] = total_energy_24h    # Average power in W
        outputs['transmission_energy'] = transmission_energy
        outputs['idle_energy'] = idle_energy
        outputs['t_comms_hr'] = t_comms_hr
        
        # Data transferred capability
        outputs['data_transferred'] = inputs['R'] * t_comms_sec / 8  # Convert to bytes
        
        print(f"\nPEARL Starlink Analysis:")
        print(f"Link Margin: {outputs['Mlink'][0]:.2f} dB")
        print(f"Power Consumption: {outputs['P_comms'][0]:.2f} W")
    

    
    def compute_simplified_link_margin(self, inputs, effective_theta):
        """
        Link margin calculation in logarithmic units (dB)
        All calculations in dB where terms are added/subtracted
        Accounts for pitch-induced antenna pointing losses
        """
        # Calculate pitch-induced pointing loss
        pitch_loss_dB = self.calculate_pitch_pointing_loss(effective_theta)
        
        # Basic link budget (all in dB - terms are added/subtracted)
        P_t_dBW = 10 * np.log10(inputs['P_peak'] / 1000)  # Convert W to dBW
        G_t_dB = inputs['G_t']  # Transmit antenna gain in dB
        G_r_dB = inputs['G_nr']  # Receive antenna gain in dB
        L_fs_dB = inputs['L_fs']  # Free-space path loss in dB
        L_t_dB = inputs['L_t']  # Transmit circuit loss in dB
        L_r_dB = inputs['L_r']  # Receive loss in dB
        L_m_dB = inputs['L_m']  # Miscellaneous losses in dB
        
        # Received power (dBW) - all terms added/subtracted
        # Include pitch-induced pointing loss
        P_r_dBW = P_t_dBW + G_t_dB + G_r_dB - L_fs_dB - L_t_dB - L_r_dB - L_m_dB - pitch_loss_dB
        
        # Noise power spectral density (dBW/Hz)
        k = 1.38e-23  # Boltzmann constant
        N0_dBW_Hz = 10 * np.log10(k * inputs['T_s'])
        
        # Carrier-to-noise ratio (dB)
        C_N0_dB = P_r_dBW - N0_dBW_Hz
        
        # Energy per bit to noise ratio (dB)
        Eb_N0_dB = C_N0_dB - 10 * np.log10(inputs['R'])
        
        # Link margin (dB) - difference between achieved and required Eb/N0
        link_margin_dB = Eb_N0_dB - inputs['Eb_No_BER']
        return link_margin_dB
    
    def calculate_pitch_pointing_loss(self, effective_theta):
        """
        Calculate pitch-induced antenna pointing loss
        Uses cos(theta) model for pointing loss
        """
        # Convert effective theta to degrees for easier interpretation
        theta_deg = np.rad2deg(effective_theta)
        
        # Calculate pointing loss using cos(theta) model
        # For small angles, loss ≈ 0.1 * theta^2 (in degrees)
        if abs(theta_deg) < 10:  # Small angle approximation
            pointing_loss_dB = 0.1 * theta_deg**2
        else:  # Full cos(theta) model
            pointing_loss_dB = -10 * np.log10(np.cos(np.deg2rad(theta_deg)))
        
        # Ensure loss is positive
        pointing_loss_dB = max(0, pointing_loss_dB)
        
        print(f"Pointing loss: {pointing_loss_dB[0]:.2f} dB")
        
        return pointing_loss_dB
    


