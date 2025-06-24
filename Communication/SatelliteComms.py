import numpy as np
from openmdao.api import ExplicitComponent
from scipy.stats import norm

class SatelitteComs(ExplicitComponent):
    def setup(self):
        # summer operation (2208 hours)
        self.n_summer_hours = 2208
        
        self.add_input('theta_com', desc="Communication angle", units="deg", val=90)
        self.add_input('position_pitch', 
                      desc="Pitch angle staitsitcs from hydrodynamics", 
                      val=0.0,
                      units="rad")
        
       
        self.add_input('R', desc="Data rate", val=625000, units='byte/s')  # 5 Mbps 
        self.add_input('gamma', val=1, desc="Number of AUVs")
        self.add_input('data_per_AUV', val=1e9, units='byte', desc="Data collected per AUV per 6-hour mission")
        self.add_input('L_t', val=4, units='W')
        self.add_input('G_nr', val=39.1, units='W')
        self.add_input('L_r', val=2, units='W')
        self.add_input('G_t', val=2, units='W')
        self.add_input('L_fs', val=0.18, units='W')
        self.add_input('L_m', val=4, units='W')
        self.add_input('T_s', val=150, units='K')
        self.add_input('P_t', val=100, units='W')
        self.add_input('P_idle', val=1, units='W', desc="Power consumption in idle/standby mode")
        self.add_input('P_peak', val=100, units='W', desc="Peak power consumption during transmission")
        self.add_input('Eb_No_BER', val=4.47, units='W')
        self.add_input('SNR_threshold', val=17, units='W')

        self.add_output('t_comms', val=5.0, desc="Time required to transmit data", units='h')
        self.add_output('uptime', val=0.8, desc="Link uptime (fraction between 0 and 1)")
        self.add_output('data_transferred', val=0.0, desc="Total data transferred per cycle", units='byte')
        self.add_output('P_avg', val=15, desc="Average power consumption", units='W')
        self.add_output('Mlink', val=0.0, desc="Link margin", units='W')
        self.add_output('E_per_cycle', val=0.0, desc="Total energy consumed per 6-hour cycle", units='W*h')
        self.add_output('summer_energy', val=0.0, desc="Total energy consumed over summer period", units='W*h')

    def compute(self, inputs, outputs):
        pitch_rms = inputs['position_pitch']

        
        theta_com = inputs['theta_com']
        effective_theta_samples = np.deg2rad(theta_com) - np.deg2rad(pitch_rms)
        
        G_r_samples = phased_array_gain(
            theta=effective_theta_samples,
            G0=33,
            max_scan_angle=np.deg2rad(60)
        )
        
        G_r_samples = np.maximum(G_r_samples, 1e-10)
        
        Mlink_samples = (
            inputs['P_t'] - inputs['L_t'] + inputs['G_t'] - inputs['L_m'] 
            - inputs['L_fs'] + 10*np.log10(G_r_samples) + 228.6
            - 10 * np.log10(inputs['T_s'])
            - 10 * np.log10(inputs['R'])
            - inputs['Eb_No_BER']
        )
        
        outputs['Mlink'] = np.mean(Mlink_samples)
        
        uptime = np.sum(Mlink_samples >= inputs['SNR_threshold']) / len(Mlink_samples)
        outputs['uptime'] = uptime
        
        # Calculate data transfer and timing for 24-hour period
        data_to_transfer = inputs['gamma'] * inputs['data_per_AUV'] * 2  # Data from 2 AUV visits per day
        
        # Time required for communication considering statistical uptime
        t_comms = data_to_transfer / (inputs['R'] * uptime)
        outputs['t_comms'] = t_comms / 3600  # Convert to hours
        
        # Calculate energy consumption based on the time required to transmit data
        active_time = t_comms
        idle_time = (24 * 3600) - active_time  # 24 hours minus active time
        
        transmission_energy = inputs['P_peak'] * active_time
        idle_energy = inputs['P_idle'] * idle_time
        
        total_energy_24h = transmission_energy + idle_energy
        outputs['E_per_cycle'] = total_energy_24h / 3600  # Energy in Wh
        
        # 24-hour average power
        outputs['P_avg'] = total_energy_24h / (24 * 3600)  # Convert to 24-hour average power
        
        # Data transferred capability
        outputs['data_transferred'] = inputs['R'] * active_time * uptime / 8  # Convert to bytes
        
        print(f"\nPEARL Starlink Analysis:")
        print(f"Average Link Margin: {outputs['Mlink'][0]:.2f} dB")
        print(f"Average Power: {outputs['P_avg'][0]:.2f} W")
        print(f"Data transferred per cycle: {outputs['data_transferred'][0]/1e6:.2f} MB")

def phased_array_gain(theta, G0=33, max_scan_angle=np.deg2rad(60)):
    """
    Phased array antenna gain model for Starlink-type terminals - although weather is improtant it is not considered here
    
    Args:
        theta: Pointing angle from vertical (rad)
        G0: Maximum gain at broadside (dB)
        max_scan_angle: Maximum scanning angle (rad)
    """
    G0_linear = 10**(G0/10)
    
    #  cos(theta) scanning loss for phased arrays
    scan_loss = np.cos(theta)
    mask = np.abs(theta) > max_scan_angle
    scan_loss[mask] = 0
    
    return G0_linear * scan_loss
    
