import numpy as np
import warnings

class SolarPowerManager:
    def __init__(self, eta_PV, t_op, starting_time, auv_connect_time,solperday):
        """
        Initialize solar power manager
        
        Parameters:
        -----------
        surface_area : float
            Total surface area available (m²)
        area_param : float
            Fraction of surface area usable for PV
        panel_power_density : float
            Panel power density under STC (W/m²)
        eta_PV : float
            PV panel efficiency
        """
        self.eta_PV = eta_PV
        self.t_op = t_op
        self.starting_time = starting_time
        self.auv_connect_time = auv_connect_time
        self.solperday = solperday

    def Rx(self, psi):
        return np.array([
            [1, 0, 0],
            [0, np.cos(psi), -np.sin(psi)],
            [0, np.sin(psi), np.cos(psi)]
        ])
        
    def Ry(self, chi):
        """
        Pitch rotation matrix (about Y-axis) by angle chi (radians)
        """
        return np.array([
            [np.cos(chi), 0, np.sin(chi)],
            [0, 1, 0],
            [-np.sin(chi), 0, np.cos(chi)]
        ])
    def compute_effective_cos(self, roll_vals, pitch_vals, degrees=True):
        if degrees:
            roll_vals = np.deg2rad(roll_vals)
            pitch_vals = np.deg2rad(pitch_vals)
        Roll, Pitch = np.meshgrid(roll_vals, pitch_vals)
        n0 = np.array([0, 0, 1])
        effective_cos = np.zeros_like(Roll)
        for i in range(Roll.shape[0]):
            for j in range(Roll.shape[1]):
                psi = Roll[i, j]
                chi = Pitch[i, j]
                n_panel = self.Ry(chi) @ self.Rx(psi) @ n0
                effective_cos[i, j] = n_panel[2]
        return np.clip(effective_cos, 0, 1)

    def apply_motion_effects(self, solar_power, roll_rms, pitch_rms):
        effective_cos = self.compute_effective_cos([roll_rms], [pitch_rms])
        power_factor = np.mean(effective_cos)
        self.adjusted_power = power =  solar_power * power_factor
        #print(f"Adjusted power factor: {power_factor:.3f}")
        return power


    def battery_energy_balance(self, surface_area, Bwh, base_load_24h, P_move, energy_to_charge, charging_hours, roll_rms, pitch_rms, transmission_energy, idle_energy, t_comms_hr):
        """
        Calculate battery energy balance over a given time period
        """
        hourly_base_load = base_load_24h / (self.t_op)
        hourly_move_load = P_move / (self.t_op-max(charging_hours, t_comms_hr))
        auv_load = energy_to_charge / (charging_hours)
        max_watts = self.solperday*surface_area*self.eta_PV
        auv_communication_load = transmission_energy / t_comms_hr
        auv_idle_load = idle_energy / (self.t_op - t_comms_hr)

                
        starting = int(np.real_if_close((10*self.starting_time)))
        ending   = int(np.real_if_close((10*self.starting_time + 10*self.t_op)))
        startingauv = int(np.real_if_close((10*self.auv_connect_time)))
        endingchargeauv = int(np.real_if_close((10*self.auv_connect_time + 10*charging_hours)))
        endingcommsauv = int(np.real_if_close((10*self.auv_connect_time + 10*t_comms_hr)))

        battery_energy = Bwh #initial conditions
        energy_solar = 0
        
        for time in range (starting, ending):
        #Solar charging (every hour, limited by battery capacity)
            t=1/10*time
            gauss = 685.4*np.exp(-((t-11.58)/4.714)**2)
            #print('gauss',gauss)
            adjusted_gauss = self.apply_motion_effects(gauss, roll_rms, pitch_rms)
            #print('adjusted_gauss:',adjusted_gauss)
            delta_energy = min(adjusted_gauss*surface_area*self.eta_PV, Bwh - battery_energy)
            if time >= startingauv and time < endingchargeauv and time < endingcommsauv:
                energy_used_W = hourly_base_load + auv_load + auv_communication_load
                #print('1 Energy used', energy_used_W)
            elif time >= startingauv and time < endingchargeauv and time >= endingcommsauv:
                energy_used_W = hourly_base_load + auv_load + auv_idle_load
                #print('2 Energy used', energy_used_W)
            elif time >= startingauv and time >= endingchargeauv and time < endingcommsauv:
                energy_used_W = hourly_base_load + auv_communication_load
                #print('3 Energy used', energy_used_W)
            else:
                energy_used_W = hourly_base_load + hourly_move_load + auv_idle_load
                #print('4 Energy used', energy_used_W)
        
            battery_energy = battery_energy + 1/10*delta_energy-1/10*energy_used_W
            energy_solar += 1/10*delta_energy
        
        energy_balance = battery_energy

        return max_watts, energy_balance, energy_solar

    