import numpy as np
import matplotlib.pyplot as plt
import csv

def get_data(csv_path):
    """
    Load PVWatts hourly data from CSV and return as numpy array.
    """
    data = []
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            try:
                data.append([float(x) for x in row])
            except ValueError:
                continue
    return np.array(data)

def Rx(psi):
    """
    Roll rotation matrix (about X-axis) by angle psi (radians)
    """
    return np.array([
        [1, 0, 0],
        [0, np.cos(psi), -np.sin(psi)],
        [0, np.sin(psi), np.cos(psi)]
    ])

def Ry(chi):
    """
    Pitch rotation matrix (about Y-axis) by angle chi (radians)
    """
    return np.array([
        [np.cos(chi), 0, np.sin(chi)],
        [0, 1, 0],
        [-np.sin(chi), 0, np.cos(chi)]
    ])

def solar_power_with_motion(A_PV,roll_deg,pitch_deg):
    # Load irradiance data (beam + diffuse)
    pv_data = get_data("Power/pvwatts_hourly.csv")
    irradiance = pv_data[:, 3] + pv_data[:, 4]  # Beam + diffuse irradiance
    # Use a summer daytime window (e.g., 2000:4000)
    irradiance = irradiance[2000:4000]
    # Remove zero values (nighttime)
    irradiance = irradiance[irradiance > 0]
    avg_irradiance = np.mean(irradiance)
    print(f"Average summer daytime irradiance: {avg_irradiance:.1f} W/m^2")
    eta_PV = 0.18        # 18% efficiency
    # Assume the sun is directly overhead (n_sun = [0, 0, 1])
    n0 = np.array([0, 0, 1])  # Panel normal when platform is level

    roll_rad = np.deg2rad(roll_deg)
    pitch_rad = np.deg2rad(pitch_deg)
    Roll, Pitch = np.meshgrid(roll_rad, pitch_rad)
    effective_cos = np.zeros_like(Roll)

    for i in range(Roll.shape[0]):
        for j in range(Roll.shape[1]):
            psi = Roll[i, j]
            chi = Pitch[i, j]
            n_panel = Ry(chi) @ Rx(psi) @ n0
            effective_cos[i, j] = n_panel[2]  # Dot with [0,0,1]

    # Effective irradiance for each (roll, pitch)
    effective_irradiance = avg_irradiance * np.clip(effective_cos, 0, 1)
    SolarPV = A_PV * effective_irradiance * eta_PV

    # Plot the result
    plt.figure(figsize=(8, 6))
    cp = plt.contourf(roll_deg, pitch_deg, SolarPV, levels=30, cmap='viridis')
    plt.colorbar(cp, label='Solar Power Output (W)')
    plt.xlabel('Roll (deg)')
    plt.ylabel('Pitch (deg)')
    plt.title('Solar Power Output vs. Platform Roll and Pitch')
    plt.tight_layout()
    plt.savefig('solar_power_with_motion.png')
    plt.close()


