import openmdao.api as om
import numpy as np
import pandas as pd
from pyDOE3 import lhs
from PEARLMDA import MDA

design_vars = {
    'float_radius': (1.0, 2.5),
    'disk_thickness': (0.2, 2.5),
    'support_length': (0.2, 2.5),
    'support_radius': (0.1, 2.5),
    'plate_radius': (0.5, 2.0),
    'Vs': (0.1, 0.6),
    'data_per_AUV': (0.5e9, 3e9)
}

n_samples = 10

# Sampling
X = lhs(len(design_vars), samples=n_samples)
bounds = np.array(list(design_vars.values()))
samples = X * (bounds[:,1] - bounds[:,0]) + bounds[:,0]

results = []

for i, sample in enumerate(samples):
    prob = om.Problem()
    prob.model = MDA()
    prob.setup()
    # Set design variables
    for j, var in enumerate(design_vars.keys()):
        prob.set_val(var, sample[j])
    prob.run_model()

    output = {var: sample[j] for j, var in enumerate(design_vars.keys())}
    output['cost'] = prob.get_val('cost')
    output['P_generated'] = prob.get_val('P_generated')
    output['Energy_storage'] = prob.get_val('Energy_storage')
    output['uptime'] = prob.get_val('uptime')
    output['t_comms'] = prob.get_val('t_comms')
    output['data_transferred'] = prob.get_val('data_transferred')
    output['GM_t'] = prob.get_val('GM_t')
    output['GM'] = prob.get_val('GM')
    output['slam_constraint'] = prob.get_val('slam_constraint')
    results.append(output)
    print(f"Sample {i+1}/{n_samples} complete.")

# Save to CSV
df = pd.DataFrame(results)
df.to_csv('pearl_random_samples.csv', index=False)
print("Saved results to pearl_random_samples.csv") 