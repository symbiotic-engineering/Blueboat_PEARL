import openmdao.api as om
import numpy as np
import pandas as pd
from pyDOE3 import lhs
from PEARLMDA import MDA

design_vars = {
    'support_length': (0, 1),
    'data_per_AUV': (0, 1),
    'ws': (0,1),
    'ls': (0, 1),
    'Bwh': (0,1),
    'E_AUV': (0,1),
    'Vt': (0,1),
    'percent_travel': (0 ,1.0)
}

n_samples = 2

# Sampling
X = lhs(len(design_vars), samples=n_samples)


results = []

for i, sample in enumerate(X):
    prob = om.Problem()
    prob.model = MDA()

    prob.model.set_input_defaults('support_length', val=0.583, units='m')     
    prob.model.set_input_defaults('data_per_AUV', val= 0.6)  
    prob.model.set_input_defaults('ws', val=1, units='m')
    prob.model.set_input_defaults('ls', val=1, units='m')
    prob.model.set_input_defaults('Bwh',val=0.444, units='W*h')
    prob.model.set_input_defaults('E_AUV',val=0.04, units="W*h")
    prob.model.set_input_defaults('Vt', val=0, units="m/s")
    prob.model.set_input_defaults('percent_travel', val=0.111)


    prob.setup()
    # Set design variables
    for j, var in enumerate(design_vars.keys()):
        prob.set_val(var, sample[j])
    prob.run_model()

    output = {var: sample[j] for j, var in enumerate(design_vars.keys())}
    output['cost'] = prob.get_val('cost')
    output['massCon'] = prob.get_val('massCon')
    output['GMtCon'] = prob.get_val('GMtCon')
    output['GMlCon'] = prob.get_val('GMlCon')
    output['net_power_marginCon'] = prob.get_val('net_power_marginCon')
    output['link_margin_dB'] = prob.get_val('link_margin_dB')
    output['propulsion_con'] = prob.get_val('propulsion_con')
    output['propulsion_con2'] = prob.get_val('propulsion_con2')
    output['slam_constraint'] = prob.get_val('slam_constraint')
    results.append(output)


    iteration = 0
    print(f"Variables Used:")

    xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
    xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])
    design_var_names = [
        'support_length',
        'data_per_AUV',
        'ws',
        'ls',
        'Bwh',
        'E_AUV',
        'Vt',
        'percent_travel']
    
    for dv in design_var_names:
        print(f"Scaled {dv}: {prob.get_val(dv)}")
        dv1 = prob.get_val(dv)*(xus[iteration]-xls[iteration])+xls[iteration]
        iteration = iteration+1
        print(f"Unscaled {dv}: {dv1}")
    print(f"Sample {i+1}/{n_samples} complete.")

# Save to CSV
df = pd.DataFrame(results)
df.to_csv('pearl_random_samples.csv', index=False)
print("Saved results to pearl_random_samples.csv") 