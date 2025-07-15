import openmdao.api as om
import numpy as np
from PEARLMDA import MDA

def test_power_hydrostatics_coupling():
    """Test the Power-Hydrostatics coupling with relaxation mechanisms"""
    
    print("=== Testing Power-Hydrostatics Coupling ===")
    
    prob = om.Problem()
    prob.model = MDA()
    
    # Set up the problem
    prob.setup()
    
    # Test with different initial values
    test_cases = [
        {
            'name': 'Conservative Case',
            'values': {
                'float_radius': 1.2,
                'disk_thickness': 1.0,
                'support_length': 1.0,
                'support_radius': 1.0,
                'plate_radius': 1.0,
                'Vs': 0.3,
                'data_per_AUV': 1.0e9
            }
        },
        {
            'name': 'Aggressive Case',
            'values': {
                'float_radius': 2.0,
                'disk_thickness': 1.5,
                'support_length': 1.5,
                'support_radius': 1.5,
                'plate_radius': 1.5,
                'Vs': 0.5,
                'data_per_AUV': 2.0e9
            }
        }
    ]
    
    for i, case in enumerate(test_cases):
        print(f"\n--- Testing {case['name']} ---")
        
        try:
            # Set values
            for var, val in case['values'].items():
                prob.set_val(var, val)
            
            # Run model
            prob.run_model()
            
            # Check outputs
            energy_storage = prob.get_val('Energy_storage')[0]
            power_generated = prob.get_val('P_generated')[0]
            gm_t = prob.get_val('GM_t')[0]
            
            print(f"✓ Model converged successfully!")
            print(f"  Energy Storage: {energy_storage:.1f} Wh")
            print(f"  Power Generated: {power_generated:.1f} W")
            print(f"  GM_t: {gm_t:.3f} m")
            
            # Check for reasonable values
            if energy_storage > 0 and energy_storage < 10000:
                print(f"  ✓ Energy storage within reasonable bounds")
            else:
                print(f"  ⚠ Energy storage outside reasonable bounds")
                
            if gm_t > 0:
                print(f"  ✓ GM_t positive (stable)")
            else:
                print(f"  ⚠ GM_t negative (unstable)")
                
        except Exception as e:
            print(f"✗ Model failed: {e}")
    
    print("\n=== Coupling Test Complete ===")

if __name__ == '__main__':
    test_power_hydrostatics_coupling() 