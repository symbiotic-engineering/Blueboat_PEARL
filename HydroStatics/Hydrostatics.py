import openmdao.api as om
from Geometry.geom_utils import *
from openmdao.api import  ExplicitComponent
import numpy as np
import meshmagick.hydrostatics as hs
import meshmagick as mm
from BASEPEARL import *  # Import base dimensions


class Hydrostatics(ExplicitComponent):
    """Take in the input geometry represented as mesh after getting perturbed or changed dimension and use meshmagick 
    for hydrostatics ability. 
    
    Getting hydrostatics property of the mesh and use the same clipped mesh to calcualte the hydrodynamic forces """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Hydrostatics,self).__init__(**kwargs)
        

    def setup(self):
        # Design variables as scaling factors (dimensionless)
        self.add_input('float_radius', desc="Scale factor for float radius")
        self.add_input('disk_thickness', desc="Scale factor for disk thickness")
        self.add_input('support_length', desc="Scale factor for support length")
        self.add_input('support_radius', desc="Scale factor for support radius")
        self.add_input('plate_radius', desc="Scale factor for plate radius")
        
        # Other inputs (keep units)
        self.add_input('vertices', val=np.zeros((3831,3)))
        self.add_input('faces', val=np.zeros((3876,4)))
        self.add_input('Ms', val=10.0, units="kg")
        self.add_input('gravity', val=9.8, units="m/s**2")
        self.add_input('Energy_storage', val=1200., units="W*h")
        self.add_input('m_Batt', val=200, units="W*h/kg")
        self.add_input('mass_per_solar', val=10.132, units='kg/m**2')
        self.add_input('other_mass', val=10, units='kg')
        self.add_input('area_param', val=0.95)  # dimensionless
        self.add_input('rho_fiber_glass', val=700, units='kg/m**3')
        self.add_input('rho_steel', val=2700, units="kg/m**3")
        self.add_input('rho_water', val=1023, units="kg/m**3")
        self.add_input('wall_thickness', val=0.01, units='m')
        self.add_input('plate_thickness', val=0.02, units='m')
        
        # Outputs without default values to allow exploration
        self.add_output('bforce', units="N")
        self.add_output('S_w', units="m**2")
        self.add_output('GM', units="m")
        self.add_output('GM_t', units='m', desc='Transversal metacentric height')
        self.add_output('GM_l', units='m', desc='Longitudinal metacentric height')
        self.add_output('zcorr')
        self.add_output('pearl_cog', shape=(3,))
        self.add_output('draft_height', desc="draft height")
        self.add_output('inertiaMatrix', shape=(3,3))
        self.add_output('stiffness_matrix', shape=(3,3), ref0=1e5, ref=1e7)
        self.add_output('K33', desc="Heave stiffness", units="N/m")
        self.add_output('K44', desc="Roll stiffness", units="N*m")
        self.add_output('K55', desc="Pitch stiffness", units="N*m")
        self.add_output('I44', desc="Roll moment of inertia", units="kg*m**2")
        self.add_output('I55', desc="Pitch moment of inertia", units="kg*m**2")
        self.add_output('top_mass', desc="Top mass", units="kg")
        self.add_output('support_mass', desc="Support mass", units="kg")
        self.add_output('damping_plate_mass', desc="Damping plate mass", units="kg")

    def compute(self, inputs, outputs):
        try:
            print("=== Starting Hydrostatics Computation ===")
            
            # Calculate actual dimensions from scaling factors
            float_radius = base_float_radius * inputs['float_radius'][0]  # Fixed
            disk_thickness = base_disk_thickness * inputs['disk_thickness'][0]
            support_length = base_support_length * inputs['support_length'][0]
            support_radius = base_support_radius * inputs['support_radius'][0]
            plate_radius = base_plate_radius * inputs['plate_radius'][0]
            
            
            wall_thickness = inputs['wall_thickness'][0]
            plate_thickness = inputs['plate_thickness'][0]
            
            Rc = float_radius
            AUV_mass = 40  # kg
            m_Batt = inputs['m_Batt'][0]
            
            if abs(m_Batt) < 1e-10:
                print("Warning: Battery specific energy too close to zero")
                m_Batt = 1e-6
                
            M_batt = inputs['Energy_storage'][0]/m_Batt
            print(f"Energy Storage: {inputs['Energy_storage'][0]} Wh")
            print(f"Battery Specific Energy: {m_Batt} Wh/kg")
            print(f"Calculated Battery Mass: {M_batt} kg")
            
            M_Solar = inputs['mass_per_solar'][0] * (inputs['area_param'][0] * np.pi * Rc**2)
            M_other = inputs['other_mass'][0]
            
            # 1. Top float mass (hollow cylinder)
            float_wall_area = 2 * np.pi * float_radius * disk_thickness  # Cylindrical wall area
            float_bottom_area = np.pi * float_radius**2  # Bottom circular area
            float_wall_volume = float_wall_area * wall_thickness  # Volume of walls
            float_bottom_volume = float_bottom_area * wall_thickness  # Volume of bottom plate
            top_mass = (float_wall_volume + float_bottom_volume) * inputs['rho_fiber_glass'][0]
            outputs['top_mass'] = top_mass
            
            # 2. Support structure (hollow tube)
            support_outer_area = 2 * np.pi * support_radius * support_length
            support_volume = support_outer_area * wall_thickness
            support_mass = support_volume * inputs['rho_fiber_glass'][0]
            outputs['support_mass'] = support_mass

            
            # 3. Damping plate (solid thin plate)
            damping_plate_mass = np.pi * (plate_radius**2)* plate_thickness * inputs['rho_steel'][0]
            outputs['damping_plate_mass'] = damping_plate_mass
            
            print(f"Mass Breakdown (with hollow structures):")
            print(f"- Float mass: {top_mass:.1f} kg")
            print(f"  * Wall volume: {float_wall_volume:.3f} m³")
            print(f"  * Bottom plate volume: {float_bottom_volume:.3f} m³")
            print(f"- Support mass: {support_mass:.1f} kg")
            print(f"  * Support wall volume: {support_volume:.3f} m³")
            print(f"- Damping plate mass: {damping_plate_mass:.1f} kg")
            
            payload_mass = M_batt + M_Solar + M_other
            print(f"- Payload Mass: {payload_mass} kg")
            
            cog_top = np.array([0,0,0])
            cog_plate = np.array([0,0,-support_length])
            cog_support = np.array([0,0,-support_length/2])
            cog_payload = np.array([0,0,0.01])
            
            all_cog = (cog_top*top_mass) + (cog_plate*damping_plate_mass) + (cog_support*(AUV_mass+support_mass)) + (cog_payload*payload_mass)
            all_mass = float(top_mass + support_mass + damping_plate_mass + payload_mass + AUV_mass)
            
            print(f"Total Mass: {all_mass} kg")
            print(f"Center of Gravity before correction: {all_cog/all_mass}")
            
            pearl_cog = all_cog/all_mass
            mesh = mm.mesh.Mesh(inputs['vertices'], inputs['faces'])

            #save the mesh to a file
            meshcapy = cpt.Mesh(inputs['vertices'], inputs['faces'])
            body = cpt.FloatingBody(meshcapy)
            # body.show_matplotlib()
            # plt.savefig("Plots/mesh.png")
            # plt.close()
            try:
                z_corr = hs.displacement_equilibrium(mesh, disp_tons=all_mass/1000, cog=pearl_cog, verbose=True, grav=9.8, rho_water=1023)
                print(f"Z-correction from displacement equilibrium: {z_corr}")
            except Exception as e:
                print(f"Warning: Displacement equilibrium failed: {str(e)}")
                z_corr = 0.0
                # Continue without raising error
            
            try:
                hsd = hs.compute_hydrostatics(mesh, cog=pearl_cog, z_corr=z_corr, rho_water=1023, grav=9.8)
                outputs['draft_height'] = hsd['draught']
                outputs['GM_t'] = hsd['transversal_metacentric_height']
                outputs['GM_l'] = hsd['longitudinal_metacentric_height']
                
                # Set other outputs from hsd
                outputs['bforce'] = hsd['disp_mass'] * inputs['gravity']
                outputs['S_w'] = hsd['wet_surface_area']
                outputs['GM'] = hsd['longitudinal_metacentric_height']
                outputs['zcorr'] = z_corr
                outputs['pearl_cog'] = pearl_cog
                outputs['inertiaMatrix'] = np.array([[hsd['Ixx'], hsd['Ixy'], hsd['Ixz']],
                                                   [hsd['Ixy'], hsd['Iyy'], hsd['Iyz']],
                                                   [hsd['Ixz'], hsd['Iyz'], hsd['Izz']]])
                outputs['stiffness_matrix'] = hsd['stiffness_matrix']
                
            except Exception as e:
                print(f"Warning: Hydrostatics computation failed: {str(e)}")
                # Return less severely penalized values
                outputs['bforce'] = all_mass * inputs['gravity'] * 1.1  # 10% penalty
                outputs['S_w'] = np.pi * float_radius * support_length
                outputs['GM'] = -0.1  # Neutral stability
                outputs['GM_t'] = -0.1
                outputs['GM_l'] = -0.1
                outputs['zcorr'] = z_corr
                outputs['pearl_cog'] = pearl_cog
                outputs['inertiaMatrix'] = np.eye(6) * all_mass
                outputs['stiffness_matrix'] = np.eye(3) * 1e4  # Reduced stiffness
                
                # More reasonable fallback values
                outputs['K33'] = 1e4
                outputs['K44'] = 1e4
                outputs['K55'] = 1e4
                outputs['I44'] = all_mass * (float_radius**2) / 2
                outputs['I55'] = all_mass * (float_radius**2) / 2
                
                # Continue without raising error
            
            if hsd['transversal_metacentric_height'] < 0. or hsd['longitudinal_metacentric_height'] < 0.:
                print(f"Warning: Hydrostatically unstable design - GM_t={hsd['transversal_metacentric_height']}, GM_l={hsd['longitudinal_metacentric_height']}")
                # Don't raise error, just let the optimization handle the poor values?
            
            print("=== Hydrostatics Computation Completed ===")
            
        except Exception as e:
            print(f"Warning: Unhandled exception in Hydrostatics: {str(e)}")
            # Provide less extreme fallback values
            outputs['bforce'] = all_mass * inputs['gravity'] * 1.1
            outputs['S_w'] = np.pi * float_radius * support_length
            outputs['GM'] = 0.0
            outputs['zcorr'] = 0.0
            outputs['pearl_cog'] = np.array([0., 0., 0.])
            outputs['inertiaMatrix'] = np.eye(6) * all_mass
            outputs['stiffness_matrix'] = np.eye(3) * 1e4

    def setup_partials(self):
        self.declare_partials("bforce",["support_radius","support_length",'float_radius','plate_radius'],method = 'fd',step = 1e-6)
        self.declare_partials("S_w",["support_radius","support_length",'float_radius','plate_radius'],method = 'fd',step = 1e-6)
        self.declare_partials("GM",["support_radius","support_length",'float_radius','plate_radius'],method = 'fd',step = 1e-6)
        
       
        vars_list = ["support_radius","support_length",'float_radius','plate_radius']
        for var in vars_list:
            self.declare_partials("K33", var, method='fd', step=1e-6)
            self.declare_partials("K44", var, method='fd', step=1e-6)
            self.declare_partials("K55", var, method='fd', step=1e-6)
            self.declare_partials("I44", var, method='fd', step=1e-6)
            self.declare_partials("I55", var, method='fd', step=1e-6)






#Hydrostatics should calcualte natural periods of heave and pitch...the difference should be maximized http://www.diva-portal.org/smash/get/diva2:1148158/FULLTEXT01.pdf