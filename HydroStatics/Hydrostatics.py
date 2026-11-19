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
        # Design variables
        self.add_input('support_length', val = 0.583, desc="Scale factor for support length")
        self.add_input('ws', val = 1, desc="Solar panel width")
        self.add_input('ls', val = 1, desc="Solar panel length")
        self.add_input('Bwh',val = 0.444, desc= "Wh battery")
        
        # Inputs from Geometry
        self.add_input('vertices', val = np.zeros((6920,3)))#np.zeros((4236,3)))#val=np.zeros((3831,3))) #val = np.zeros((10524,3)))#
        self.add_input('faces',  val=np.zeros((9608,4)))#np.zeros((6044,4)))#val=np.zeros((3876,4)))#val = np.zeros((18516,4)))
        self.add_input('cog_blueboat', val=np.zeros(3))
        self.add_input('cog_support', val=np.zeros(3))
        self.add_input('cog_payload', val=np.zeros(3))
        self.add_input('cog_box', val=np.zeros(3))

        #Parameters
        self.add_input('gravity', val=9.8, units="m/s**2")
        self.add_input('mass_per_solar', val=10.132, units='kg/m**2')
        self.add_input('other_mass', val=10, units='kg')
        self.add_input('BB_mass', val=14.5, units='kg', desc="Mass of blueboat")
        self.add_input('rho_fiber_glass', val=700, units='kg/m**3')
        self.add_input('rho_steel', val=2700, units="kg/m**3")
        self.add_input('rho_water', val=1023, units="kg/m**3")
        
        # Outputs without default values to allow exploration
        self.add_output('charging_box_mass', units="kg")
        self.add_output('support_mass', units="kg")
        self.add_output('all_mass', units="kg")
        self.add_output('bforce', units="N")
        self.add_output('S_w', units="m**2")
        self.add_output('GM_t', units='m', desc='Transversal metacentric height')
        self.add_output('GM_l', units='m', desc='Longitudinal metacentric height')
        self.add_output('zcorr')
        self.add_output('pearl_cog', shape=(3))
        self.add_output('inertia_matrix', shape=(3,3))
        self.add_output('stiffness_matrix', shape=(3,3), ref0=1e5, ref=1e7)
        self.add_output('hydro_cost', desc="Hydrostatics cost")      
        self.add_output('draft_height', desc="draft height")
        
        self.declare_partials(of="*",wrt="*",method='fd')
    def compute(self, inputs, outputs):
        print("=== Starting Hydrostatics Computation ===")

        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])

        support_length = inputs['support_length'][0]*(xus[0]-xls[0])+xls[0]
        ws = inputs['ws'][0]*(xus[2]-xls[2])+xls[2]
        ls = inputs['ls'][0]*(xus[3]-xls[3])+xls[3]
        Bwh = inputs['Bwh'][0]*(xus[4]-xls[4])+xls[4]
   

        #Calculate/unpack masses
        M_batt = Bwh*0.008 #Battery mass
        M_Solar = inputs['mass_per_solar'][0] * (ws*ls) #Solar panel mass
        M_other = inputs['other_mass'][0] #Miscellaneous mass
        M_BB = inputs['BB_mass'][0] #Mass of blueboat
        payload_mass = M_batt + M_Solar + M_other
        charging_box_mass = (0.22*0.22*0.18-np.pi*0.03**2*0.22)* inputs['rho_fiber_glass'][0]
        outputs['charging_box_mass'] = charging_box_mass
        support_volume = support_length*0.02**2 - support_length*0.01**2
        support_mass = support_volume * inputs['rho_fiber_glass'][0]
        outputs['support_mass'] = support_mass

        print(f"Mass Breakdown (with hollow structures):")
        print(f"- Battery mass: {M_batt:.1f} kg")
        print(f"- Solar panel mass: {M_Solar:.1f} kg")
        print(f"- Other mass: {M_other:.1f} kg")
        print(f"- Blueboat mass: {M_BB:.1f} kg")
        print(f"- Support mass: {support_mass:.1f} kg")
        print(f"- Charging box mass: {charging_box_mass:.1f} kg")
        print(f"- Payload Mass: {payload_mass} kg")
            
        cog_blueboat = inputs['cog_blueboat']
        cog_support = inputs['cog_support']
        cog_payload = inputs['cog_payload']
        cog_box = inputs['cog_box']
            
        all_cog = (cog_blueboat*M_BB) + (cog_box*charging_box_mass) + (cog_support*support_mass) + (cog_payload*payload_mass)
        all_mass = float(M_BB + support_mass + charging_box_mass + payload_mass)
        outputs['all_mass'] = all_mass
        pearl_cog = all_cog/all_mass
        print(f"Total Mass: {all_mass} kg")
        print(f"Center of Gravity before correction: {pearl_cog}")
            
            #MESHMAGICK HYDROSTATICS
        mesh = mm.mesh.Mesh(inputs['vertices'], inputs['faces']) #Build mesh
        meshcapy = cpt.Mesh(inputs['vertices'], inputs['faces']) #save the mesh to a file
        body = cpt.FloatingBody(meshcapy) #build floating body
        try:
            z_corr = hs.displacement_equilibrium(mesh, disp_tons=all_mass/1000, cog=pearl_cog, verbose=True, grav=9.8, rho_water=1023)
            print(f"Z-correction from displacement equilibrium: {z_corr}")
            hsd = hs.compute_hydrostatics(mesh, cog=pearl_cog, z_corr=z_corr, rho_water=1023, grav=9.8)
            outputs['draft_height'] = hsd['draught']
            outputs['GM_t'] = hsd['transversal_metacentric_height']
            outputs['GM_l'] = hsd['longitudinal_metacentric_height']
                
            # Set other outputs from hsd
            outputs['bforce'] = hsd['disp_mass'] * inputs['gravity']
            outputs['S_w'] = hsd['wet_surface_area']
            outputs['zcorr'] = z_corr
            outputs['pearl_cog'] = pearl_cog
            outputs['inertia_matrix'] = np.array([[hsd['Ixx'], hsd['Ixy'], hsd['Ixz']],
                                                   [hsd['Ixy'], hsd['Iyy'], hsd['Iyz']],
                                                   [hsd['Ixz'], hsd['Iyz'], hsd['Izz']]])
            outputs['stiffness_matrix'] = hsd['stiffness_matrix']
            print("HSD SUCCESS!!!!!!!!!!!!!!!!!!!!!!!")
                
        except Exception as e:
            print(f"Warning: Hydrostatics computation failed: {str(e)}")
            # Return less severely penalized values
            outputs["hydro_cost"] = 1 
        print("=== Hydrostatics Computation Completed ===")
            
#Hydrostatics should calcualte natural periods of heave and pitch...the difference should be maximized http://www.diva-portal.org/smash/get/diva2:1148158/FULLTEXT01.pdf