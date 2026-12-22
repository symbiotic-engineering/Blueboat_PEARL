
from Geometry.geom_utils import *
from openmdao.api import  ExplicitComponent
import numpy as np
from BASEPEARL import * 

class Geometry(ExplicitComponent):
    """Take in the input geometry represented as mesh after getting perturbed or changed dimension and use meshmagick 
    for hydrostatics ability. Getting hydrostatics property of the mesh and use the same clipped mesh to calcualte the hydrodynamic forces """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Geometry,self).__init__(**kwargs)
        self.derivative_method = derivative_method
    
    def setup(self):
        # Design variables
        self.add_input('support_length', val=0.583, desc="Support length")
        #Parameters for the geometry

        # Outputs (keep units)
        self.add_output('cog_blueboat', val=np.zeros(3))
        self.add_output('cog_support', val=np.zeros(3))
        self.add_output('cog_box',val=np.zeros(3))
        self.add_output('cog_payload', val=np.zeros(3))
        self.add_output('Surface_Area', units="m**2", ref=100)
        self.add_output('support_area', units="m**2", ref=100)
        self.add_output('vertices', val = np.zeros((6920,3)))
        self.add_output('faces',  val= np.zeros((9608,4)))

        #self.declare_partials(of="*",wrt="*",method='fd')
    
    def compute(self, inputs, outputs):
        print("=== Starting Geometry Creation ===")
        
        # Calculate actual dimensions from scaling factors

        xls=np.array([0.56,0.5e9,0.1,0.1,150,250,0.1,0.01])
        xus= np.array([0.8,3e9,1.2,1.4,1500,1500,0.6,1.0])

        support_length = inputs['support_length'][0]*(xus[0]-xls[0])+xls[0]
        
        print(f"\nActual Dimensions in Geometry:")
        print(f"Scaled Support length: {inputs['support_length'][0]:.2f} m")
        print(f"Support length: {support_length:.2f} m")
        
        tol = 1e-5

        # Load all three meshes
        bb_lp_mesh_load = cpt.load_mesh("leftstraightpontoon.stl")
        bb_rp_mesh_load = cpt.load_mesh("rightstraightpontoon.stl")
        charger_mesh_load = cpt.load_mesh("ChargerBox.stl")
        # Convert units from mm to m
        bb_lp_mesh_load.vertices *=0.001
        bb_rp_mesh_load.vertices *=0.001
        charger_mesh_load.vertices *=0.001

        print(f"All meshes loaded")
        #Translation Distances (based on original mesh positions and desired final positions)
        lxpos = 0.001*(-550)
        lypos = 0
        lzpos = 0.001*(-567.49)
        rxpos = 0.001*(-550)
        rypos = 0
        rzpos = 0.001*(-567.49)


        #Left Pontoon Mesh Rotation & Translation
        bb_lp_tx = bb_lp_mesh_load.translate_x(lxpos)
        bb_lp_ty = bb_lp_tx.translate_y(lypos)
        bb_lp_tz = bb_lp_ty.translate_z(lzpos)
        bb_lp_mesh = bb_lp_tz #Rename for clarity

        #Right Pontoon Mesh Rotation & Translation
        bb_rp_tz = bb_rp_mesh_load
        bb_rp_tx = bb_rp_mesh_load.translate_x(rxpos)
        bb_rp_ty = bb_rp_tx.translate_y(rypos)
        bb_rp_tz = bb_rp_ty.translate_z(rzpos)
        bb_rp_mesh = bb_rp_tz #Rename for clarity

        print('Pontoon meshes oriented')        

        #Lid generation for both pontoons to ensure they are watertight
        lid_mesh_l = bb_lp_mesh.generate_lid(faces_max_radius=20.0)
        lid_mesh_r = bb_rp_mesh.generate_lid(faces_max_radius=20.0)
        print("Left lid faces:", lid_mesh_l.nb_faces, ", and Right lid faces:", lid_mesh_r.nb_faces)

        # Build the complete floating body meshes with lids
        blueboat_lp = cpt.FloatingBody(mesh=bb_lp_mesh,lid_mesh=lid_mesh_l)
        blueboat_rp = cpt.FloatingBody(mesh=bb_rp_mesh,lid_mesh=lid_mesh_r)
        blueboat_lp = blueboat_lp.mesh
        blueboat_rp = blueboat_rp.mesh
        print("Lids added to pontoon meshes")

        #Configure & rotate pontoons
        premadebodyMesh = blueboat_lp + blueboat_rp
        premadebodyMesh = premadebodyMesh.rotate(cpt.Axis(np.array([1, 0, 0])),np.pi / 2)

        #Create support structure meshes
        supportz_center = -0.5*support_length+premadebodyMesh.vertices.max(axis=0)[2]

        vsupport1= cpt.mesh_parallelepiped(size=(0.02, 0.02, support_length), center=(-0.120,-0.120,supportz_center), resolution=(20, 10, 5))
        vsupport2= cpt.mesh_parallelepiped(size=(0.02, 0.02, support_length), center=(-0.120,0.120,supportz_center), resolution=(20, 10, 5))
        vsupport3= cpt.mesh_parallelepiped(size=(0.02, 0.02, support_length), center=(0.120,-0.120,supportz_center), resolution=(20, 10, 5))
        vsupport4= cpt.mesh_parallelepiped(size=(0.02, 0.02, support_length), center=(0.120,0.120,supportz_center), resolution=(20, 10, 5))
        hsupport1= cpt.mesh_parallelepiped(size=(0.22, 0.02, 0.02), center=(0,-0.120,supportz_center), resolution=(20, 10, 5))
        hsupport2= cpt.mesh_parallelepiped(size=(0.22, 0.02, 0.02), center=(0, 0.120,supportz_center), resolution=(20, 10, 5))
        print("Support meshes built")   

        #Find translation needed for charger
        min_z_v = vsupport1.vertices[:, 2].min()
        min_z_c = charger_mesh_load.vertices[:, 2].min()
        dz = min_z_v - min_z_c

        #Translation for charger
        charger_movedy = charger_mesh_load.translate_y(-0.09)
        charger_movedz= charger_movedy.translate_z(dz)
        print("Charger oriented")

        #Configure entire vehicle
        bodyMesh = premadebodyMesh + charger_movedz + vsupport1 + vsupport2 + vsupport3 + vsupport4 + hsupport1 + hsupport2     

        #Translate so boat is centered at 0 and at water surface
        max_z_bm = bodyMesh.vertices[:, 2].max()
        dz =  -max_z_bm + 0.0936
        bodyMesh = bodyMesh.merged()
        bodyMesh = bodyMesh.translate_z(dz)
        bodyMesh = bodyMesh.translate_y(0.03251)


        print("Full mesh built")

        #Uncomment this to visualize the final mesh in a 3D viewer
        #bodyMesh.show()

        support_area = 2*(support_length-blueboat_rp.vertices.max(axis=0)[2])*0.02
        frontal_area_charger = (0.220*0.180-np.pi*0.030**2)
        frontal_area_blueboat = 0.03324
        Surface_Area = frontal_area_blueboat + support_area + frontal_area_charger


        cog_blueboat = np.array([0,0,0])
        cog_support = np.array([0,0,supportz_center])
        cog_box = np.array([0,0,bodyMesh.vertices[:, 2].min() + 0.09])
        cog_payload = np.array([0,0,bodyMesh.vertices[:, 2].max()])
        print("COGs calculated")

        outputs['cog_blueboat'] = cog_blueboat
        outputs['cog_support'] = cog_support
        outputs['cog_box'] = cog_box
        outputs['cog_payload'] = cog_payload
        outputs['Surface_Area'] = Surface_Area
        outputs['support_area'] = support_area
        outputs['vertices'] = bodyMesh.vertices
        outputs['faces'] = bodyMesh.faces

    def setup_partials(self):
        self.declare_partials('cog_support',['support_length'],method='fd',step=1e-7)
        self.declare_partials('cog_box',['support_length'],method='fd',step=1e-7)
        self.declare_partials('cog_support',['support_length'],method='fd',step=1e-7) 
        self.declare_partials('Surface_Area',['support_length'],method = 'fd',step = 1e-7)
        self.declare_partials('support_area',['support_length'],method='fd',step=1e-7)
        self.declare_partials('vertices',['support_length'],dependent = False) #lets not do fd with these outputs..we are just passing them to other components
        self.declare_partials('faces',['support_length'], dependent = False)




