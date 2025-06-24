
from Geometry.geom_utils import *
from openmdao.api import  ExplicitComponent
import numpy as np
from BASEPEARL import *  # Import base dimensions

class Geometry(ExplicitComponent):
    """Take in the input geometry represented as mesh after getting perturbed or changed dimension and use meshmagick 
    for hydrostatics ability. Getting hydrostatics property of the mesh and use the same clipped mesh to calcualte the hydrodynamic forces """
    def __init__(self,derivative_method = 'fd', **kwargs):
        super(Geometry,self).__init__(**kwargs)
        self.derivative_method = derivative_method
    
    def setup(self):
        # Design variables as scaling factors (dimensionless)
        self.add_input('float_radius', val=1.0, desc="Scale factor for float radius")
        self.add_input('support_length', val=0.95, desc="Scale factor for support length")
        self.add_input('support_radius', val=0.4, desc="Scale factor for support radius")
        self.add_input('plate_radius', val=0.5, desc="Scale factor for plate radius")
        self.add_input('disk_thickness', val=0.8, desc="Scale factor for disk thickness")

        # Outputs (keep units)
        self.add_output('all_mass', units="kg")
        self.add_output('Surface_Area', units="m**2", ref=100)
        self.add_output('support_area', units="m**2", ref=100)
        self.add_output('dampplate_area', units="m**2", ref=100)
        self.add_output('vertices', val=np.zeros((3831,3)))
        self.add_output('faces', val=np.zeros((3876,4)))
        self.add_output('cog', val=np.zeros(3))
      

    def compute(self, inputs, outputs):
        print("=== Starting Geometry Creation ===")
        
        # Calculate actual dimensions from scaling factors
        float_radius = base_float_radius * inputs['float_radius'][0]  # Fixed
        support_length = base_support_length * inputs['support_length'][0]
        support_radius = base_support_radius * inputs['support_radius'][0]
        plate_radius = base_plate_radius * inputs['plate_radius'][0]
        disk_thickness = base_disk_thickness * inputs['disk_thickness'][0]
        
        print(f"\nActual Dimensions in Geometry:")
        print(f"Float radius: {float_radius:.2f} m (scale: {inputs['float_radius'][0]:.2f})")
        print(f"Support length: {support_length:.2f} m (scale: {inputs['support_length'][0]:.2f})")
        print(f"Support radius: {support_radius:.2f} m (scale: {inputs['support_radius'][0]:.2f})")
        print(f"Plate radius: {plate_radius:.2f} m (scale: {inputs['plate_radius'][0]:.2f})")
        print(f"Disk thickness: {disk_thickness:.2f} m (scale: {inputs['disk_thickness'][0]:.2f})")
        
        Rc = float_radius
        AUV_mass = 40  # kg
        cog_top = np.array([0,0,0])
        cog_plate = np.array([0,0,-support_length])
        cog_support = np.array([0,0,-support_length/2])
        cog_payload = np.array([0,0,0.01])
        
        top_float = generate_disk(disk_thickness, float_radius, cog_top) #ellipsoid?
        damping_plate = generate_dampplate(plate_radius, cog_plate)
        tol = 1e-5

        support = generate_support(support_radius, disk_thickness, support_length, cog_support)
        support.translate_z(tol)
        damping_plate.translate_z(1e-5)
        bodyMesh = top_float + damping_plate + support
        
        outputs['Surface_Area'] = np.pi * float_radius**2
        outputs['support_area'] = np.pi * support_radius**2
        outputs['dampplate_area'] = np.pi * plate_radius**2
        outputs['vertices'] = bodyMesh.vertices
        outputs['faces'] = bodyMesh.faces

    def setup_partials(self):
        self.declare_partials("Surface_Area",['float_radius'],method = 'fd',step = 1e-7)
        self.declare_partials('vertices',['support_radius','float_radius'],dependent = False) #lets not do fd with these outputs..we are just passing them to other components
        self.declare_partials('faces',['support_radius','float_radius'], dependent = False)







