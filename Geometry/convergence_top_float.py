import logging
import numpy as np
import matplotlib.pyplot as plt
import capytaine as cpt
from capytaine.post_pro import rao
import meshmagick
from scipy.linalg import block_diag
import meshmagick.mesh as mm
import xarray as xr
from packaging import version
if version.parse(meshmagick.__version__) < version.parse('3.0'):
    import meshmagick.hydrostatics as hs
else:
    import meshmagick.hydrostatics_old as hs
from capytaine.io.xarray import separate_complex_values

D_f = 5# effective diameter of top float
t_f = 2 # thickness of top float
alpha = 0.5 # % of top float that is submerged
g = 9.81

N_s = 1 # number of column supports
D_s = 1 # diameter of column support(s)
t_s = 6 # length of column support
r_c = 2 # radius of circle that centerpoints of columns trace out if N_s >
1

D_d = 5 # effective diameter of damping plate
t_d = 0.5 # thickness of damping plate

tol = 1e-6 # tolerance to ensure top float submerged
mult = 2 # multiplier to distance columns away from top float to ensure


rho_structure = 650 # kg/m^3 average density of platform (voids and


######################
## Mesh generation ##
#####################
# This automatically generates the mesh from the design variables chosen


mass = rho_structure*np.pi*(t_d*(D_d/2)**2 + t_s*(D_s/2)**2 +
t_f*(D_f/2)**2)
rho_sw = 1023 #kg/m^3
## top float ##
r_f = D_f/2 # effective radius of top float
s_f = r_f/np.sqrt(3) # side length of top float hexagon
h_f = alpha*t_f # submerged thickness of top float


def make_cylinder(ratio):
    ratio=ratio
    r_f = ratio*1
    t_f = 1
    alpha = 0.5
    h_f = alpha*t_f
    tol = 1e-6
    body = cpt.VerticalCylinder(length=h_f, radius=r_f,  # Dimensions
    center=(0, 0,-h_f/2-tol),        # Position
    nr=int(5*r_f), nx=int(4*h_f), ntheta=int(20*r_f),   # Fineness of the mesh
    name = "body"+str(ratio))
    body.keep_immersed_part()
    body.add_all_rigid_body_dofs()
    #body.show()
    return body


bodies = [make_cylinder(n) for n in range(1,6,1)]


ratio = 0
for ratio in range(1,6,1):
    #create a hydrostatics body in Meshmagick
    hsd = hs.Hydrostatics(mm.Mesh(bodies[ratio-1].mesh.vertices,
        bodies[ratio-1].mesh.faces),
                      cog=(0,0,0),
                      rho_water=rho_sw,
                      grav=g).hs_data
    m = hsd['disp_mass']

    I = np.array([[hsd['Ixx'], -1*hsd['Ixy'], -1*hsd['Ixz']],
              [-1*hsd['Ixy'], hsd['Iyy'], -1*hsd['Iyz']],
              [-1*hsd['Ixz'], -1*hsd['Iyz'], hsd['Izz']]])
    M = block_diag(m,m,m,I)
    bodies[ratio-1].mass = bodies[ratio-1].add_dofs_labels_to_matrix(M)
    print(bodies[ratio-1].mass)
    print(ratio)
    print(bodies[ratio-1].name)

    # Hydrostatics
    kHS = block_diag(0,0,hsd['stiffness_matrix'],0)
    bodies[ratio-1].hydrostatic_stiffness = bodies[ratio-1].add_dofs_labels_to_matrix(kHS)
    #Body size, mesh size and frequency needs to get determined to avoid

    f = np.linspace(0.01, 4.4, 5)
    omega_range = f
    dof = "Heave"
    problems = [
    cpt.RadiationProblem(body=bodies[ratio-1], radiating_dof=dof, omega=omega,
        rho=rho_sw)
    for dof in bodies[ratio-1].dofs
    for omega in omega_range]

    problems += [
    cpt.DiffractionProblem(body=bodies[ratio-1], omega=omega, rho=rho_sw)
    for dof in bodies[ratio-1].dofs
    for omega in omega_range]

    # Water density, gravity and water depth have not been specified.
    # Default values are used.

    ###################
    ## Solve problem ##
    ###################
    # This uses BEMSolver to solve the problem(s) generated above

    # Solve all problems

    direct_linear_solver = cpt.BasicMatrixEngine(linear_solver='direct')
    solver = cpt.BEMSolver(engine=direct_linear_solver)
    results = [solver.solve(pb, keep_details = True) for pb in
    sorted(problems)]


    # Gather the computed added mass into a labelled array.
    data = cpt.assemble_dataset(results)



    #Calculate RAO from the assembled data
    data['rao'] = cpt.post_pro.rao(data)

    real_rao = data['rao'].to_numpy().real
    #each degree of freedom has one rao. And each omega has six rao for each

    print("RAO calculatedgit a")
    print(real_rao)
    dof1 = [f[3] for f in real_rao]
    plt.plot(omega_range,dof1, label = "ratio" + str(ratio) + ":1", marker = 'o')
    
    ratio+=1
    
plt.ylabel("RAO")
plt.xlabel("omega")
plt.legend()
plt.title("RAO vs omega for different D_f:t_f ratios in heave")
plt.show()





