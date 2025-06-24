import os
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D plotting
import capytaine as cpt
from Geometry.utils import * #oceanwaves package file
from capytaine.meshes.predefined import mesh_vertical_cylinder as VerticalCylinder

#timing function
def timer_func(func):
	# This function shows the execution time of 
	# the function object passed
	def wrap_func(*args, **kwargs):
		t1 = time.time()
		result = func(*args, **kwargs)
		t2 = time.time()
		with open("Output.txt", "a") as text_file:
			text_file.write(f'TIMING INFO : Function {func.__name__!r} executed in {(t2-t1):.4f}s\n')
		return result
	return wrap_func


def generate_cylinder(h,d,centre):
    r_f = d/2
    t_f = 1
    alpha = 0.5
    h_f = h
    tol = 1e-6
    sd = -0.5 # submerged 
    body = cpt.HorizontalCylinder(length=h_f, radius=r_f,  # Dimensions
    center=centre,        # Position   # Fineness of the mesh
    name = "body")
    #if using only for one cylinder, need to add the body dofs here but for pontoon hexagon don't
    # body = body.keep_immersed_part()
    # body.add_all_rigid_body_dofs()
    #body.show()
    return body


#predefined bodies do not have mass bt 
#MESH refinement : maximum λ/8 should be
# enough to obtain accurate hydrodynamic forces. Nevertheless, since the method
# is based on numerical simulations that are highly dependent on the length
# of the panel, it is worth to demonstrate that indeed the λ/8 limit guarantees
# accurate resu
#Another strategy to reduce the number of hydrodynamic simulation is to get the optimal result from the coarse mesh based optimization and use it as a starting initial point for finer mesh based optimization.
#27_38_32
def generate_disk(t_f,r_f,centre):
	body = VerticalCylinder(length = t_f, radius = r_f,center = centre,   #
        resolution = (30,17,16)
        ) #resolution * r_f for mesh convergence 
	return body

def generate_dampplate(r,centre):
	body = VerticalCylinder(length = 0.1,radius = r,center =centre ,resolution = (30,17,16)) #center is cog 
	return body
def generate_support(r,tf,ld,centre):
	body = VerticalCylinder(length =ld ,radius = r,center = centre ,
          resolution = (30,17,16)
        )
	return body





def jonswap_spectrum(f, Tp, Hs, gamma=None):
	#shamelessly copied from https://github.com/MHKiT-Software/MHKiT-Python/blob/master/mhkit/wave/resource.py
    """
    Calculates JONSWAP Spectrum from IEC TS 62600-2 ED2 Annex C.2 (2019)
    Parameters
    ------------
    f: numpy array
        Frequency [Hz]
    Tp: float/int
        Peak period [s]
    Hs: float/int
        Significant wave height [m]
    gamma: float (optional)
        Gamma
    Returns
    ---------
    S: pandas DataFrame
        Spectral density [m^2/Hz] indexed frequency [Hz]
    """

    try:
        f = np.array(f)
    except:
        pass
    assert isinstance(f, np.ndarray), 'f must be of type np.ndarray'
    assert isinstance(Tp, (int,float)), 'Tp must be of type int or float'
    assert isinstance(Hs, (int,float)), 'Hs must be of type int or float'
    assert isinstance(gamma, (int,float, type(None))), \
        'gamma must be of type int or float'

    f.sort()
    B_PM = (5/4)*(1/Tp)**4
    A_PM = B_PM*(Hs/2)**2
    S_f  = A_PM*f**(-5)*np.exp(-B_PM*f**(-4))

    if not gamma:
        TpsqrtHs = Tp/np.sqrt(Hs);
        if TpsqrtHs <= 3.6:
            gamma = 5;
        elif TpsqrtHs > 5:
            gamma = 1;
        else:
            gamma = np.exp(5.75 - 1.15*TpsqrtHs);

    # Cutoff frequencies for gamma function
    siga = 0.07
    sigb = 0.09

    fp = 1/Tp # peak frequency
    lind = np.where(f<=fp)
    hind = np.where(f>fp)
    Gf = np.zeros(f.shape)
    Gf[lind] = gamma**np.exp(-(f[lind]-fp)**2/(2*siga**2*fp**2))
    Gf[hind] = gamma**np.exp(-(f[hind]-fp)**2/(2*sigb**2*fp**2))
    C = 1- 0.287*np.log(gamma)
    Sf = C*S_f*Gf
    # print(f"SF{Sf}")
    # col_name = 'JONSWAP ('+str(Hs)+'m,'+str(Tp)+'s)'
    # S = pd.DataFrame(Sf, index=f, columns=[col_name])
    #S.to_csv('Reports/jonswap.csv')

    return Sf


def pierson_moskowitz_spectrum(f, Tp, Hs):
    """
    Calculates Pierson-Moskowitz Spectrum from IEC TS 62600-2 ED2 Annex C.2 (2019)
	#copied from https://mhkit-software.github.io/MHKiT/_modules/mhkit/wave/resource.html#pierson_moskowitz_spectrum
    Parameters
    ------------
    f: numpy array
        Frequency [Hz]
    Tp: float/int
        Peak period [s]
    Hs: float/int
        Significant wave height [m]

    Returns
    ---------
    S: pandas DataFrame
        Spectral density [m^2/Hz] indexed frequency [Hz]

    """
    try:
        f = np.array(f)
    except:
        pass
    assert isinstance(f, np.ndarray), 'f must be of type np.ndarray'
    assert isinstance(Tp, (int,float)), 'Tp must be of type int or float'
    assert isinstance(Hs, (int,float)), 'Hs must be of type int or float'

    f.sort()
    B_PM = (5/4)*(1/Tp)**4
    A_PM = B_PM*(Hs/2)**2
    Sf  = A_PM*f**(-5)*np.exp(-B_PM*f**(-4))

    col_name = 'Pierson-Moskowitz ('+str(Tp)+'s)'
    S = pd.DataFrame(Sf, index=f, columns=[col_name])

    return Sf


def obj_significant_double_amplitude(x):
	'''Minimizing the heave motion energy spectrum. Objective function for hydrodynamics Birk and Clauss
	https://www.sciencedirect.com/science/article/pii/S0141118796000284'''
	#create body geometry and mesh..
	h,d = x[0],x[1]
	#body_mesh = generate_cylinder(h,d)
	#uncomment below if hexagonal array 
	body_mesh = generate_disk(h,d)

	#capytaine floating body
	rao = solve_hydrodynamics(body_mesh)

	#Calculating heave energy spectrum 
	#frequency should be same as omega_range
	frequency = np.linspace(0.02, 4.4, 10)  * 1/(2*np.pi) #convert to Hz from radians capytaine uses...same range of frequencies from the simulation
	spctrm = jonswap_spctrm(frequency, Hm0 = 4, Tp = 3 )
	output_spctrm = rao * spctrm
	sign_double_amplitude = 4* np.sqrt(integrate.simpson(output_spctrm, frequency))

	print(f"ALERT: Output spctrm variance{sign_double_amplitude}")
	return sign_double_amplitude




from copy import copy
import functools


def curry(function):

  def inner(*args, **kwargs):
    partial = functools.partial(function, *args, **kwargs)
    signature = inspect.signature(partial.func)
    try:
      signature.bind(*partial.args, **partial.keywords)
    except TypeError as e:
      return curry(copy(partial))
    else:
      return partial()

  return inner

# @timer_func
# def run_slsqp():
# 	initial = (2,2)
# 	bnds = ((1, 3), (1, 3))
# 	ux = minimize(obj_significant_double_amplitude,x0 = initial, bounds = bnds,method='SLSQP')	
# 	# providing hessian information can speed up the process, also try changing the code to use AD if possinble

# 	print(ux)







# if __name__ == '__main__':
# 	run_slsqp()
	

def generate_elliptical_cylinder(height, radius_a, radius_b, centre=(0,0,0)):
    """Generate an elliptical cylinder using pygmsh.
    
    Parameters:
    -----------
    height : float
        Height of the cylinder
    radius_a : float
        Semi-major axis length
    radius_b : float
        Semi-minor axis length
    centre : tuple
        (x, y, z) coordinates of the center
        
    Returns:
    --------
    body : FloatingBody
        Capytaine floating body
    """
    with pygmsh.occ.Geometry() as geom:
        # Create bottom center point and direction vector
        bottom_center = [centre[0], centre[1], centre[2] - height/2]
        direction = [0, 0, height]
        
        cylinder = geom.add_cylinder(
            center=bottom_center,
            direction=direction,
            radius=[radius_a, radius_b],
            angle=2*np.pi
        )
        gmsh_mesh = geom.generate_mesh(dim=2)
        mesh = cpt.load_mesh(gmsh_mesh, name="elliptical_cylinder")
        body = cpt.FloatingBody(mesh=mesh, name="elliptical_cylinder")
    return body

