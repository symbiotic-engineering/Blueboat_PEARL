import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = (20, 10)



def get_data_file(filename):
    data = []
    with open(filename, "rb") as f:
        for line in f:
          dline = "".join(filter(lambda char: char != '"', line.decode())).split(",")
          if (len(dline) == 12) and (dline[0].isdigit()):
            val = [float(i) for i in dline]
            data.append(val)

    return np.array(data)


_cached_pv_data = None

def get_data(file_path):
    global _cached_pv_data
    if _cached_pv_data is None:
        _cached_pv_data = get_data_file(file_path)
    return _cached_pv_data



def f(x,size):
  if x >= size:
    x = size
  elif x<0:
    x = 0
  else:
    x = x
  return x

#pdiff is after directly charging the AUV from the solarPV

def P_stored_hour(P_diff,eta,dod,size):
  P_stored_hour = np.zeros(len(P_diff))
  P_stored_hour[0] = size  # assuming the battery is fully charged at the start time
  for i in range(1,len(P_diff)):
    if P_diff[i]>0 and P_stored_hour[i-1]<size:
      P_stored_hour[i] = P_stored_hour[i-1] + P_diff[i] #It can only charge by its charging rate per hour not whatever is available
      P_stored_hour[i] = f(P_stored_hour[i],size)  
    else:
      P_stored_hour[i] = P_stored_hour[i-1]-abs(P_diff[i])#discharging
      P_stored_hour[i] = f(P_stored_hour[i],size) 

  #P_stored_hour[i] = (P_stored_hour[i] +P_stored_hour[i-1])/2  

  return P_stored_hour


