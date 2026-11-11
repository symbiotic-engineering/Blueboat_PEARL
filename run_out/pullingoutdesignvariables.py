import openmdao.api as om

cr = om.CaseReader("pearl_computations_new.sql")

# Get the driver cases
cases = cr.get_cases('driver', recurse=False)

# Get the last recorded optimization case
last_case = cases[-1]

# Print final design variables
print("FINAL DESIGN VARIABLES")
for name, value in last_case.get_design_vars().items():
    print(f"{name}: {value}")