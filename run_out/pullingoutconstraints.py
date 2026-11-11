import openmdao.api as om

cr = om.CaseReader("pearl_computations_new.sql")

# Get the final recorded driver iteration
cases = cr.get_cases('driver', recurse=False)

final_case = cases[-1]

print("\nFINAL CONSTRAINT VALUES")

constraints = final_case.get_constraints()

for name, value in constraints.items():
    print(f"{name}: {value}")