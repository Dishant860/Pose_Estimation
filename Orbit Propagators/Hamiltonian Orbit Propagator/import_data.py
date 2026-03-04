import json

# Load the JSON file
def import_data():
    infile = "C:\\Users\\nukid\\OneDrive\\Documents\\JMU\\Third Semester\\Pose estimation\\Data Processing\\periodic_orbits_Lyapunov_L1.api.json"
    with open(infile, "r") as f:
        data = json.load(f)

    rows = data["data"]

    print("Number of orbits loaded:", len(rows))

    # Extract vectors for each variable
    x0 = [float(row[0]) for row in rows]
    y0 = [float(row[1]) for row in rows]
    z0 = [float(row[2]) for row in rows]

    vx0 = [float(row[3]) for row in rows]
    vy0 = [float(row[4]) for row in rows]
    vz0 = [float(row[5]) for row in rows]
    jacobi = [float(row[6]) for row in rows]
    T = [float(row[7]) for row in rows]
    stability = [float(row[8]) for row in rows]

    return x0, y0, z0, vx0, vy0, vz0, jacobi, T, stability
