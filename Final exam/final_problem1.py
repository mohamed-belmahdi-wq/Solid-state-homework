import numpy as np

# Constants
B = 7.619964  # eV Angstrom^2
dCC = 1.54
dCH = 1.09

eps_s = -19.38
eps_p = -11.07
eps_H = -13.60

eta_ss = -1.40
eta_sp = 1.84
eta_pp_sigma = 3.24
eta_pp_pi = -0.81

# Carbon coordinates
C = np.array([
    [
        2*np.sqrt(2)/3*dCC*np.cos(j*np.pi/3),
        2*np.sqrt(2)/3*dCC*np.sin(j*np.pi/3),
        dCC/6*(-1)**j
    ]
    for j in range(6)
])

# Hydrogen coordinates and bond directions
H_positions = []
carbon_directions = []
hydrogen_directions = []

for j in range(6):
    b_minus = (C[(j-1) % 6] - C[j]) / dCC
    b_plus = (C[(j+1) % 6] - C[j]) / dCC

    n = np.cross(b_minus, b_plus)
    n /= np.linalg.norm(n)

    h_plus = -(b_minus + b_plus)/2 + np.sqrt(2/3)*n
    h_minus = -(b_minus + b_plus)/2 - np.sqrt(2/3)*n

    carbon_directions.append([b_minus, b_plus])
    hydrogen_directions.append([h_plus, h_minus])

    H_positions.append(C[j] + dCH*h_plus)
    H_positions.append(C[j] + dCH*h_minus)

H_positions = np.array(H_positions)

# Harrison hopping integrals
def hopping(d):
    scale = B / d**2
    return (
        eta_ss * scale,
        eta_sp * scale,
        eta_pp_sigma * scale,
        eta_pp_pi * scale
    )

# Carbon-carbon bond block
def carbon_carbon_block(u):
    vss, vsp, vpps, vppp = hopping(dCC)

    block = np.zeros((4, 4))
    block[0, 0] = vss
    block[0, 1:] = vsp*u
    block[1:, 0] = -vsp*u
    block[1:, 1:] = vppp*np.eye(3) + (vpps-vppp)*np.outer(u, u)

    return block

# Carbon-hydrogen bond block
def carbon_hydrogen_block(u):
    vss, vsp, _, _ = hopping(dCH)
    return np.concatenate(([vss], -vsp*u))

# Construct the 36 x 36 Hamiltonian
H = np.zeros((36, 36))

# On-site energies
for j in range(6):
    i = 4*j
    H[i:i+4, i:i+4] = np.diag([eps_s, eps_p, eps_p, eps_p])

for j in range(12):
    H[24+j, 24+j] = eps_H

# Six carbon-carbon bonds
for j in range(6):
    neighbor = (j+1) % 6
    u = (C[neighbor] - C[j]) / dCC

    block = carbon_carbon_block(u)

    i = 4*j
    k = 4*neighbor

    H[i:i+4, k:k+4] = block
    H[k:k+4, i:i+4] = block.T

# Twelve carbon-hydrogen bonds
for j in range(6):
    for s in range(2):
        u = hydrogen_directions[j][s]
        block = carbon_hydrogen_block(u)

        i = 4*j
        k = 24+2*j+s

        H[i:i+4, k] = block
        H[k, i:i+4] = block

# Verify geometry
cc_lengths = []
ch_lengths = []
angle_cosines = []

for j in range(6):
    cc_lengths.append(np.linalg.norm(C[(j+1) % 6] - C[j]))

    directions = carbon_directions[j] + hydrogen_directions[j]

    for s in range(2):
        ch_lengths.append(
            np.linalg.norm(H_positions[2*j+s] - C[j])
        )

    for i in range(4):
        for k in range(i+1, 4):
            angle_cosines.append(np.dot(directions[i], directions[k]))

# Verification
assert np.allclose(cc_lengths, dCC, atol=1e-12)
assert np.allclose(ch_lengths, dCH, atol=1e-12)
assert np.allclose(angle_cosines, -1/3, atol=1e-12)
assert np.allclose(H, H.conj().T, atol=1e-12)

print("Hamiltonian dimension:", H.shape)
print("C-C bond length (Angstrom):", np.mean(cc_lengths))
print("C-H bond length (Angstrom):", np.mean(ch_lengths))
print("Bond-angle cosine:", np.mean(angle_cosines))
print("Bond angle (degrees):", np.degrees(np.arccos(np.mean(angle_cosines))))
print("Maximum Hermiticity error:", np.max(np.abs(H-H.conj().T)))


# Problem 1(c): Molecular orbital energies

import matplotlib.pyplot as plt

# Diagonalize the existing Hamiltonian
energies = np.linalg.eigvalsh(H)

# Occupations: two electrons in each of the lowest 18 orbitals
occupations = [2 if i < 18 else 0 for i in range(36)]

print("\nProblem 1(c)")
print("Orbital    Energy (eV)    Occupation")

for i, (energy, occupation) in enumerate(zip(energies, occupations), 1):
    print(f"{i:3d}       {energy:12.6f}       {occupation}")

# HOMO and LUMO
homo = energies[17]
lumo = energies[18]
gap = lumo - homo

print(f"\nHOMO energy: {homo:.6f} eV")
print(f"LUMO energy: {lumo:.6f} eV")
print(f"HOMO-LUMO gap: {gap:.6f} eV")

# Independent trace verification
trace = np.trace(H)
eigenvalue_sum = np.sum(energies)

print(f"\nTrace of H: {trace:.10f} eV")
print(f"Sum of eigenvalues: {eigenvalue_sum:.10f} eV")
print(f"Absolute difference: {abs(trace-eigenvalue_sum):.3e} eV")

# Plot the molecular orbital energy levels
fig, ax = plt.subplots(figsize=(6, 8))

for i, energy in enumerate(energies):
    color = "blue" if i < 18 else "red"
    ax.hlines(energy, 0.8, 1.2, color=color, linewidth=1.5)

ax.set_xlim(0.5, 1.5)
ax.set_xticks([])
ax.set_ylabel("Energy (eV)")
ax.set_title("Cyclohexane Molecular Orbital Energies")

fig.tight_layout()
fig.savefig("final_problem1_levels.png", dpi=600)
plt.close(fig)

print("\nSaved final_problem1_levels.png")


# Problem 1(d): Rotational invariance

# Rotate the entire molecule by 45 degrees around the z-axis
angle = np.pi / 4

R = np.array([
    [np.cos(angle), -np.sin(angle), 0],
    [np.sin(angle),  np.cos(angle), 0],
    [0,              0,             1]
])

C_rot = C @ R.T
H_positions_rot = H_positions @ R.T

# Rebuild the Hamiltonian using the rotated coordinates
H_rot = np.zeros((36, 36))

# On-site energies
for j in range(6):
    i = 4*j
    H_rot[i:i+4, i:i+4] = np.diag(
        [eps_s, eps_p, eps_p, eps_p]
    )

for j in range(12):
    H_rot[24+j, 24+j] = eps_H

# Carbon-carbon interactions
for j in range(6):
    neighbor = (j+1) % 6
    u = (C_rot[neighbor] - C_rot[j]) / dCC

    block = carbon_carbon_block(u)

    i = 4*j
    k = 4*neighbor

    H_rot[i:i+4, k:k+4] = block
    H_rot[k:k+4, i:i+4] = block.T

# Carbon-hydrogen interactions
for j in range(6):
    for s in range(2):
        k = 24+2*j+s
        u = (H_positions_rot[2*j+s] - C_rot[j]) / dCH

        block = carbon_hydrogen_block(u)

        i = 4*j

        H_rot[i:i+4, k] = block
        H_rot[k, i:i+4] = block

# Verify Hermiticity
assert np.allclose(H_rot, H_rot.conj().T, atol=1e-12)

# Compare original and rotated energy levels
energies_rot = np.linalg.eigvalsh(H_rot)

max_difference = np.max(np.abs(energies_rot - energies))

print("\nProblem 1(d)")
print("Rotation angle: 45 degrees")
print(f"Maximum eigenvalue difference: {max_difference:.12e} eV")
print(f"Maximum Hermiticity error: {np.max(np.abs(H_rot-H_rot.conj().T)):.12e}")

