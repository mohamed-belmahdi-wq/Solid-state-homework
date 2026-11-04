import numpy as np
import matplotlib.pyplot as plt

# GaAs parameters
a_GaAs = 5.65
d_GaAs = np.sqrt(3) * a_GaAs / 4
Vss_GaAs = -1.40 * 7.619964 / d_GaAs**2
Vsp_GaAs = 1.84 * 7.619964 / d_GaAs**2
Vpp_sigma_GaAs = 3.24 * 7.619964 / d_GaAs**2
Vpp_pi_GaAs = -0.81 * 7.619964 / d_GaAs**2

h_Ga = np.diag([-11.55, -5.67, -5.67, -5.67])
h_As = np.diag([-18.92, -8.98, -8.98, -8.98])

# Spinless Hamiltonian at Gamma
T_Gamma = np.diag([
    4 * Vss_GaAs,
    4 * (Vpp_sigma_GaAs + 2 * Vpp_pi_GaAs) / 3,
    4 * (Vpp_sigma_GaAs + 2 * Vpp_pi_GaAs) / 3,
    4 * (Vpp_sigma_GaAs + 2 * Vpp_pi_GaAs) / 3
])
H0_Gamma = np.block([
    [h_Ga, T_Gamma],
    [T_Gamma, h_As]
])

# Orbital matrices given in the question
Lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
Ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]])
Lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])

# SOC is zero for s orbitals
Lx_Ga = 0.058 * np.pad(Lx, ((1, 0), (1, 0)))
Ly_Ga = 0.058 * np.pad(Ly, ((1, 0), (1, 0)))
Lz_Ga = 0.058 * np.pad(Lz, ((1, 0), (1, 0)))
Lx_As = 0.140 * np.pad(Lx, ((1, 0), (1, 0)))
Ly_As = 0.140 * np.pad(Ly, ((1, 0), (1, 0)))
Lz_As = 0.140 * np.pad(Lz, ((1, 0), (1, 0)))

Lx_full = np.block([[Lx_Ga, np.zeros((4, 4))], [np.zeros((4, 4)), Lx_As]])
Ly_full = np.block([[Ly_Ga, np.zeros((4, 4))], [np.zeros((4, 4)), Ly_As]])
Lz_full = np.block([[Lz_Ga, np.zeros((4, 4))], [np.zeros((4, 4)), Lz_As]])

# Full 16 by 16 Hamiltonian at Gamma
H16_Gamma = np.block([
    [H0_Gamma + Lz_full, Lx_full - 1j * Ly_full],
    [Lx_full + 1j * Ly_full, H0_Gamma - Lz_full]
])
numerical_GaAs = np.linalg.eigvalsh(H16_Gamma)

# Compare with the two-site blocks from part (b)
s_energies = np.linalg.eigvalsh(np.array([
    [-11.55, T_Gamma[0, 0]],
    [T_Gamma[0, 0], -18.92]
]))
p_hopping = T_Gamma[1, 1]
H32 = np.array([[-5.612, p_hopping], [p_hopping, -8.840]])
H12 = np.array([[-5.786, p_hopping], [p_hopping, -9.260]])
E32 = np.linalg.eigvalsh(H32)
E12 = np.linalg.eigvalsh(H12)
analytical_GaAs = np.sort(np.concatenate([
    np.repeat(s_energies, 2),
    np.repeat(E32, 4),
    np.repeat(E12, 2)
]))

print('Full Hamiltonian size:', H16_Gamma.shape)
print('Numerical eigenvalues (eV):')
print(np.round(numerical_GaAs, 6))
print('Reduced-block eigenvalues (eV):')
print(np.round(analytical_GaAs, 6))
print('Maximum difference (eV):')
print(f'{np.max(np.abs(numerical_GaAs - analytical_GaAs)):.12e}')

# Draw the Gamma levels with and without SOC
p_energies = np.linalg.eigvalsh(np.array([
    [-5.67, p_hopping],
    [p_hopping, -8.98]
]))
without_SOC = [
    (s_energies[0], 2),
    (p_energies[0], 6),
    (s_energies[1], 2),
    (p_energies[1], 6)
]
with_SOC = [
    (s_energies[0], 2),
    (E12[0], 2),
    (E32[0], 4),
    (s_energies[1], 2),
    (E12[1], 2),
    (E32[1], 4)
]

fig, ax = plt.subplots(figsize=(9, 7))
for energy, states in without_SOC:
    ax.hlines(energy, 0.7, 1.3, color='blue', linewidth=2)
    ax.text(0.65, energy, str(states), ha='right', va='center')
for energy, states in with_SOC:
    ax.hlines(energy, 2.7, 3.3, color='red', linewidth=2)
    ax.text(3.35, energy, str(states), ha='left', va='center')
ax.set_xticks([1, 3])
ax.set_xticklabels(['Without SOC', 'With SOC'])
ax.set_xlim(0.2, 3.8)
ax.set_ylabel('Energy (eV)')
ax.set_title('GaAs Energy Levels at Gamma')
ax.grid(axis='y', alpha=0.2)
plt.tight_layout()
plt.savefig('gaas_gamma_levels.png', dpi=600)
plt.show()

# Build the Hamiltonian for any k
directions_GaAs = np.array([
    [1, 1, 1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, -1, 1]
]) / np.sqrt(3)

def H_GaAs(k):
    T_k = np.zeros((4, 4), dtype=complex)
    for direction in directions_GaAs:
        hopping = np.zeros((4, 4), dtype=complex)
        hopping[0, 0] = Vss_GaAs
        hopping[0, 1:] = Vsp_GaAs * direction
        hopping[1:, 0] = -Vsp_GaAs * direction
        hopping[1:, 1:] = (
            Vpp_pi_GaAs * np.eye(3)
            + (Vpp_sigma_GaAs - Vpp_pi_GaAs) * np.outer(direction, direction)
        )
        T_k += hopping * np.exp(1j * np.dot(k, d_GaAs * direction))

    H0_k = np.block([
        [h_Ga, T_k],
        [T_k.conj().T, h_As]
    ])
    return np.block([
        [H0_k + Lz_full, Lx_full - 1j * Ly_full],
        [Lx_full + 1j * Ly_full, H0_k - Lz_full]
    ])

# Check equal energies at k and -k for 10 fixed random points
rng = np.random.default_rng(42)
random_points = rng.uniform(-1, 1, (10, 3)) * (2 * np.pi / a_GaAs)
errors = []
for n, k in enumerate(random_points):
    energies_k = np.linalg.eigvalsh(H_GaAs(k))
    energies_minus_k = np.linalg.eigvalsh(H_GaAs(-k))
    error = np.max(np.abs(energies_k - energies_minus_k))
    errors.append(error)
    print(f'Point {n + 1}: {error:.12e} eV')
print('Maximum k vs -k difference (eV):')
print(f'{max(errors):.12e}')
