import numpy as np
import matplotlib.pyplot as plt

# Silicon parameters
d = 2.35
a = 4 * d / np.sqrt(3)
eps_s = -14.79
eps_p = -7.59

Vss = -1.40 * 7.619964 / d**2
Vsp = 1.84 * 7.619964 / d**2
Vpp_sigma = 3.24 * 7.619964 / d**2
Vpp_pi = -0.81 * 7.619964 / d**2

# Four bonds from atom A to atom B
directions = np.array([
    [1, 1, 1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, -1, 1]
]) / np.sqrt(3)

h0 = np.diag([eps_s, eps_p, eps_p, eps_p])

# Hopping between the two atoms
def T(k):
    result = np.zeros((4, 4), dtype=complex)
    for direction in directions:
        hopping = np.zeros((4, 4), dtype=complex)
        hopping[0, 0] = Vss
        hopping[0, 1:] = Vsp * direction
        hopping[1:, 0] = -Vsp * direction
        hopping[1:, 1:] = (
            Vpp_pi * np.eye(3)
            + (Vpp_sigma - Vpp_pi) * np.outer(direction, direction)
        )
        result += hopping * np.exp(1j * np.dot(k, d * direction))
    return result

# Full 8 by 8 Hamiltonian
def H(k):
    hopping = T(k)
    return np.block([
        [h0, hopping],
        [hopping.conj().T, h0]
    ])

# Independent calculation along Gamma to X
def analytical(xi):
    k = (2 * np.pi / a) * np.array([0, xi, 0])
    hopping = T(k)

    longitudinal = hopping[np.ix_([0, 2], [0, 2])]
    on_site = np.diag([eps_s, eps_p])
    longitudinal_energies = np.concatenate([
        np.linalg.eigvalsh(on_site + longitudinal),
        np.linalg.eigvalsh(on_site - longitudinal)
    ])

    transverse = hopping[np.ix_([1, 3], [1, 3])]
    strength = np.sqrt(np.linalg.eigvalsh(transverse @ transverse.conj().T))
    transverse_energies = np.concatenate([eps_p - strength, eps_p + strength])
    return np.sort(np.concatenate([longitudinal_energies, transverse_energies]))

def numerical(xi):
    k = (2 * np.pi / a) * np.array([0, xi, 0])
    return np.linalg.eigvalsh(H(k))

# Energy levels at Gamma and X
print('Gamma energies (eV):')
print(np.round(numerical(0), 6))
print('X energies (eV):')
print(np.round(numerical(1), 6))

# Compare analytical and numerical energies
xi_values = np.linspace(0, 1, 801)
bands = np.array([numerical(xi) for xi in xi_values])
analytical_bands = np.array([analytical(xi) for xi in xi_values])
print('Maximum analytical/numerical difference (eV):')
print(f'{np.max(np.abs(bands - analytical_bands)):.12e}')

# Four occupied bands and four empty bands
valence = bands[:, 3]
conduction = bands[:, 4]
valence_index = np.argmax(valence)
conduction_index = np.argmin(conduction)

print('Valence-band maximum (eV):', valence[valence_index])
print('VBM location (xi):', xi_values[valence_index])
print('Conduction-band minimum (eV):', conduction[conduction_index])
print('CBM location (xi):', xi_values[conduction_index])
print('Band gap (eV):', conduction[conduction_index] - valence[valence_index])

# Plot the eight bands
fig, ax = plt.subplots(figsize=(8, 6))
for band in range(8):
    ax.plot(xi_values, bands[:, band], color='blue' if band < 4 else 'red')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Gamma', 'X'])
ax.set_xlabel('Wave vector')
ax.set_ylabel('Energy (eV)')
ax.set_title('Silicon bands: Gamma to X')
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig('silicon_bands.png', dpi=600)
plt.show()
