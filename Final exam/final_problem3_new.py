from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

# Problem 3: Silicon tight-binding model

B = 7.619964
d = 2.35
a = 4*d/np.sqrt(3)

eps_s = -14.79
eps_p = -7.59
eps_star = -3.21

Vss = -1.40*B/d**2
Vsp = 1.84*B/d**2
Vpps = 3.24*B/d**2
Vppp = -0.81*B/d**2

D = np.diag([eps_s, eps_p, eps_p, eps_p, eps_star])

directions = np.array([
    [1, 1, 1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, -1, 1]
], dtype=float)/np.sqrt(3)

bonds = d*directions


def hopping(u):
    h = np.zeros((5, 5), dtype=float)

    h[0, 0] = Vss
    h[0, 1:4] = Vsp*u
    h[1:4, 0] = -Vsp*u

    h[1:4, 1:4] = (
        Vppp*np.eye(3)
        + (Vpps - Vppp)*np.outer(u, u)
    )

    h[4, 1:4] = 2.94*u
    h[1:4, 4] = -2.94*u

    return h


bond_blocks = [hopping(u) for u in directions]


def H10(k):
    T = np.zeros((5, 5), dtype=complex)

    for h, delta in zip(bond_blocks, bonds):
        T += h*np.exp(1j*np.dot(k, delta))

    return np.block([
        [D, T],
        [T.conj().T, D]
    ])


def k_path(s):
    return (2*np.pi/a)*np.array([s, 0.0, 0.0])


def energies(s):
    return np.linalg.eigvalsh(H10(k_path(s)))


def fifth_band(s):
    return energies(s)[4]


def find_minimum(grid_s, grid_energies):
    candidates = [
        (0.0, fifth_band(0.0)),
        (1.0, fifth_band(1.0))
    ]

    for i in range(1, len(grid_s)-1):
        if (grid_energies[i, 4] <= grid_energies[i-1, 4]
                and grid_energies[i, 4] <= grid_energies[i+1, 4]):

            result = minimize_scalar(
                fifth_band,
                bounds=(grid_s[i-1], grid_s[i+1]),
                method="bounded",
                options={"xatol": 1e-12}
            )

            candidates.append((result.x, result.fun))

    return min(candidates, key=lambda x: x[1])


if __name__ == "__main__":

    print("\nPROBLEM 3(a)")
    print(f"Lattice constant: {a:.9f} Angstrom")
    print(f"Primitive-cell volume: {a**3/4:.9f} Angstrom^3")
    print("Spatial bands: 10")
    print("Occupied spatial bands: 4")

    # Part (b): Gamma-point eigenvalues

    print("\nPROBLEM 3(b)")

    H_gamma = H10(np.zeros(3))

    herm_error = np.max(
        np.abs(H_gamma - H_gamma.conj().T)
    )

    numerical = np.linalg.eigvalsh(H_gamma)

    S = 4*Vss
    P = (4/3)*(Vpps + 2*Vppp)

    analytical = np.sort(
        [eps_s + S, eps_s - S]
        + [eps_p + P]*3
        + [eps_p - P]*3
        + [eps_star]*2
    )

    print(f"Hamiltonian shape: {H_gamma.shape}")
    print(f"Hermiticity error: {herm_error:.3e} eV")
    print(f"Gamma s-s coupling: {S:.9f} eV")
    print(f"Gamma p-p coupling: {P:.9f} eV")

    print("\nBand    Analytical (eV)    Numerical (eV)")

    for i, (ea, en) in enumerate(zip(analytical, numerical), 1):
        print(f"{i:4d}    {ea:16.9f}    {en:16.9f}")

    print(
        "Maximum analytical-numerical difference:",
        f"{np.max(np.abs(analytical-numerical)):.3e} eV"
    )

    # Part (c): Ten electronic bands

    print("\nPROBLEM 3(c)")

    s_values = np.linspace(0, 1, 401)
    band_values = np.array([energies(s) for s in s_values])

    reference = numerical[3]

    s_min, E_min = find_minimum(s_values, band_values)

    path_gap = E_min - reference
    direct_gap = numerical[4] - reference

    print(f"Number of k points: {len(s_values)}")
    print(f"Valence reference E4(Gamma): {reference:.9f} eV")
    print(f"Fifth-band minimum position s: {s_min:.9f}")
    print(f"Fifth-band minimum energy: {E_min:.9f} eV")
    print(f"Gamma-to-Delta path gap: {path_gap:.9f} eV")
    print(f"Direct Gamma gap: {direct_gap:.9f} eV")

    test_H = H10(k_path(0.63))
    print(
        "Path Hamiltonian Hermiticity error:",
        f"{np.max(np.abs(test_H-test_H.conj().T)):.3e} eV"
    )

    plt.figure(figsize=(9, 6))

    for band in range(10):
        plt.plot(
            s_values,
            band_values[:, band] - reference,
            linewidth=1.3
        )

    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)

    plt.xlabel(r"$s$ in $\mathbf{k}=(2\pi/a)(s,0,0)$")
    plt.ylabel(r"$E-E_4(\Gamma)$ (eV)")
    plt.title("Silicon: Ten-Orbital Band Structure")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        str(Path.home() / "Downloads" / "final_problem3_bands.png"),
        dpi=600
    )

    plt.close()

    print("Saved: final_problem3_bands.png")

    # Part (d): Spin-orbit coupling at Gamma

    print("\nPROBLEM 3(d)")

    lam = 0.044/1.5

    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)

    Lx = np.array([
        [0, 0, 0],
        [0, 0, -1j],
        [0, 1j, 0]
    ])

    Ly = np.array([
        [0, 0, 1j],
        [0, 0, 0],
        [-1j, 0, 0]
    ])

    Lz = np.array([
        [0, -1j, 0],
        [1j, 0, 0],
        [0, 0, 0]
    ])

    H20 = np.kron(H_gamma, np.eye(2))

    SO = (lam/2)*(
        np.kron(Lx, sx)
        + np.kron(Ly, sy)
        + np.kron(Lz, sz)
    )

    for start in [1, 6]:
        indices = []

        for orbital in range(start, start+3):
            indices.extend([2*orbital, 2*orbital+1])

        H20[np.ix_(indices, indices)] += SO

    spin_energies = np.linalg.eigvalsh(H20)

    spin_herm = np.max(
        np.abs(H20 - H20.conj().T)
    )

    valence = spin_energies[2:8]
    unique, counts = np.unique(
        np.round(valence, 9),
        return_counts=True
    )

    print(f"Spin Hamiltonian shape: {H20.shape}")
    print(f"Spin Hamiltonian Hermiticity error: {spin_herm:.3e} eV")

    print("\nValence-edge energies and degeneracies:")

    for energy, count in zip(unique, counts):
        print(f"{energy:.9f} eV    degeneracy {count}")

    print(
        "Valence-edge splitting:",
        f"{unique[-1]-unique[0]:.9f} eV"
    )
    print(f"Expected splitting: {1.5*lam:.9f} eV")

    print("\nProblem 3 calculations completed.")
