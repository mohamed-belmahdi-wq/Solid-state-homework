import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from pathlib import Path
import sys

sys.path.insert(0, str(Path.home() / "Downloads"))

import final_problem3_new as p3

# Problem 4: Local empirical pseudopotential

B = 7.619964
a = 5.43
Ry = 13.605693122994

K = 2*np.pi/a

form_factors = {
    3: -0.21*Ry,
    8: 0.04*Ry,
    11: 0.08*Ry
}

cutoffs = [11, 19, 27]


def make_basis(cutoff):
    vectors = []

    limit = int(np.ceil(np.sqrt(cutoff)))

    for x in range(-limit, limit+1):
        for y in range(-limit, limit+1):
            for z in range(-limit, limit+1):

                if x*x+y*y+z*z > cutoff:
                    continue

                if x % 2 == y % 2 == z % 2:
                    vectors.append((x, y, z))

    return np.array(vectors, dtype=int)


def prepare_model(cutoff):
    g = make_basis(cutoff)

    diff = g[:, None, :] - g[None, :, :]
    shell = np.sum(diff**2, axis=2)

    phase = np.cos(
        (np.pi/4)*np.sum(diff, axis=2)
    )

    potential = np.zeros(
        (len(g), len(g)),
        dtype=float
    )

    for number, V in form_factors.items():
        mask = shell == number
        potential[mask] = V*phase[mask]

    np.fill_diagonal(potential, 0.0)

    return g, potential


def hamiltonian(s, g, potential, V0=0.0):
    kG = K*(g + np.array([s, 0, 0]))

    kinetic = (B/2)*np.sum(kG**2, axis=1)

    H = potential.copy()

    np.fill_diagonal(H, kinetic + V0)

    return H


def lowest_bands(s, g, potential):
    H = hamiltonian(s, g, potential)

    return eigh(
        H,
        subset_by_index=(0, 7),
        eigvals_only=True,
        check_finite=False
    )


def find_minimum(grid, bands, g, potential):

    def fifth(s):
        return lowest_bands(s, g, potential)[4]

    candidates = [
        (0.0, fifth(0.0)),
        (1.0, fifth(1.0))
    ]

    for i in range(1, len(grid)-1):
        if (
            bands[i, 4] <= bands[i-1, 4]
            and bands[i, 4] <= bands[i+1, 4]
        ):
            result = minimize_scalar(
                fifth,
                bounds=(grid[i-1], grid[i+1]),
                method="bounded",
                options={"xatol": 1e-10}
            )

            candidates.append((result.x, result.fun))

    return min(candidates, key=lambda item: item[1])


if __name__ == "__main__":

    results = []

    s_values = np.linspace(0, 1, 121)

    plt.figure(figsize=(10, 7))

    print("\nPROBLEM 4(a)")
    print(
        "Potential: V(G-G') = V_shell cos[(G-G') dot tau]"
    )
    print("Kinetic diagonal: hbar^2 |k+G|^2 / (2m)")
    print("Nonzero shells: 3, 8, 11")
    print("Shell 4 has zero cosine structure factor.")

    print("\nPROBLEM 4(b)")
    print("Cutoff  Basis  s_min       Path gap (eV)  Direct gap (eV)")

    for cutoff in cutoffs:

        g, potential = prepare_model(cutoff)

        gamma = lowest_bands(0, g, potential)
        reference = gamma[3]

        bands = np.array([
            lowest_bands(s, g, potential)
            for s in s_values
        ])

        s_min, E_min = find_minimum(
            s_values, bands, g, potential
        )

        gap = E_min - reference
        direct = gamma[4] - reference

        results.append({
            "cutoff": cutoff,
            "basis": len(g),
            "s_min": s_min,
            "gap": gap,
            "direct": direct
        })

        print(
            f"{cutoff:6d} {len(g):6d} "
            f"{s_min:10.6f} "
            f"{gap:15.8f} {direct:16.8f}"
        )

        for j in range(8):
            plt.plot(
                s_values,
                bands[:, j]-reference,
                linewidth=1.1,
                label=f"cutoff {cutoff}" if j == 0 else None
            )

        Htest = hamiltonian(0.37, g, potential)

        error = np.max(np.abs(Htest-Htest.conj().T))

        print(
            f"  Hermiticity error: {error:.3e} eV"
        )

    plt.axhline(
        0, color="black",
        linestyle="--", linewidth=0.8
    )

    plt.xlabel(r"$s$ in $\mathbf{k}=(2\pi/a)(s,0,0)$")
    plt.ylabel(r"$E-E_4(\Gamma)$ (eV)")
    plt.title("Silicon Pseudopotential: Basis Comparison")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    output = Path.home() / "Downloads" / "final_problem4_bands.png"
    plt.savefig(output, dpi=600)
    plt.close()

    print("\nSaved: final_problem4_bands.png")

    # Part (c): Constant potential shift

    print("\nPROBLEM 4(c)")

    g, potential = prepare_model(27)

    s_test = 0.37
    V0 = 2.30

    H = hamiltonian(s_test, g, potential)
    H_shifted = hamiltonian(s_test, g, potential, V0)

    eigenvalues, eigenvectors = eigh(
        H,
        subset_by_index=(0, 7)
    )

    shifted_values = eigh(
        H_shifted,
        subset_by_index=(0, 7),
        eigvals_only=True
    )

    shift_error = np.max(
        np.abs(shifted_values-eigenvalues-V0)
    )

    residual = np.max(np.linalg.norm(
        H_shifted@eigenvectors
        - eigenvectors*(eigenvalues+V0),
        axis=0
    ))

    original_gap = eigenvalues[4]-eigenvalues[3]
    shifted_gap = shifted_values[4]-shifted_values[3]

    print(f"Test position s: {s_test}")
    print(f"Added constant V0: {V0:.6f} eV")
    print(f"Eigenvalue shift error: {shift_error:.3e} eV")
    print(f"Eigenvector residual: {residual:.3e} eV")
    print(f"Original local gap: {original_gap:.9f} eV")
    print(f"Shifted local gap: {shifted_gap:.9f} eV")

    # Part (d): Basis convergence

    print("\nPROBLEM 4(d)")

    for earlier, later in zip(results[:-1], results[1:]):

        difference = later["gap"]-earlier["gap"]

        print(
            f"Gap change {earlier['cutoff']} -> "
            f"{later['cutoff']}: {difference:+.9f} eV"
        )

    p3_grid = np.linspace(0, 1, 401)

    p3_bands = np.array([
        p3.energies(s) for s in p3_grid
    ])

    p3_s, p3_min = p3.find_minimum(
        p3_grid, p3_bands
    )

    p3_gap = p3_min-p3.energies(0)[3]

    print(f"\nProblem 3 path gap: {p3_gap:.9f} eV")

    for result in results:
        print(
            f"Cutoff {result['cutoff']} minus Problem 3: "
            f"{result['gap']-p3_gap:+.9f} eV"
        )

    print("\nProblem 4 calculations completed.")
