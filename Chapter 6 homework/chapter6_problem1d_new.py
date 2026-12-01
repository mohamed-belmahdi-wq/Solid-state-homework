import numpy as np
from itertools import product

# GaAs parameters from Chapter 6
a = 5.64  # Angstrom

rydberg_to_eV = 13.605693122994
hbar2_over_2m = 3.80998211615486  # eV Angstrom^2

# Form factors in rydbergs
VS = {3: -0.23, 8: 0.01, 11: 0.06}
VA = {3: 0.07, 4: 0.05, 11: 0.01}

cutoff = 21
energy_shift = 2.0  # eV
tolerance = 1e-10  # eV

# Dimensionless k-points, in units of 2*pi/a
k_points = {
    "Gamma": np.array([0.0, 0.0, 0.0]),
    "X": np.array([1.0, 0.0, 0.0]),
    "L": np.array([0.5, 0.5, 0.5]),
    "Random": np.array([0.173, 0.287, 0.419]),
}

# Generate reciprocal lattice vectors for an fcc crystal.
# h, k, l must be all even or all odd.
all_G = np.array([
    (h, k, l)
    for h, k, l in product(range(-6, 7), repeat=3)
    if h % 2 == k % 2 == l % 2
], dtype=int)


def build_hamiltonian(k, antisymmetric_sign=1):
    # Retain plane waves inside the kinetic-energy cutoff.
    mask = np.sum((all_G + k)**2, axis=1) <= cutoff + 1e-12
    G = all_G[mask]

    # Differences between reciprocal vectors.
    q = G[:, None, :] - G[None, :, :]

    # Squared magnitude of each difference.
    q2 = np.sum(q**2, axis=2)

    # Symmetric and antisymmetric form factors in eV.
    symmetric = np.zeros(q2.shape)
    antisymmetric = np.zeros(q2.shape)

    for shell, value in VS.items():
        symmetric[q2 == shell] = value * rydberg_to_eV

    for shell, value in VA.items():
        antisymmetric[q2 == shell] = value * rydberg_to_eV

    # q dot tau = (pi/4)(h+k+l).
    phase = (np.pi / 4) * np.sum(q, axis=2)

    # Potential matrix.
    H = (
        symmetric * np.cos(phase)
        + 1j * antisymmetric_sign
        * antisymmetric * np.sin(phase)
    )

    # Add the kinetic energy to the diagonal.
    kinetic = (
        hbar2_over_2m
        * (2 * np.pi / a)**2
        * np.sum((G + k)**2, axis=1)
    )

    H += np.diag(kinetic)

    return H


print("CHAPTER 6 - PROBLEM 1(d)")
print("GaAs numerical verification")
print(f"Plane-wave cutoff: {cutoff}")
print(f"Energy shift: +{energy_shift:.1f} eV")
print(f"Numerical tolerance: {tolerance:.1e} eV")
print()

print(
    f"{'Point':<10} {'N':>5} "
    f"{'Shift error (eV)':>20} "
    f"{'Gap error (eV)':>20} "
    f"{'Sign error (eV)':>20}"
)
print("-" * 80)

for name, k in k_points.items():

    # Original Hamiltonian.
    H_plus = build_hamiltonian(k, antisymmetric_sign=1)

    # Hamiltonian with reversed antisymmetric term.
    H_minus = build_hamiltonian(k, antisymmetric_sign=-1)

    N = H_plus.shape[0]

    # Add +2 eV to every diagonal element.
    H_shifted = H_plus + energy_shift * np.eye(N)

    # Calculate eigenvalues.
    E_original = np.linalg.eigvalsh(H_plus)
    E_shifted = np.linalg.eigvalsh(H_shifted)
    E_minus = np.linalg.eigvalsh(H_minus)

    # Test 1: Every eigenvalue should increase by 2 eV.
    shift_error = np.max(
        np.abs(E_shifted - E_original - energy_shift)
    )

    # Test 2: Energy differences should remain unchanged.
    gap_error = np.max(
        np.abs(np.diff(E_shifted) - np.diff(E_original))
    )

    # Test 3: Reversing VA should preserve all eigenvalues.
    sign_error = np.max(
        np.abs(E_minus - E_original)
    )

    # Check Hermiticity.
    hermiticity_error = np.max(
        np.abs(H_plus - H_plus.conj().T)
    )

    print(
        f"{name:<10} {N:>5} "
        f"{shift_error:>20.6e} "
        f"{gap_error:>20.6e} "
        f"{sign_error:>20.6e}"
    )

    assert shift_error < tolerance
    assert gap_error < tolerance
    assert sign_error < tolerance
    assert hermiticity_error < tolerance

print()
print("All numerical tests passed.")
