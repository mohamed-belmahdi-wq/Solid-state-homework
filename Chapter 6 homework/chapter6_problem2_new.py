import numpy as np
from itertools import product

# Physical constants
RY_TO_EV = 13.605693122994
HBAR2_2M = 3.80998211615486  # eV Angstrom^2

# Material parameters:
# a (Angstrom), VS(3), VS(8), VS(11), VA(3), VA(4), VA(11)
# Form factors are given in rydbergs.
materials = {
    "Si":   (5.43, -0.21, 0.04, 0.08, 0.00, 0.00, 0.00),
    "Ge":   (5.66, -0.23, 0.01, 0.06, 0.00, 0.00, 0.00),
    "Sn":   (6.49, -0.20, 0.00, 0.04, 0.00, 0.00, 0.00),
    "GaP":  (5.44, -0.22, 0.03, 0.07, 0.12, 0.07, 0.02),
    "GaAs": (5.64, -0.23, 0.01, 0.06, 0.07, 0.05, 0.01),
    "AlSb": (6.13, -0.21, 0.02, 0.06, 0.06, 0.04, 0.02),
    "InP":  (5.86, -0.23, 0.01, 0.06, 0.07, 0.05, 0.01),
    "GaSb": (6.12, -0.22, 0.00, 0.05, 0.06, 0.05, 0.01),
    "InAs": (6.04, -0.22, 0.00, 0.05, 0.08, 0.05, 0.03),
    "InSb": (6.48, -0.20, 0.00, 0.04, 0.06, 0.05, 0.01),
    "ZnS":  (5.41, -0.22, 0.03, 0.07, 0.24, 0.14, 0.04),
    "ZnSe": (5.65, -0.23, 0.01, 0.06, 0.18, 0.12, 0.03),
    "ZnTe": (6.07, -0.22, 0.00, 0.05, 0.13, 0.10, 0.01),
    "CdTe": (6.41, -0.20, 0.00, 0.04, 0.15, 0.09, 0.04),
}

# Generate reciprocal lattice vectors for an fcc crystal.
# The components must be either all even or all odd.
all_g = np.array([
    (h, k, l)
    for h, k, l in product(range(-6, 7), repeat=3)
    if h % 2 == k % 2 == l % 2
], dtype=int)


def build_hamiltonian(material, kappa, cutoff=21):
    a, vs3, vs8, vs11, va3, va4, va11 = materials[material]

    # Select the plane waves satisfying the basis cutoff.
    mask = np.sum((all_g + kappa)**2, axis=1) <= cutoff + 1e-12
    g = all_g[mask]

    # Difference between every pair of reciprocal lattice vectors.
    q = g[:, None, :] - g[None, :, :]
    q2 = np.sum(q**2, axis=2)

    # Atomic form factors converted from rydbergs to eV.
    VS = {3: vs3, 8: vs8, 11: vs11}
    VA = {3: va3, 4: va4, 11: va11}

    symmetric = np.zeros(q2.shape)
    antisymmetric = np.zeros(q2.shape)

    for shell, value in VS.items():
        symmetric[q2 == shell] = value * RY_TO_EV

    for shell, value in VA.items():
        antisymmetric[q2 == shell] = value * RY_TO_EV

    # Geometric phase: q dot tau = pi/4 (h + k + l).
    phase = np.pi / 4 * np.sum(q, axis=2)

    # Potential matrix.
    H = (
        symmetric * np.cos(phase)
        + 1j * antisymmetric * np.sin(phase)
    )

    # Kinetic energy on the diagonal.
    kinetic = (
        HBAR2_2M
        * (2 * np.pi / a)**2
        * np.sum((g + kappa)**2, axis=1)
    )

    H += np.diag(kinetic)

    return H


def calculate_energies(material, kappa, cutoff=21):
    H = build_hamiltonian(material, kappa, cutoff)

    # Check that the Hamiltonian is Hermitian.
    assert np.allclose(H, H.conj().T, atol=1e-10)

    # Diagonalize the complete Hamiltonian.
    energies = np.linalg.eigvalsh(H)

    return energies


# Test the Hamiltonian at Gamma for all 14 materials.
kappa = np.array([0.0, 0.0, 0.0])

for material in materials:
    energies = calculate_energies(material, kappa)

    print(f"\n{material}")
    print(f"Number of plane waves: {len(energies)}")
    print("First 10 eigenvalues (eV):")
    print(np.round(energies[:10], 6))

# Problem 2(b): Band structures

import matplotlib.pyplot as plt
from pathlib import Path

output_dir = Path("chapter6_bands")
output_dir.mkdir(exist_ok=True)

# High-symmetry points in units of 2*pi/a
points = {
    "L": np.array([0.5, 0.5, 0.5]),
    "Gamma": np.array([0.0, 0.0, 0.0]),
    "X": np.array([1.0, 0.0, 0.0]),
    "U": np.array([1.0, 0.25, 0.25]),
    "K": np.array([0.75, 0.75, 0.0]),
}

segments = [
    ("L", "Gamma"),
    ("Gamma", "X"),
    ("X", "U"),
    ("K", "Gamma"),
]

# Construct the k-point path with 160 intervals per segment.
paths = []
positions = []
x_start = 0.0
ticks = [0.0]
labels = ["L"]

for start, end in segments:
    k_start = points[start]
    k_end = points[end]

    k_path = np.linspace(k_start, k_end, 161)

    length = np.linalg.norm(k_end - k_start)
    x_path = np.linspace(x_start, x_start + length, 161)

    paths.append(k_path)
    positions.append(x_path)

    x_start += length
    ticks.append(x_start)
    labels.append(end)

    # Break the path between U and K.
    if end == "U":
        x_start += 0.15
        ticks.append(x_start)
        labels.append("K")

# Calculate and plot the bands for every material.
for material in materials:
    band_segments = []

    for k_path in paths:
        bands = np.array([
            calculate_energies(material, kappa)[:10]
            for kappa in k_path
        ])
        band_segments.append(bands)

    # Set the highest valence energy along the path to zero.
    valence_max = max(
        np.max(bands[:, 3]) for bands in band_segments
    )


    # Problem 2(c): Band gap and conduction-band minimum.
    conduction_min = min(np.min(bands[:, 4]) for bands in band_segments)
    segment = min(range(len(band_segments)),
                  key=lambda i: np.min(band_segments[i][:, 4]))
    index = np.argmin(band_segments[segment][:, 4])
    cbm = paths[segment][index]

    gap = conduction_min - valence_max

    if abs(gap) < 1e-10:
        gap = 0.0

    gamma = calculate_energies(material, points["Gamma"])
    direct_gap = gamma[4] - gamma[3]

    print(f"{material}: gap = {gap:.6f} eV, CBM = {cbm}, "
          f"Gamma gap = {direct_gap:.6f} eV")

    fig, ax = plt.subplots(figsize=(9, 6))

    for x_path, bands in zip(positions, band_segments):
        bands = bands - valence_max

        for n in range(10):
            ax.plot(x_path, bands[:, n], color="black", linewidth=0.8)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)

    for x in ticks[1:-1]:
        ax.axvline(x, color="gray", linewidth=0.5)

    ax.set_xticks(ticks)
    ax.set_xticklabels([
        r"$L$", r"$\Gamma$", r"$X$",
        r"$U$", r"$K$", r"$\Gamma$"
    ])

    ax.set_ylabel("Energy (eV)")
    ax.set_title(material)
    ax.set_xlim(ticks[0], ticks[-1])

    fig.tight_layout()
    fig.savefig(output_dir / f"{material}_bands.png", dpi=600)
    plt.close(fig)

    print(f"Saved {material}_bands.png")

print("All 14 band structures saved.")

# Problem 2(d)

for material in materials:
    gaps = {}

    for cutoff in [21, 27]:
        for start, end in segments:
            k_path = np.linspace(points[start], points[end], 41)

            for kappa in k_path:
                energies = calculate_energies(material, kappa, cutoff)

                for point in ["Gamma", "X", "L"]:
                    if np.allclose(kappa, points[point]):
                        gaps[(cutoff, point)] = energies[4] - energies[3]

    print(f"\n{material}")
    print("Point    Cutoff 21    Cutoff 27    Error (eV)")

    for point in ["Gamma", "X", "L"]:
        gap21 = gaps[(21, point)]
        gap27 = gaps[(27, point)]
        error = abs(gap27 - gap21)

        print(f"{point:5s}    {gap21:9.6f}    {gap27:9.6f}    {error:.6f}")

