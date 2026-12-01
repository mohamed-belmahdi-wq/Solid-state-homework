import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Problem 5: Band mixing and optical response

B = 7.619964
hbar = 6.582119569e-16
epsilon0 = 8.8541878128e-12
c = 299792458

Delta = 2.00
P = 8.00
alpha = B/2


def H2(q):
    return np.array([
        [alpha*q*q+Delta/2, P*q],
        [P*q, alpha*q*q-Delta/2]
    ])


def exact_energies(q):
    return np.linalg.eigvalsh(H2(q))


def quadratic_energies(q):
    conduction = Delta/2+(alpha+P**2/Delta)*q**2
    valence = -Delta/2+(alpha-P**2/Delta)*q**2

    return valence, conduction


if __name__ == "__main__":

    # Part (a): Effective masses

    print("\nPROBLEM 5(a)")

    Cc = alpha+P**2/Delta
    Cv = alpha-P**2/Delta

    mc = B/(2*Cc)
    mv = B/(2*Cv)
    mh = -mv

    print(f"Conduction-electron mass: {mc:.9f} m_e")
    print(f"Signed valence-electron mass: {mv:.9f} m_e")
    print(f"Positive hole mass: {mh:.9f} m_e")

    print("\nFinite-difference verification:")
    print("dq (A^-1)    m_conduction/m_e    m_valence/m_e")

    for dq in [0.002, 0.001, 0.0005]:

        minus = exact_energies(-dq)
        center = exact_energies(0)
        plus = exact_energies(dq)

        curvature = (plus-2*center+minus)/dq**2

        masses = B/curvature

        print(
            f"{dq:10.6f} "
            f"{masses[1]:18.9f} "
            f"{masses[0]:18.9f}"
        )

    print(
        "Hermiticity error:",
        f"{np.max(np.abs(H2(0.05)-H2(0.05).conj().T)):.3e}"
    )

    q_values = np.linspace(-0.12, 0.12, 401)

    exact = np.array([
        exact_energies(q) for q in q_values
    ])

    approximate = np.array([
        quadratic_energies(q) for q in q_values
    ])

    plt.figure(figsize=(9, 6))

    plt.plot(
        q_values, exact[:, 0],
        label="Exact valence"
    )

    plt.plot(
        q_values, exact[:, 1],
        label="Exact conduction"
    )

    plt.plot(
        q_values, approximate[:, 0],
        "--", label="Quadratic valence"
    )

    plt.plot(
        q_values, approximate[:, 1],
        "--", label="Quadratic conduction"
    )

    plt.xlabel(r"$q$ ($\mathrm{\AA}^{-1}$)")
    plt.ylabel("Energy (eV)")
    plt.title("Two-Band Model: Exact and Quadratic Energies")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        Path.home()/"Downloads"/"final_problem5_bands.png",
        dpi=600
    )

    plt.close()

    print("Saved: final_problem5_bands.png")
    print(
        "Expansion parameter at |q|=0.12:",
        f"{2*P*0.12/Delta:.6f}"
    )

    # Part (b): Linear optical properties

    print("\nPROBLEM 5(b)")

    dielectric = 4+3j

    refractive = np.sqrt(dielectric)

    n = refractive.real
    kappa = refractive.imag

    reflectivity = abs(
        (1-refractive)/(1+refractive)
    )**2

    photon_energy = 2.00

    omega = photon_energy/hbar

    alpha_abs = 2*kappa*omega/c

    depth_nm = 1e9/alpha_abs

    print(f"Refractive index n: {n:.9f}")
    print(f"Extinction coefficient kappa: {kappa:.9f}")
    print(f"Reflectivity: {reflectivity:.9f}")
    print(f"Absorption coefficient: {alpha_abs:.9e} m^-1")
    print(f"Penetration depth: {depth_nm:.9f} nm")

    # Part (c): Second-harmonic polarization

    print("\nPROBLEM 5(c)")

    chi = 100e-12
    E0 = 1e7

    directions = {
        "[100]": np.array([1, 0, 0], dtype=float),
        "[110]": np.array([1, 1, 0], dtype=float)/np.sqrt(2),
        "[111]": np.array([1, 1, 1], dtype=float)/np.sqrt(3)
    }

    def polarization(direction, theta):
        E = E0*direction*np.cos(theta)

        Px = 2*epsilon0*chi*E[1]*E[2]
        Py = 2*epsilon0*chi*E[0]*E[2]
        Pz = 2*epsilon0*chi*E[0]*E[1]

        return np.array([Px, Py, Pz])

    for name, direction in directions.items():

        peak = polarization(direction, 0)

        DC = peak/2
        second_harmonic = peak/2

        print(f"\nDirection {name}")

        print(
            "DC polarization (C/m^2):",
            np.array2string(DC, precision=9)
        )

        print(
            "2omega amplitude (C/m^2):",
            np.array2string(second_harmonic, precision=9)
        )

    d14 = chi/2

    print(f"\nd14 = {d14*1e12:.6f} pm/V")

    # Time-trace fit for the [111] direction

    theta = np.linspace(0, 2*np.pi, 500)

    direction = directions["[111]"]

    measured = np.array([
        polarization(direction, x)[2]
        for x in theta
    ])

    design = np.column_stack([
        np.ones_like(theta),
        np.cos(2*theta)
    ])

    coefficients = np.linalg.lstsq(
        design, measured, rcond=None
    )[0]

    expected = polarization(direction, 0)[2]/2

    print("\n[111] time-trace fit:")
    print(f"Fitted DC component: {coefficients[0]:.9e} C/m^2")
    print(f"Fitted 2omega amplitude: {coefficients[1]:.9e} C/m^2")
    print(f"Expected 2omega amplitude: {expected:.9e} C/m^2")
    print(f"Fit error: {abs(coefficients[1]-expected):.3e} C/m^2")

    print("\nProblem 5 calculations completed.")
