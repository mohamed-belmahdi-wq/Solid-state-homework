import numpy as np

e = 1.602176634e-19
hbar = 6.582119569e-16

t = -1.00
a = 3.00
dk = 0.0200
nu = 1.00

kF = np.pi * nu / (2*a)

def velocity(k):
    return -2*t*a*np.sin(k*a)/hbar

I_exact = (
    4*e*t/(np.pi*hbar)
    * np.sin(np.pi*nu/2)
    * np.sin(a*dk)
)

print(f"Analytical current: {I_exact*1e6:.8f} microA")
print("Points    Current (microA)    Error (A)")

for N in [1000, 2000, 4000]:
    step = 2*kF/N
    k = -kF + (np.arange(N)+0.5)*step
    I_numerical = -e/np.pi*np.sum(velocity(k+dk))*step
    error = abs(I_numerical-I_exact)

    print(f"{N:5d}    {I_numerical*1e6:16.8f}    {error:.6e}")
