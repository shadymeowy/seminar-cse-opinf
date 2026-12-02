import numpy as np

from utils import *  # noqa: F403

DT, K = 0.01, 100
A = 16 * np.array([[-2.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -2.0]])
B = 16 * np.array([1.0, 0.0, 1.0])
U = np.ones(K)

np.set_printoptions(precision=4, suppress=True)

# full model and pod
X = simulate(A, B, U, DT)
Phi, sigma, _ = np.linalg.svd(X.T)
# the sign of svd vectors is arbitrary
V = Phi * np.sign(Phi.sum(axis=0))
v1 = V[:, 0]

# v1 in the eigenvector basis of A
eigenvalues, Q = np.linalg.eigh(A)
weights = v1 @ Q
coefficients = weights * (Q.T @ np.ones(3))
projection_error = sigma[1] / np.linalg.norm(sigma[:2])

print("eigenvalues of A:", eigenvalues)
print("singular values:", sigma)
print("v1:", v1)
print("squared weights of v1 on the eigenvectors:", weights**2)
print(f"projection error for n = 1: {projection_error:.3f}")
print("coefficients of xhat(t):", coefficients)
print(f"steady state of the projected data: {v1.sum():.3f}")

# galerkin and inferred roms
for n in [1, 2, 3]:
    Vn = V[:, :n]
    Xhat = X @ Vn
    Xdot = np.diff(Xhat, axis=0, prepend=0.0) / DT

    A_inf, B_inf, _, cond = infer(Xhat, Xdot, U)
    A_gal = Vn.T @ A @ Vn
    B_gal = Vn.T @ B

    Z_gal = simulate_rom(A_gal, B_gal, None, U, DT)
    Z_inf = simulate_rom(A_inf, B_inf, None, U, DT)
    error_gal = np.linalg.norm(Xhat - Z_gal) / np.linalg.norm(Xhat)
    error_inf = np.linalg.norm(Xhat - Z_inf) / np.linalg.norm(Xhat)
    difference = np.linalg.norm(A_inf - A_gal) / np.linalg.norm(A_gal)

    print(f"\nn = {n}: cond(D) = {cond:.1e}")
    print("  Galerkin A, B:")
    print(np.column_stack([A_gal, B_gal]))
    print("  OpInf A, B:")
    print(np.column_stack([A_inf, B_inf]))
    print(f"  relative difference of the A matrices: {difference:.1e}")
    print(f"  error to the projected data: Galerkin {error_gal:.1e}", end=", ")
    print(f"OpInf {error_inf:.1e}")

    if n == 1:
        steady_gal = -B_gal[0] / A_gal[0, 0]
        steady_inf = -B_inf[0] / A_inf[0, 0]
        print(f"  steady state: Galerkin {steady_gal:.3f}", end=", ")
        print(f"OpInf {steady_inf:.3f}")
