import numpy as np

from utils import *  # noqa: F403

DT, K = 0.01, 500
A = np.array([[-1.0, 0.5], [0.0, -2.0]])
# columns x1^2, x2 x1, x2^2
F = np.array([[0.0, -0.3, 0.0], [0.4, 0.0, -0.2]])
B = np.array([1.0, 0.5])
u = np.random.default_rng(0).uniform(0, 1, K)

# implicit euler from x0 = 0, newton's method in every step
X = np.empty((K, 2))
x = np.zeros(2)
for k in range(K):
    y = x.copy()

    for _ in range(30):
        q = np.array([y[0] * y[0], y[1] * y[0], y[1] * y[1]])
        dq = np.array([[2 * y[0], 0.0], [y[1], y[0]], [0.0, 2 * y[1]]])
        residual = y - x - DT * (A @ y + F @ q + B * u[k])
        jacobian = np.eye(2) - DT * (A + F @ dq)
        step = np.linalg.solve(jacobian, residual)
        y = y - step
        if np.linalg.norm(step) < 1e-15:
            break

    x = y
    X[k] = x

# opinf without reduction
Xdot = np.diff(X, axis=0, prepend=0.0) / DT

A_inf, B_inf, F_inf, cond = infer(X, Xdot, u, quadratic=True)
error_A = np.abs(A_inf - A).max()
error_B = np.abs(B_inf - B).max()
error_F = np.abs(F_inf - F).max()
error = max(error_A, error_B, error_F)

print(f"largest coefficient error: {error:.1e} (cond(D) = {cond:.1e})")

# data matrix with Kronecker features: x1 x2 and x2 x1 are the same column
x1, x2 = X[:, 0], X[:, 1]
kron = np.column_stack([x1 * x1, x1 * x2, x2 * x1, x2 * x2])

D = np.hstack([X, u[:, None], kron])

singular_values = np.linalg.svd(D, compute_uv=False)
print("singular values with Kronecker features:", singular_values)
