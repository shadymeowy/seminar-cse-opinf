import matplotlib.pyplot as plt
import numpy as np

from utils import *  # noqa: F403

rng = np.random.default_rng(6)
ns = np.arange(2, 11)

settings = {
    "heat": (
        # mu
        1.0,
        # time step
        2e-5,
        # number of steps
        3000,
        # right boundary value
        1.0,
        # quadratic?
        False,
    ),
    "burgers": (
        # mu
        0.5,
        # time step
        1e-5,
        # number of steps
        6000,
        # right boundary value
        -1.0,
        # quadratic?
        True,
    ),
}


def black_box_step(x, uj, A, B, dt, quadratic):
    f = A @ x + B * uj
    if quadratic:
        f = f - x * derivative(x)
    return x + dt * f


results = {}
for name, (mu, dt, K, right, quadratic) in settings.items():
    A = laplacian(mu)
    B = np.zeros(N)
    B[0] = mu / H**2
    B[-1] = right * mu / H**2
    u = rng.uniform(0, 1, K)

    X = np.zeros((K + 1, N))
    for j in range(K):
        X[j + 1] = black_box_step(X[j], u[j], A, B, dt, quadratic)
    Phi, _, _ = np.linalg.svd(X.T, full_matrices=False)

    errors_projected, errors_reprojected = [], []
    for n in ns:
        V = Phi[:, :n]
        # all operators side by side, A, B or A, B, F
        O_gal = np.column_stack([V.T @ (A @ V), V.T @ B])
        if quadratic:
            O_gal = np.hstack([O_gal, galerkin_convection(V)])

        # standard opinf, projected trajectory, forward differences
        Xhat = X @ V
        Xdot = np.diff(Xhat, axis=0) / dt

        A_inf, B_inf, F_inf, _ = infer(Xhat[:-1], Xdot, u, quadratic)
        O_inf = np.column_stack([A_inf, B_inf])
        if quadratic:
            O_inf = np.hstack([O_inf, F_inf])

        error = np.linalg.norm(O_inf - O_gal) / np.linalg.norm(O_gal)
        errors_projected.append(error)

        # reprojection, every step starts inside the subspace
        Z = np.zeros((K + 1, n))
        for j in range(K):
            x_next = black_box_step(V @ Z[j], u[j], A, B, dt, quadratic)
            Z[j + 1] = V.T @ x_next

        Zdot = np.diff(Z, axis=0) / dt

        A_inf, B_inf, F_inf, _ = infer(Z[:-1], Zdot, u, quadratic)
        O_inf = np.column_stack([A_inf, B_inf])
        if quadratic:
            O_inf = np.hstack([O_inf, F_inf])

        error = np.linalg.norm(O_inf - O_gal) / np.linalg.norm(O_gal)
        errors_reprojected.append(error)

    results[name] = (errors_projected, errors_reprojected)

for name, (projected, reprojected) in results.items():
    print(f"{name}: operator error")
    print(f"  projected: {min(projected):.1e} to {max(projected):.1e}")
    print(f"  reprojected: {min(reprojected):.1e} to {max(reprojected):.1e}")

# plot
set_style()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
titles = ["(a) heat equation", "(b) Burgers"]
for ax, name, title in zip(axs, settings, titles, strict=False):
    projected, reprojected = results[name]
    ax.semilogy(
        ns,
        projected,
        "o-",
        label="OpInf, projected trajectories",
    )
    ax.semilogy(
        ns,
        reprojected,
        "x--",
        label="OpInf, reprojected trajectories",
    )
    ax.set_xlabel("reduced dimension $n$")
    ax.set_title(title)

axs[0].set_ylabel("$\\|\\hat O-\\tilde O\\|_F/\\|\\tilde O\\|_F$")
axs[0].legend()
fig.savefig(FIGURES / "reprojection.pdf")
