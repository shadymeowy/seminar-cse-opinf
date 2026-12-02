import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla

from utils import *  # noqa: F403

DT, K, W = 1e-3, 1000, 8
mus = np.linspace(0.1, 10, 10)
rng = np.random.default_rng(1)
mus_test = np.sort(rng.uniform(0.1, 10, 5))
u = np.ones(K)
# output: mean temperature
C = np.full((1, N), 1 / N)

# full model with boundary values x(0) = x(1) = u
A_full, B_full, data = {}, {}, {}
for mu in np.concatenate([mus, mus_test]):
    A_full[mu] = laplacian(mu)
    B_full[mu] = np.zeros(N)
    B_full[mu][0] = mu / H**2
    B_full[mu][-1] = mu / H**2
    data[mu] = simulate(A_full[mu], B_full[mu], u, DT)

# global pod basis from the training trajectories
snapshots = np.hstack([data[mu].T for mu in mus])
Phi, _, _ = np.linalg.svd(snapshots, full_matrices=False)
V = Phi[:, :W]

# intrusive and inferred operators A, B, C
galerkin, opinf, conds = {}, {}, []
for mu in mus:
    A_gal = V.T @ (A_full[mu] @ V)
    B_gal = V.T @ B_full[mu]
    galerkin[mu] = (A_gal, B_gal, C @ V)

    Xhat = data[mu] @ V
    Xdot = np.diff(Xhat, axis=0, prepend=0.0) / DT

    A_inf, B_inf, _, cond = infer(Xhat, Xdot, u)
    Y = data[mu] @ C.T
    C_inf = sla.lstsq(Xhat, Y)[0].T
    opinf[mu] = (A_inf, B_inf, C_inf)
    conds.append(cond)

# operators at the test parameters, interpolated entrywise
for mu in mus_test:
    for models in [galerkin, opinf]:
        A_r = interpolate([models[m][0] for m in mus], mus, mu)
        B_r = interpolate([models[m][1] for m in mus], mus, mu)
        C_r = interpolate([models[m][2] for m in mus], mus, mu)
        models[mu] = (A_r, B_r, C_r)

# average errors, rows n = 1..W, columns state, output
errors = {}
for name, models in [("galerkin", galerkin), ("opinf", opinf)]:
    for tag, mus_tag in [("train", mus), ("test", mus_test)]:
        table = np.zeros((W, 2))
        for n in range(1, W + 1):
            for mu in mus_tag:
                A_r, B_r, C_r = models[mu]
                X = data[mu]
                Xr = simulate_rom(A_r[:n, :n], B_r[:n], None, u, DT)
                Y = X @ C.T
                Yr = Xr @ C_r[:, :n].T
                state = state_error(X, Xr, V[:, :n])
                output = np.linalg.norm(Y - Yr) ** 2 / np.linalg.norm(Y) ** 2

                table[n - 1, 0] += state / len(mus_tag)
                table[n - 1, 1] += output / len(mus_tag)
        errors[name, tag] = table


squared = []
for mu in mus:
    X = data[mu]
    squared.append(state_error(X, X @ V, V))
squared = np.array(squared)

print(f"projection error, eq. (29) of the original paper: {squared.mean():.1e}")
print(f"  square root of it: {np.sqrt(squared.mean()):.1e}")
print(f"  mean of the unsquared ratios: {np.sqrt(squared).mean():.1e}")
print(f"cond(D) from {min(conds):.1e} to {max(conds):.1e}")
print("state errors")
print("n | training: Galerkin / OpInf | test: Galerkin / OpInf")

for n in range(1, W + 1):
    gal_train = errors["galerkin", "train"][n - 1, 0]
    inf_train = errors["opinf", "train"][n - 1, 0]
    gal_test = errors["galerkin", "test"][n - 1, 0]
    inf_test = errors["opinf", "test"][n - 1, 0]
    train = f"{gal_train:.1e} / {inf_train:.1e}"
    test = f"{gal_test:.1e} / {inf_test:.1e}"
    print(f"{n} | {train} | {test}")

# plots
set_style()
ns = np.arange(1, W + 1)

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
titles = [
    ["(a) states, training $\\mu$", "(b) states, test $\\mu$"],
    ["(c) outputs, training $\\mu$", "(d) outputs, test $\\mu$"],
]
for row in range(2):
    for col, tag in enumerate(["train", "test"]):
        ax = axs[row, col]
        errors_gal = errors["galerkin", tag][:, row]
        errors_inf = errors["opinf", tag][:, row]
        ax.semilogy(
            ns,
            errors_gal,
            "o-",
            label="intrusive (Galerkin)",
        )
        ax.semilogy(
            ns,
            errors_inf,
            "x--",
            label="operator inference",
        )
        ax.set_title(titles[row][col])
        ax.set_ylabel("avg. rel. error")

for ax in axs[1]:
    ax.set_xlabel("reduced dimension $n$")
axs[0, 0].legend()
fig.savefig(FIGURES / "heat_errors.pdf")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
X = data[mus[0]]

# t = 0.01, 0.05, 0.2, 1
for j in [9, 49, 199, 999]:
    t = DT * (j + 1)
    ax.plot(GRID, X[j], label=f"$t={t:.2f}$")

ax.set_xlabel("$\\omega$")
ax.set_ylabel("$x(\\omega,t)$")
ax.set_title(f"heat equation, $\\mu={mus[0]:.1f}$")
ax.legend()
fig.savefig(FIGURES / "heat_solution.pdf")
