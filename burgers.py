import matplotlib.pyplot as plt
import numpy as np

from utils import *  # noqa: F403

DT, K, W = 1e-4, 10_000, 15
# ROMs of dimension n < w
N_MAX = W - 1
# random input trajectories per training parameter
TRAJECTORIES = 10

rng = np.random.default_rng(2)
mus = np.linspace(0.1, 1.0, 10)
mus_test = np.sort(rng.uniform(0.1, 1.0, 5))
u_ref = np.ones(K)


def convection(x):
    return -x * derivative(x)


# full model with boundary values x(0) = u and x(1) = -u
A_full, B_full = {}, {}
for mu in np.concatenate([mus, mus_test]):
    A_full[mu] = laplacian(mu)
    B_full[mu] = np.zeros(N)
    B_full[mu][0] = mu / H**2
    B_full[mu][-1] = -mu / H**2

# training data, random inputs, reference data: u = 1
inputs, trajectories, reference = {}, {}, {}
for mu in mus:
    inputs[mu] = [rng.uniform(0, 1, K) for _ in range(TRAJECTORIES)]
    trajectories[mu] = []
    for u in inputs[mu]:
        X = simulate(A_full[mu], B_full[mu], u, DT, convection)
        trajectories[mu].append(X)

    print(f"simulated mu = {mu:.2f}", flush=True)

for mu in np.concatenate([mus, mus_test]):
    reference[mu] = simulate(A_full[mu], B_full[mu], u_ref, DT, convection)

# global pod basis from all training trajectories
snapshots = np.hstack([X.T for mu in mus for X in trajectories[mu]])
Phi, _, _ = np.linalg.svd(snapshots, full_matrices=False)
V = Phi[:, :W]
F_gal = galerkin_convection(V)

# intrusive and inferred operators A, B, F
galerkin, opinf, conds = {}, {}, {}
for mu in mus:
    A_gal = V.T @ (A_full[mu] @ V)
    B_gal = V.T @ B_full[mu]
    galerkin[mu] = (A_gal, B_gal, F_gal)

    Xhats, Xdots = [], []
    for X in trajectories[mu]:
        Xhat = X @ V
        Xhats.append(Xhat)
        Xdots.append(np.diff(Xhat, axis=0, prepend=0.0) / DT)

    Xhat_all = np.vstack(Xhats)
    Xdot_all = np.vstack(Xdots)

    u_all = np.concatenate(inputs[mu])
    A_inf, B_inf, F_inf, cond = infer(
        Xhat_all,
        Xdot_all,
        u_all,
        quadratic=True,
    )
    opinf[mu] = (A_inf, B_inf, F_inf)

    # the same with only the first trajectory, to compare cond(D)
    u_single = inputs[mu][0]
    _, _, _, cond_single = infer(
        Xhats[0],
        Xdots[0],
        u_single,
        quadratic=True,
    )
    conds[mu] = (cond, cond_single)

# operators at the test parameters, interpolated entrywise
for mu in mus_test:
    for models in [galerkin, opinf]:
        A_r = interpolate([models[m][0] for m in mus], mus, mu)
        B_r = interpolate([models[m][1] for m in mus], mus, mu)
        F_r = interpolate([models[m][2] for m in mus], mus, mu)
        models[mu] = (A_r, B_r, F_r)

# average errors for n = 1..N_MAX, with the stability check
errors = {}
for name in ["galerkin", "opinf"]:
    for tag in ["train", "test"]:
        errors[name, tag] = np.zeros(N_MAX)


# (tag, mu, n, dimension used)
lowered = []
for n in range(1, N_MAX + 1):
    for tag, mus_tag in [("train", mus), ("test", mus_test)]:
        for mu in mus_tag:
            X = reference[mu]

            A_r, B_r, F_r = galerkin[mu]
            s = n * (n + 1) // 2
            Xr = simulate_rom(A_r[:n, :n], B_r[:n], F_r[:n, :s], u_ref, DT)
            error = state_error(X, Xr, V[:, :n])
            errors["galerkin", tag][n - 1] += error / len(mus_tag)

            # lower r until all eigenvalues of A are stable
            A_r, B_r, F_r = opinf[mu]
            r = n
            while r > 1:
                eigenvalues = np.linalg.eigvals(A_r[:r, :r])
                if eigenvalues.real.max() < 0:
                    break
                r -= 1

            s = r * (r + 1) // 2
            Xr = simulate_rom(
                A_r[:r, :r],
                B_r[:r],
                F_r[:r, :s],
                u_ref,
                DT,
            )

            error = state_error(X, Xr, V[:, :r])
            errors["opinf", tag][n - 1] += error / len(mus_tag)

            if r < n:
                lowered.append((tag, mu, n, r))

for mu in mus:
    cond, cond_single = conds[mu]
    print(f"mu = {mu:.2f}: cond(D) {cond:.1e}", end=", ")
    print(f"single trajectory {cond_single:.1e}")

print("n | training: Galerkin / OpInf | test: Galerkin / OpInf")

for n in range(1, N_MAX + 1):
    gal_train = errors["galerkin", "train"][n - 1]
    inf_train = errors["opinf", "train"][n - 1]
    gal_test = errors["galerkin", "test"][n - 1]
    inf_test = errors["opinf", "test"][n - 1]
    train = f"{gal_train:.1e} / {inf_train:.1e}"
    test = f"{gal_test:.1e} / {inf_test:.1e}"
    print(f"{n:2d} | {train} | {test}")

print(f"OpInf models lowered by the stability check: {len(lowered)}")

for tag, mu, n, r in lowered:
    print(f"  {tag} mu = {mu:.3f}: n = {n} -> {r}")

# plots
set_style()
ns = np.arange(1, N_MAX + 1)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
titles = ["(a) training $\\mu$", "(b) test $\\mu$"]
for ax, tag, title in zip(
    axs,
    ["train", "test"],
    titles,
    strict=False,
):
    ax.semilogy(
        ns,
        errors["galerkin", tag],
        "o-",
        label="intrusive (Galerkin)",
    )
    ax.semilogy(
        ns,
        errors["opinf", tag],
        "x--",
        label="operator inference",
    )
    ax.set_xlabel("reduced dimension $n$")
    ax.set_title(title)

axs[0].set_ylabel("avg. rel. state error (30)")
axs[0].legend()
fig.savefig(FIGURES / "burgers_errors.pdf")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
X = reference[mus[0]]

# t = 0.01, 0.1, 0.3, 1
for j in [99, 999, 2999, 9999]:
    t = DT * (j + 1)
    ax.plot(GRID, X[j], label=f"$t={t:.2f}$")

ax.set_xlabel("$\\omega$")
ax.set_ylabel("$x(\\omega,t)$")
ax.set_title(f"Burgers, $\\mu={mus[0]:.1f}$, $u\\equiv 1$")
ax.legend()
fig.savefig(FIGURES / "burgers_solution.pdf")
