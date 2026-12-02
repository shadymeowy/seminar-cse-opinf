from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit
from scipy.interpolate import CubicSpline

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

N = 127
H = 1 / (N + 1)
GRID = np.linspace(H, 1 - H, N)


def laplacian(mu):
    e = np.ones(N)
    D2 = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1])
    return mu / H**2 * D2


def derivative(x):
    d = np.empty_like(x)
    d[1:-1] = (x[2:] - x[:-2]) / (2 * H)
    d[0] = (x[1] - x[0]) / H
    d[-1] = (x[-1] - x[-2]) / H
    return d


def simulate(A, B, u, dt, nonlinear=None):
    n = len(B)
    M = sp.csc_matrix(sp.eye(n) - dt * A)
    lu = spla.splu(M)
    x = np.zeros(n)
    X = np.empty((len(u), n))
    for j in range(len(u)):
        rhs = x + dt * B * u[j]
        if nonlinear is not None:
            rhs = rhs + dt * nonlinear(x)
        x = lu.solve(rhs)
        X[j] = x
    return X


@njit(cache=True)
def quad(X):
    K, n = X.shape
    Q = np.empty((K, n * (n + 1) // 2))
    for k in range(K):
        c = 0
        for i in range(n):
            for j in range(i + 1):
                Q[k, c] = X[k, i] * X[k, j]
                c += 1
    return Q


def infer(Xhat, Xdot, u, quadratic=False):
    n = Xhat.shape[1]
    blocks = [Xhat, u[:, None]]
    if quadratic:
        blocks.append(quad(Xhat))
    D = np.hstack(blocks)
    ops = sla.lstsq(D, Xdot)[0].T
    A = ops[:, :n]
    B = ops[:, n]
    F = ops[:, n + 1 :] if quadratic else None
    return A, B, F, np.linalg.cond(D)


def galerkin_convection(V):
    dV = derivative(V)
    columns = []
    for i in range(V.shape[1]):
        for j in range(i + 1):
            term = V[:, i] * dV[:, j]
            if i != j:
                term = term + V[:, j] * dV[:, i]
            columns.append(-term)
    return V.T @ np.column_stack(columns)


def simulate_rom(A, B, F, u, dt):
    n = len(B)
    lu = sla.lu_factor(np.eye(n) - dt * A)
    x = np.zeros(n)
    X = np.empty((len(u), n))
    for j in range(len(u)):
        rhs = x + dt * B * u[j]
        if F is not None:
            q = quad(x[None])[0]
            rhs = rhs + dt * F @ q
        x = sla.lu_solve(lu, rhs)
        if not np.isfinite(x).all() or np.linalg.norm(x) > 1e8:
            return None
        X[j] = x
    return X


def state_error(X, Xr, V):
    if Xr is None:
        return np.inf
    difference = X - Xr @ V.T
    return np.linalg.norm(difference) ** 2 / np.linalg.norm(X) ** 2


def interpolate(matrices, mus, mu):
    spline = CubicSpline(mus, np.stack(matrices))
    return spline(mu)


def set_style():
    colors = ["#1f5fa8", "#d1495b", "#2e933c", "#edae49"]
    style = {
        "font.family": "serif",
        "font.size": 9,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.prop_cycle": plt.cycler(color=colors),
        "savefig.bbox": "tight",
        "figure.autolayout": True,
    }
    plt.rcParams.update(style)
