import numpy as np

PE, GAMMA, BETA, HEAT, THETA_REF = 5.0, 25.0, 2.5, 0.5, 1.0
M = 26
h = 1 / (M - 1)
da_values = np.arange(0.12, 0.3, 1e-3)

# taylor polynomial of exp(gamma - gamma / theta)
a2 = (GAMMA**2 - 2 * GAMMA) / 2
a1 = GAMMA - 2 * a2
a0 = 1 - GAMMA + a2

# x_t = x_ww / Pe - x_w as L x + b_inlet, with ghost nodes
left = 1 / (PE * h**2) + 1 / (2 * h)
center = -2 / (PE * h**2)
right = 1 / (PE * h**2) - 1 / (2 * h)
L = np.zeros((M, M))
b_inlet = np.zeros(M)

for i in range(1, M - 1):
    L[i, i - 1] = left
    L[i, i] = center
    L[i, i + 1] = right

L[0, 0] = center - 2 * h * PE * left
L[0, 1] = left + right
b_inlet[0] = 2 * h * PE * left
L[-1, -1] = center
L[-1, -2] = left + right


def rhs_and_jacobian(x, Da, taylor):
    psi, theta = x[:M], x[M:]
    if taylor:
        g = a0 + a1 * theta + a2 * theta**2
        dg = a1 + 2 * a2 * theta
    else:
        g = np.exp(GAMMA - GAMMA / theta)
        dg = g * GAMMA / theta**2
    r = Da * psi * g
    f_psi = L @ psi + b_inlet - r
    f_theta = L @ theta + b_inlet - BETA * (theta - THETA_REF) + HEAT * r
    f = np.concatenate([f_psi, f_theta])

    dr_dpsi = np.diag(Da * g)
    dr_dtheta = np.diag(Da * psi * dg)
    L_theta = L - BETA * np.eye(M)
    top = np.hstack([L - dr_dpsi, -dr_dtheta])
    bottom = np.hstack([HEAT * dr_dpsi, L_theta + HEAT * dr_dtheta])
    J = np.vstack([top, bottom])
    return f, J


def steady_state(x, Da, taylor):
    for _ in range(50):
        f, J = rhs_and_jacobian(x, Da, taylor)
        step = np.linalg.solve(J, f)
        x = x - step

        if np.linalg.norm(step) < 1e-12:
            return x

    raise RuntimeError(f"Newton did not converge for Da = {Da}")


for taylor in [False, True]:
    # follow the steady state over Da, track the leading eigenvalue
    x = np.ones(2 * M)
    states, leading = [], []
    for Da in da_values:
        x = steady_state(x, Da, taylor)
        _, J = rhs_and_jacobian(x, Da, taylor)
        eigenvalues = np.linalg.eigvals(J)
        states.append(x)
        leading.append(eigenvalues[np.argmax(eigenvalues.real)])

    leading = np.array(leading)

    if taylor:
        largest = leading.real.max()
        print(f"Taylor approximation, Da in [{da_values[0]:.2f}, {da_values[-1]:.2f}]:")
        print(f"  largest real part of an eigenvalue {largest:.3f}", end=", ")
        print("stable everywhere" if largest < 0 else "unstable somewhere")
        continue

    # bisection between the last stable and the first unstable Da
    k = np.argmax(leading.real > 0)
    assert k > 0, "no Hopf bifurcation in the sweep"
    low, high = da_values[k - 1], da_values[k]
    x = states[k - 1]
    for _ in range(40):
        middle = (low + high) / 2
        x_middle = steady_state(x, middle, taylor)
        _, J = rhs_and_jacobian(x_middle, middle, taylor)
        eigenvalues = np.linalg.eigvals(J)
        if eigenvalues.real.max() > 0:
            high = middle
        else:
            low = middle
            x = x_middle
    _, J = rhs_and_jacobian(x, low, taylor)
    eigenvalues = np.linalg.eigvals(J)
    frequency = abs(eigenvalues[np.argmax(eigenvalues.real)].imag)
    print(f"exact Arrhenius term: Hopf bifurcation at Da = {low:.4f}")
    print(f"  eigenvalues about +-{frequency:.2f}i")
    print("  literature value 0.165")
