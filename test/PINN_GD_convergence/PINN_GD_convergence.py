import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

# ---------------- 設定 ----------------
C1, C2 = 1e-4, 0.9      # Armijo、curvature 常數
n = 64
m = 3 * n + 1
x = np.linspace(0.0, 1.0, m)          # collocation points
def f(x): return -np.pi**2 * np.sin(np.pi * x)


fx = f(x)

# ---------------- 硬邊界模型 u(x) = x(1-x) N(x) ----------------


def unpack(theta):
    return theta[:n], theta[n:2*n], theta[2*n:]


def u(theta, x):
    c, w, b = unpack(theta)
    phi = x * (1.0 - x)
    t = np.tanh(np.outer(x, w) + b)            # (m, n)
    return phi * (t @ c)


def u_x(theta, x):
    c, w, b = unpack(theta)
    phi = x * (1.0 - x)
    phi_p = 1.0 - 2.0 * x
    t = np.tanh(np.outer(x, w) + b)
    s = 1.0 - t**2
    N = t @ c
    N_x = s @ (c * w)
    return phi_p * N + phi * N_x


def u_xx(theta, x):
    c, w, b = unpack(theta)
    phi = x * (1.0 - x)
    phi_p = 1.0 - 2.0 * x
    phi_pp = -2.0
    t = np.tanh(np.outer(x, w) + b)
    s = 1.0 - t**2
    h = -2.0 * t * s                           # tanh''(z)
    N = t @ c
    N_x = s @ (c * w)
    N_xx = h @ (c * w**2)
    return phi_pp * N + 2.0 * phi_p * N_x + phi * N_xx

# ---------------- Loss、梯度與 Jacobian ----------------


def loss(theta):
    r = u_xx(theta, x) - fx
    return 0.5 * np.sum(r**2)


def _u_xx_and_jac(theta):
    """同時回傳 u_xx 與 ∂(u_xx)/∂θ = [dc, dw, db]"""
    c, w, b = unpack(theta)
    phi = (x * (1.0 - x))[:, None]             # (m, 1)
    phi_p = (1.0 - 2.0 * x)[:, None]           # (m, 1)
    phi_pp = -2.0

    t = np.tanh(np.outer(x, w) + b)            # (m, n)
    s = 1.0 - t**2                             # tanh'(z)
    h = -2.0 * t * s                           # tanh''(z)
    hp = -2.0 * s * (1.0 - 3.0 * t**2)         # tanh'''(z)

    dc = phi_pp * t + 2.0 * phi_p * (w * s) + phi * (w**2 * h)
    db = c * (phi_pp * s + 2.0 * phi_p * (w * h) + phi * (w**2 * hp))
    dw = c * (2.0 * phi_p * s + 2.0 * phi * (w * h)) + x[:, None] * db

    uxx = dc @ c
    return uxx, dc, dw, db


def grad(theta):
    uxx, dc, dw, db = _u_xx_and_jac(theta)
    r = uxx - fx
    return np.concatenate([r @ dc, r @ dw, r @ db])


def jacobian(theta):
    _, dc, dw, db = _u_xx_and_jac(theta)
    return np.hstack([dc, dw, db])             # (m, 3n)


def cond_JtJ(theta):
    sv = np.linalg.svd(jacobian(theta), compute_uv=False)
    lam_max, lam_min = sv[0]**2, sv[-1]**2
    return lam_max / lam_min, lam_min, lam_max

# ---------------- Wolfe 線搜尋 (Armijo + Curvature) ----------------


def wolfe_line_search(theta, p, L0, g0, c1=C1, c2=C2, t0=1.0, max_iter=60):
    dg0 = g0 @ p
    lo, hi, t = 0.0, np.inf, t0
    for _ in range(max_iter):
        th = theta + t * p
        Lt = loss(th)
        if not np.isfinite(Lt) or Lt > L0 + c1 * t * dg0:
            hi = t
        else:
            gt = grad(th)
            if gt @ p < c2 * dg0:
                lo = t
            else:
                return t, Lt, gt
        t = 0.5 * (lo + hi) if np.isfinite(hi) else 2.0 * \
            lo if lo > 0 else 2.0 * t
    return t, Lt, grad(theta + t * p)


# ---------------- 初始化 ----------------
theta = np.concatenate([
    0.1 * np.random.randn(n),            # c
    np.random.uniform(-3, 3, n),         # w
    np.random.uniform(-3, 3, n),         # b
])

# ---------------- 梯度檢查 ----------------


def grad_check(theta, k=5, eps=1e-6):
    G = grad(theta)
    for i in np.random.choice(len(theta), k, replace=False):
        e = np.zeros_like(theta)
        e[i] = eps
        num = (loss(theta + e) - loss(theta - e)) / (2 * eps)
        print(f"idx {i:3d}: analytic={G[i]: .6e}  numeric={num: .6e}")


grad_check(theta)

# ---------------- 梯度下降 ----------------
max_iter, tol = 20000, 1e-8
cond_every = 1
print_every = 1
L0 = loss(theta)
L = L0
G = grad(theta)

hist = [L]
gn_hist = [np.linalg.norm(G)]
theta_hist = [theta.copy()]

kappa0, lam0, lmax0 = cond_JtJ(theta)
cond_iters, cond_hist, lam_min_hist, lam_max_hist = [
    0], [kappa0], [lam0], [lmax0]

for k in range(max_iter):
    gn = np.linalg.norm(G)
    if gn < tol:
        break
    p = -G
    tk, L, G_new = wolfe_line_search(theta, p, L, G)
    theta = theta + tk * p
    G = G_new

    hist.append(L)
    gn_hist.append(np.linalg.norm(G))
    theta_hist.append(theta.copy())

    if (k + 1) % cond_every == 0:
        kappa, lam_min, lam_max = cond_JtJ(theta)
        cond_iters.append(k + 1)
        cond_hist.append(kappa)
        lam_min_hist.append(lam_min)
        lam_max_hist.append(lam_max)
        if (k + 1) % print_every == 0:
            print(f"iter {k+1:6d}  L={L:.4e}  |grad|={gn_hist[-1]:.3e}  "
                  f"t_k={tk:.3e}  cond={kappa:.3e}  lam_min={lam_min:.3e}")

# ---------------- 結果統計 ----------------
xt = np.linspace(0, 1, 400)
ut = u(theta, xt)
err = np.max(np.abs(ut - np.sin(np.pi * xt)))
K = len(hist) - 1
print(f"Total K = {K}, final L = {L:.4e}, max|u_θ - sin(πx)| = {err:.3e}")

# ---------------- 三尺度繪圖工具 ----------------


def plot_three_scales(axes, ks, y, y_label, baseline=None, baseline_label=None):
    pos = y > 0

    # 1. log-log
    axes[0].loglog(ks[pos], y[pos], label=y_label)
    if baseline is not None:
        axes[0].loglog(ks, baseline, "--", label=baseline_label)
        axes[0].legend()
    axes[0].set_title("log-log")
    axes[0].set_xlabel("iteration $k$")
    axes[0].set_ylabel(y_label)
    axes[0].grid(True, which="both", alpha=0.3)

    # 2. semilog
    axes[1].semilogy(ks[pos], y[pos])
    axes[1].set_title("semilog")
    axes[1].set_xlabel("iteration $k$")
    axes[1].set_ylabel(y_label)
    axes[1].grid(True, which="both", alpha=0.3)

    # 3. (log(-log))-log，僅定義於 0 < y < 1
    valid = (y > 0) & (y < 1.0)
    if np.any(valid):
        axes[2].semilogx(ks[valid], np.log(-np.log(y[valid])))
    else:
        axes[2].text(0.5, 0.5, "No data in (0, 1)",
                     ha="center", va="center", transform=axes[2].transAxes)
    axes[2].set_title(r"$(\log(-\log))$-$\log$")
    axes[2].set_xlabel("iteration $k$")
    axes[2].set_ylabel(r"$\ln(-\ln($value$))$")
    axes[2].grid(True, which="both", alpha=0.3)


# ---------------- Figure 1: min_{j=1}^k ||∇L(θ_j)|| (1x3) ----------------
ks_all = np.arange(1, K + 1)
gn_min = np.minimum.accumulate(np.array(gn_hist[1:]))

lam_max_bound = max(lam_max_hist)
M = C1 * (1 - C2) / lam_max_bound
baseline = np.sqrt(L0 / (M * (ks_all + 1)))

fig1, ax1 = plt.subplots(1, 3, figsize=(15, 4.2))
plot_three_scales(
    ax1, ks_all, gn_min,
    y_label=r"$\min_{1\leq j\leq k}\|\nabla L(\theta_j)\|_2$",
    baseline=baseline,
    baseline_label=r"$\sqrt{L(\theta_0)/(c(k+1))}$"
)
fig1.suptitle(
    r"Minimum Gradient Norm vs Iteration ($k = 1 \dots K$)", fontsize=13)
plt.tight_layout()

# ---------------- Figure 2: ||θ_k - θ*|| & |L(θ_k) - L(θ*)| (2x3) ----------------
k_end = max(1, (3 * K) // 4)
ks_sub = np.arange(1, k_end + 1)

theta_arr = np.array(theta_hist)
theta_star = theta_arr[-1]
L_star = hist[-1]

theta_err = np.linalg.norm(theta_arr[1:k_end + 1] - theta_star, axis=1)
loss_err = np.abs(np.array(hist[1:k_end + 1]) - L_star)

fig2, ax2 = plt.subplots(2, 3, figsize=(15, 8))
plot_three_scales(
    ax2[0], ks_sub, theta_err,
    y_label=r"$\|\theta_k - \theta^*\|_2$"
)
plot_three_scales(
    ax2[1], ks_sub, loss_err,
    y_label=r"$|L(\theta_k) - L(\theta^*)|$"
)
fig2.suptitle(
    rf"Convergence to $\theta^*=\theta_K$ ($k = 1 \dots \lfloor 3K/4 \rfloor = {k_end}$)",
    fontsize=13
)
plt.tight_layout()

# ---------------- Figure 3: 誤差與 Residual 不等式驗證 (1x2) ----------------
u_exact = np.sin(np.pi * x)
ux_exact = np.pi * np.cos(np.pi * x)

e_l2 = np.empty(len(theta_hist))
ep_l2 = np.empty(len(theta_hist))
r_l2 = np.empty(len(theta_hist))

for k, th in enumerate(theta_hist):
    e = u_exact - u(th, x)
    ep = ux_exact - u_x(th, x)
    r = u_xx(th, x) - fx
    e_l2[k] = np.sqrt(np.mean(e**2))
    ep_l2[k] = np.sqrt(np.mean(ep**2))
    r_l2[k] = np.sqrt(np.mean(r**2))

ks_full = np.arange(len(theta_hist))

fig3, ax3 = plt.subplots(1, 2, figsize=(12, 4.5))

ax3[0].semilogy(ks_full, ep_l2, label=r"$\|e'\|_{L^2}$")
ax3[0].semilogy(ks_full, r_l2 / np.pi, "--",
                label=r"$\frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].set_title(r"$\|e'\|_{L^2} \leq \frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].set_xlabel("iteration $k$")
ax3[0].set_ylabel(r"$L^2$ norm")
ax3[0].legend()
ax3[0].grid(True, which="both", alpha=0.3)

ax3[1].semilogy(ks_full, e_l2, label=r"$\|e\|_{L^2}$")
ax3[1].semilogy(ks_full, r_l2 / (np.pi**2), "--",
                label=r"$\frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].set_title(r"$\|e\|_{L^2} \leq \frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].set_xlabel("iteration $k$")
ax3[1].set_ylabel(r"$L^2$ norm")
ax3[1].legend()
ax3[1].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
