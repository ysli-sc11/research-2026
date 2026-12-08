import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

# ================= 設定 =================
n = 64                                 # 神經元數
m = 3 * n + 1                          # collocation points 數
x = np.linspace(0.0, 1.0, m)


def f(x):
    return -np.pi**2 * np.sin(np.pi * x)


fx = f(x)

# 優化參數
max_iter, tol = 500, 1e-10
print_every = 50
mu_init = 1.0                          # LM 初始阻尼
mu_update_every = 2
div_factor = 1.3
mul_factor = 3.0
gn_rcond = 1e-12                       # GN 截斷 SVD 門檻


# ================= 硬邊界模型 u(x) = x(1-x) N(x) =================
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
    t = np.tanh(np.outer(x, w) + b)            # (m, n)
    s = 1.0 - t**2
    h = -2.0 * t * s                           # tanh''(z)
    N = t @ c
    N_x = s @ (c * w)
    N_xx = h @ (c * w**2)
    return phi_pp * N + 2.0 * phi_p * N_x + phi * N_xx


# ================= 殘差 / Loss / Jacobian / 梯度 =================
def residual(theta):
    """硬邊界下殘差向量 r 即為內部 PDE 殘差"""
    return u_xx(theta, x) - fx


def loss(theta):
    r = residual(theta)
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


def jacobian(theta):
    _, dc, dw, db = _u_xx_and_jac(theta)
    return np.hstack([dc, dw, db])             # (m, 3n)


def grad(theta):
    return jacobian(theta).T @ residual(theta)


# ================= 優化步：LM 與 GN =================
def lm_step(theta, mu):
    """p = -(J^T J + mu I)^{-1} J^T r，用 SVD 求解"""
    J = jacobian(theta)
    r = residual(theta)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    coef = S * (U.T @ r) / (S**2 + mu)
    p = -Vt.T @ coef
    lam_max, lam_min = S[0]**2, S[-1]**2
    return p, lam_max, lam_min


def gn_step(theta, rcond=1e-12):
    """p = -J^+ r（無阻尼 Gauss-Newton），用截斷 SVD 求解"""
    J = jacobian(theta)
    r = residual(theta)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    mask = S > rcond * S[0]
    coef = np.zeros_like(S)
    coef[mask] = (U.T @ r)[mask] / S[mask]
    p = -Vt.T @ coef
    lam_max, lam_min = S[0]**2, S[-1]**2
    return p, lam_max, lam_min


# ================= 共用訓練函式 =================
def run_optimizer(theta0, method="LM"):
    theta = theta0.copy()
    mu = mu_init if method == "LM" else 0.0

    L = loss(theta)
    G = grad(theta)
    L_prev = L

    hist = [L]
    gn_hist = [np.linalg.norm(G)]
    theta_hist = [theta.copy()]
    mu_hist = [mu]
    cond_hist, lam_min_hist, lam_max_hist = [], [], []

    print(f"\n================ Running {method} ================")
    for k in range(max_iter):
        if np.linalg.norm(G) < tol:
            break

        if method == "LM":
            p, lam_max, lam_min = lm_step(theta, mu)
        elif method == "GN":
            p, lam_max, lam_min = gn_step(theta, rcond=gn_rcond)
        else:
            raise ValueError(f"Unknown method: {method}")

        theta_next = theta + p
        L_next = loss(theta_next)

        # 防止無阻尼 GN 發散導致 NaN / Inf
        if not np.isfinite(L_next) or L_next > 1e12:
            print(f"[{method}] iter {k+1:4d} diverged (L={L_next:.3e}), stopping.")
            break

        theta = theta_next
        L = L_next
        G = grad(theta)

        if method == "LM" and (k + 1) % mu_update_every == 0:
            if L < L_prev:
                mu /= div_factor
            else:
                mu *= mul_factor
            L_prev = L

        hist.append(L)
        gn_hist.append(np.linalg.norm(G))
        theta_hist.append(theta.copy())
        mu_hist.append(mu)
        cond_val = (lam_max + mu) / max(lam_min + mu, 1e-30)
        cond_hist.append(cond_val)
        lam_min_hist.append(lam_min)
        lam_max_hist.append(lam_max)

        if (k + 1) % print_every == 0:
            print(f"[{method}] iter {k+1:4d}  L={L:.4e}  |grad|={gn_hist[-1]:.3e}  "
                  f"mu={mu:.3e}  cond={cond_val:.3e}  lam_min={lam_min:.3e}")

    xt = np.linspace(0, 1, 400)
    err = np.max(np.abs(u(theta, xt) - np.sin(np.pi * xt)))
    K = len(hist) - 1
    print(
        f"[{method}] Total K = {K}, final L = {L:.4e}, max |u - sin(pi x)| = {err:.3e}")

    return {
        "name": method,
        "theta": theta,
        "K": K,
        "hist": np.array(hist),
        "gn_hist": np.array(gn_hist),
        "theta_hist": np.array(theta_hist),
        "mu_hist": np.array(mu_hist),
        "cond_hist": np.array(cond_hist),
        "max_err": err,
    }


# ================= 初始化與梯度檢查 =================
theta0 = np.concatenate([
    0.1 * np.random.randn(n),            # c
    np.random.uniform(-3, 3, n),         # w
    np.random.uniform(-3, 3, n),         # b
])


def grad_check(theta, k=5, eps=1e-6):
    G = grad(theta)
    for i in np.random.choice(len(theta), k, replace=False):
        e = np.zeros_like(theta)
        e[i] = eps
        num = (loss(theta + e) - loss(theta - e)) / (2 * eps)
        print(f"idx {i:3d}: analytic={G[i]: .6e}  numeric={num: .6e}")


grad_check(theta0)

# ================= 執行 LM 與 GN =================
res_lm = run_optimizer(theta0, method="LM")
res_gn = run_optimizer(theta0, method="GN")
results = [res_lm, res_gn]


# ================= 三尺度繪圖工具（支援多條曲線） =================
def plot_three_scales_multi(axes, curves, y_label):
    """curves: list of (ks, y, label, style_kwargs)"""
    has_valid_loglog = False

    for ks, y, label, kwargs in curves:
        pos = y > 0
        if np.any(pos):
            axes[0].loglog(ks[pos], y[pos], label=label, **kwargs)
            axes[1].semilogy(ks[pos], y[pos], label=label, **kwargs)

        valid = (y > 0) & (y < 1.0)
        if np.any(valid):
            has_valid_loglog = True
            axes[2].semilogx(ks[valid], np.log(-np.log(y[valid])),
                             label=label, **kwargs)

    titles = ["log-log", "semilog", r"$(\log(-\log))$-$\log$"]
    ylabels = [y_label, y_label, r"$\ln(-\ln($value$))$"]

    for ax, title, yl in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_xlabel("iteration $k$")
        ax.set_ylabel(yl)
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

    if not has_valid_loglog:
        axes[2].text(0.5, 0.5, "No data in (0, 1)",
                     ha="center", va="center", transform=axes[2].transAxes)


styles = {
    "LM": {"color": "tab:blue", "linestyle": "-"},
    "GN": {"color": "tab:orange", "linestyle": "--"},
}

# ---------------- 圖 1: min_{1<=j<=k} ||∇L(θ_j)|| (1x3) ----------------
curves_gn_min = []
for res in results:
    if res["K"] >= 1:
        ks = np.arange(1, res["K"] + 1)
        gn_min = np.minimum.accumulate(res["gn_hist"][1:])
        curves_gn_min.append((ks, gn_min, res["name"], styles[res["name"]]))

fig1, ax1 = plt.subplots(1, 3, figsize=(15, 4.2))
plot_three_scales_multi(
    ax1, curves_gn_min,
    y_label=r"$\min_{1\leq j\leq k}\|\nabla L(\theta_j)\|_2$"
)
fig1.suptitle(
    r"LM vs GN: Minimum Gradient Norm vs Iteration ($k = 1 \dots K$)", fontsize=13)
plt.tight_layout()

# ---------------- 圖 2: ||θ_k - θ*|| & |L(θ_k) - L(θ*)| (2x3) ----------------
curves_theta_err = []
curves_loss_err = []

for res in results:
    if res["K"] >= 1:
        k_end = max(1, (3 * res["K"]) // 4)
        ks_sub = np.arange(1, k_end + 1)
        theta_star = res["theta_hist"][-1]
        L_star = res["hist"][-1]

        theta_err = np.linalg.norm(
            res["theta_hist"][1:k_end + 1] - theta_star, axis=1)
        loss_err = np.abs(res["hist"][1:k_end + 1] - L_star)

        label = f"{res['name']} (K={res['K']})"
        curves_theta_err.append(
            (ks_sub, theta_err, label, styles[res["name"]]))
        curves_loss_err.append((ks_sub, loss_err, label, styles[res["name"]]))

fig2, ax2 = plt.subplots(2, 3, figsize=(15, 8))
plot_three_scales_multi(
    ax2[0], curves_theta_err,
    y_label=r"$\|\theta_k - \theta^*\|_2$"
)
plot_three_scales_multi(
    ax2[1], curves_loss_err,
    y_label=r"$|L(\theta_k) - L(\theta^*)|$"
)
fig2.suptitle(
    r"LM vs GN: Convergence to $\theta^*=\theta_K$ ($k = 1 \dots \lfloor 3K/4 \rfloor$)",
    fontsize=13
)
plt.tight_layout()

# ---------------- 圖 3: 誤差與 Residual 不等式驗證 (2x2: 上排 LM，下排 GN) ----------------
u_exact = np.sin(np.pi * x)
ux_exact = np.pi * np.cos(np.pi * x)

fig3, ax3 = plt.subplots(2, 2, figsize=(12, 8))

for row, res in enumerate(results):
    th_hist = res["theta_hist"]
    e_l2 = np.empty(len(th_hist))
    ep_l2 = np.empty(len(th_hist))
    r_l2 = np.empty(len(th_hist))

    for k, th in enumerate(th_hist):
        e = u_exact - u(th, x)
        ep = ux_exact - u_x(th, x)
        r = residual(th)
        e_l2[k] = np.sqrt(np.mean(e**2))
        ep_l2[k] = np.sqrt(np.mean(ep**2))
        r_l2[k] = np.sqrt(np.mean(r**2))

    ks_full = np.arange(len(th_hist))
    name = res["name"]

    ax3[row, 0].semilogy(ks_full, ep_l2, label=r"$\|e'\|_{L^2}$")
    ax3[row, 0].semilogy(ks_full, r_l2 / np.pi, "--",
                         label=r"$\frac{1}{\pi}\|r\|_{L^2}$")
    ax3[row, 0].set_title(
        rf"{name}: $\|e'\|_{{L^2}} \leq \frac{{1}}{{\pi}}\|r\|_{{L^2}}$")
    ax3[row, 0].set_xlabel("iteration $k$")
    ax3[row, 0].set_ylabel(r"$L^2$ norm")
    ax3[row, 0].legend()
    ax3[row, 0].grid(True, which="both", alpha=0.3)

    ax3[row, 1].semilogy(ks_full, e_l2, label=r"$\|e\|_{L^2}$")
    ax3[row, 1].semilogy(ks_full, r_l2 / (np.pi**2), "--",
                         label=r"$\frac{1}{\pi^2}\|r\|_{L^2}$")
    ax3[row, 1].set_title(
        rf"{name}: $\|e\|_{{L^2}} \leq \frac{{1}}{{\pi^2}}\|r\|_{{L^2}}$")
    ax3[row, 1].set_xlabel("iteration $k$")
    ax3[row, 1].set_ylabel(r"$L^2$ norm")
    ax3[row, 1].legend()
    ax3[row, 1].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
