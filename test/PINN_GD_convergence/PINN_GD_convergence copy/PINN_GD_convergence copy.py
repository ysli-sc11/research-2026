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

# ---------------- Wolfe 線搜尋 ----------------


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

# ---------------- 共用訓練函式 (Wolfe / Fixed LR) ----------------


def run_gd(theta_init, mode="wolfe", lr=1e-4, max_iter=20000, tol=1e-8,
           cond_every=1000, print_every=1000):
    theta = theta_init.copy()
    L0 = loss(theta)
    L = L0
    G = grad(theta)

    hist = [L]
    gn_hist = [np.linalg.norm(G)]
    theta_hist = [theta.copy()]

    kappa0, lam0, lmax0 = cond_JtJ(theta)
    lam_max_hist = [lmax0]

    for k in range(max_iter):
        gn = np.linalg.norm(G)
        if gn < tol:
            break
        p = -G

        if mode == "wolfe":
            tk, L, G_new = wolfe_line_search(theta, p, L, G)
        elif mode == "fixed":
            tk = lr
            L = loss(theta + tk * p)
            if not np.isfinite(L) or L > 1e12:
                print(f"[{mode}] diverged at iter {k+1} (lr={lr:.2e})")
                break
            G_new = grad(theta + tk * p)
        else:
            raise ValueError("mode must be 'wolfe' or 'fixed'")

        theta = theta + tk * p
        G = G_new

        hist.append(L)
        gn_hist.append(np.linalg.norm(G))
        theta_hist.append(theta.copy())

        if (k + 1) % cond_every == 0:
            kappa, lam_min, lam_max = cond_JtJ(theta)
            lam_max_hist.append(lam_max)
            if (k + 1) % print_every == 0:
                print(f"[{mode:5s}] iter {k+1:6d}  L={L:.4e}  |grad|={gn_hist[-1]:.3e}  "
                      f"t_k={tk:.3e}  cond={kappa:.3e}")

    return {
        "theta": theta,
        "L0": L0,
        "hist": np.array(hist),
        "gn_hist": np.array(gn_hist),
        "theta_hist": np.array(theta_hist),
        "lam_max_hist": lam_max_hist,
    }


# ---------------- 初始化與梯度檢查 ----------------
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

# ---------------- 執行 Wolfe 與 Fixed LR ----------------
max_iter, tol = 20000, 1e-8
_, _, lmax0 = cond_JtJ(theta0)
lr_fixed = 1.0 / lmax0                   # 也可手動指定，例如 1e-4
print(f"Using fixed lr = {lr_fixed:.3e} (1 / lam_max(theta0))")

res_wolfe = run_gd(theta0, mode="wolfe", max_iter=max_iter, tol=tol)
res_fixed = run_gd(theta0, mode="fixed", lr=lr_fixed,
                   max_iter=max_iter, tol=tol)

xt = np.linspace(0, 1, 400)
for name, res in [("Wolfe", res_wolfe), (f"Fixed (lr={lr_fixed:.1e})", res_fixed)]:
    err = np.max(np.abs(u(res["theta"], xt) - np.sin(np.pi * xt)))
    K = len(res["hist"]) - 1
    print(
        f"{name:22s}: K={K:6d}, final L={res['hist'][-1]:.4e}, max|e|={err:.3e}")

# ---------------- 三尺度繪圖工具 (支援多條曲線) ----------------


def plot_three_scales_multi(axes, curves, y_label):
    """
    curves: list of dict(ks, y, label, style)
    由左至右依序繪製 log-log、semilog、(log(-log))-log
    """
    has_valid_ll = False
    for c in curves:
        ks, y = c["ks"], c["y"]
        label = c["label"]
        style = c.get("style", "-")
        pos = y > 0

        # 1. log-log
        axes[0].loglog(ks[pos], y[pos], style, label=label)

        # 2. semilog
        axes[1].semilogy(ks[pos], y[pos], style, label=label)

        # 3. (log(-log))-log，僅定義於 0 < y < 1
        valid = (y > 0) & (y < 1.0)
        if np.any(valid):
            axes[2].semilogx(
                ks[valid], np.log(-np.log(y[valid])), style, label=label)
            has_valid_ll = True

    titles = ["log-log", "semilog", r"$(\log(-\log))$-$\log$"]
    ylabels = [y_label, y_label, r"$\ln(-\ln($value$))$"]
    for i in range(3):
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("iteration $k$")
        axes[i].set_ylabel(ylabels[i])
        axes[i].grid(True, which="both", alpha=0.3)
        if i < 2 or has_valid_ll:
            axes[i].legend()
    if not has_valid_ll:
        axes[2].text(0.5, 0.5, "No data in (0, 1)",
                     ha="center", va="center", transform=axes[2].transAxes)


# ---------------- Figure 1: min_{j=1}^k ||∇L(θ_j)|| (1x3) ----------------
def get_gn_min(res):
    K = len(res["hist"]) - 1
    ks = np.arange(1, K + 1)
    gn_min = np.minimum.accumulate(res["gn_hist"][1:])
    return ks, gn_min


ks_w, gn_min_w = get_gn_min(res_wolfe)
ks_f, gn_min_f = get_gn_min(res_fixed)

lam_max_bound = max(res_wolfe["lam_max_hist"])
M = C1 * (1 - C2) / lam_max_bound
theory_bound = np.sqrt(res_wolfe["L0"] / (M * (ks_w + 1)))

fig1, ax1 = plt.subplots(1, 3, figsize=(15, 4.2))
plot_three_scales_multi(
    ax1,
    [
        {"ks": ks_w, "y": gn_min_w, "label": "Wolfe", "style": "-"},
        {"ks": ks_f, "y": gn_min_f,
            "label": f"Fixed LR ({lr_fixed:.1e})", "style": "-."},
    ],
    y_label=r"$\min_{1\leq j\leq k}\|\nabla L(\theta_j)\|_2$",
)
ax1[0].loglog(ks_w, theory_bound, "--", color="gray",
              label=r"$\sqrt{L(\theta_0)/(c(k+1))}$")
ax1[0].legend()
fig1.suptitle(
    r"Minimum Gradient Norm vs Iteration ($k = 1 \dots K$)", fontsize=13)
plt.tight_layout()

# ---------------- Figure 2: ||θ_k - θ*|| & |L(θ_k) - L(θ*)| (2x3) ----------------


def get_conv_err(res):
    K = len(res["hist"]) - 1
    k_end = max(1, (3 * K) // 4)
    ks = np.arange(1, k_end + 1)
    th_star = res["theta_hist"][-1]
    L_star = res["hist"][-1]
    th_err = np.linalg.norm(res["theta_hist"][1:k_end + 1] - th_star, axis=1)
    L_err = np.abs(res["hist"][1:k_end + 1] - L_star)
    return ks, th_err, L_err


ks_ws, th_err_w, L_err_w = get_conv_err(res_wolfe)
ks_fs, th_err_f, L_err_f = get_conv_err(res_fixed)

fig2, ax2 = plt.subplots(2, 3, figsize=(15, 8))
plot_three_scales_multi(
    ax2[0],
    [
        {"ks": ks_ws, "y": th_err_w, "label": "Wolfe", "style": "-"},
        {"ks": ks_fs, "y": th_err_f,
            "label": f"Fixed LR ({lr_fixed:.1e})", "style": "-."},
    ],
    y_label=r"$\|\theta_k - \theta^*\|_2$",
)
plot_three_scales_multi(
    ax2[1],
    [
        {"ks": ks_ws, "y": L_err_w, "label": "Wolfe", "style": "-"},
        {"ks": ks_fs, "y": L_err_f,
            "label": f"Fixed LR ({lr_fixed:.1e})", "style": "-."},
    ],
    y_label=r"$|L(\theta_k) - L(\theta^*)|$",
)
fig2.suptitle(
    r"Convergence to $\theta^*=\theta_K$ ($k = 1 \dots \lfloor 3K/4 \rfloor$)", fontsize=13)
plt.tight_layout()

# ---------------- Figure 3: 誤差與 Residual 不等式驗證 (1x2) ----------------
u_exact = np.sin(np.pi * x)
ux_exact = np.pi * np.cos(np.pi * x)


def compute_l2_norms(theta_hist):
    n_steps = len(theta_hist)
    e_l2 = np.empty(n_steps)
    ep_l2 = np.empty(n_steps)
    r_l2 = np.empty(n_steps)
    for k, th in enumerate(theta_hist):
        e = u_exact - u(th, x)
        ep = ux_exact - u_x(th, x)
        r = u_xx(th, x) - fx
        e_l2[k] = np.sqrt(np.mean(e**2))
        ep_l2[k] = np.sqrt(np.mean(ep**2))
        r_l2[k] = np.sqrt(np.mean(r**2))
    return np.arange(n_steps), e_l2, ep_l2, r_l2


ks_w_full, e_w, ep_w, r_w = compute_l2_norms(res_wolfe["theta_hist"])
ks_f_full, e_f, ep_f, r_f = compute_l2_norms(res_fixed["theta_hist"])

fig3, ax3 = plt.subplots(1, 2, figsize=(13, 4.8))

# 左圖: ||e'||_{L^2} vs (1/pi) ||r||_{L^2}
ax3[0].semilogy(ks_w_full, ep_w, "C0-", label=r"Wolfe: $\|e'\|_{L^2}$")
ax3[0].semilogy(ks_w_full, r_w / np.pi, "C0--",
                label=r"Wolfe: $\frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].semilogy(ks_f_full, ep_f, "C1-", label=r"Fixed LR: $\|e'\|_{L^2}$")
ax3[0].semilogy(ks_f_full, r_f / np.pi, "C1--",
                label=r"Fixed LR: $\frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].set_title(r"$\|e'\|_{L^2} \leq \frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].set_xlabel("iteration $k$")
ax3[0].set_ylabel(r"$L^2$ norm")
ax3[0].legend()
ax3[0].grid(True, which="both", alpha=0.3)

# 右圖: ||e||_{L^2} vs (1/pi^2) ||r||_{L^2}
ax3[1].semilogy(ks_w_full, e_w, "C0-", label=r"Wolfe: $\|e\|_{L^2}$")
ax3[1].semilogy(ks_w_full, r_w / (np.pi**2), "C0--",
                label=r"Wolfe: $\frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].semilogy(ks_f_full, e_f, "C1-", label=r"Fixed LR: $\|e\|_{L^2}$")
ax3[1].semilogy(ks_f_full, r_f / (np.pi**2), "C1--",
                label=r"Fixed LR: $\frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].set_title(r"$\|e\|_{L^2} \leq \frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].set_xlabel("iteration $k$")
ax3[1].set_ylabel(r"$L^2$ norm")
ax3[1].legend()
ax3[1].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
