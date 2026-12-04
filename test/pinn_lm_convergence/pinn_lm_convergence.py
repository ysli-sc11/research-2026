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

# LM / damped Gauss-Newton 參數
max_iter, tol = 500, 1e-10
print_every = 1
mu = 1.0                               # 初始阻尼
mu_update_every = 2
div_factor = 1.3
mul_factor = 3.0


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


# ================= Damped Gauss-Newton (LM) 步 =================
def lm_step(theta, mu):
    """p = -(J^T J + mu I)^{-1} J^T r，用 SVD 求解"""
    J = jacobian(theta)
    r = residual(theta)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    coef = S * (U.T @ r) / (S**2 + mu)
    p = -Vt.T @ coef
    lam_max, lam_min = S[0]**2, S[-1]**2
    return p, lam_max, lam_min


# ================= 初始化 =================
theta = np.concatenate([
    0.1 * np.random.randn(n),            # c
    np.random.uniform(-3, 3, n),         # w
    np.random.uniform(-3, 3, n),         # b
])


# ================= 檢查：grad = J^T r，並與數值梯度比對 =================
def grad_check(theta, k=5, eps=1e-6):
    G = grad(theta)
    for i in np.random.choice(len(theta), k, replace=False):
        e = np.zeros_like(theta)
        e[i] = eps
        num = (loss(theta + e) - loss(theta - e)) / (2 * eps)
        print(f"idx {i:3d}: analytic={G[i]: .6e}  numeric={num: .6e}")


grad_check(theta)

# ================= 訓練 =================
L0 = loss(theta)
L = L0
G = grad(theta)
L_prev = L

hist = [L]
gn_hist = [np.linalg.norm(G)]
theta_hist = [theta.copy()]
mu_hist = [mu]
cond_iters, cond_hist, lam_min_hist, lam_max_hist = [], [], [], []

for k in range(max_iter):
    if np.linalg.norm(G) < tol:
        break

    p, lam_max, lam_min = lm_step(theta, mu)
    theta = theta + p                  # θ_{k+1} = θ_k - (JᵀJ + μI)^{-1} Jᵀ r
    L = loss(theta)
    G = grad(theta)

    # ---- μ 更新 ----
    if (k + 1) % mu_update_every == 0:
        if L < L_prev:
            mu /= div_factor
        else:
            mu *= mul_factor
        L_prev = L

    hist.append(L)
    gn_hist.append(np.linalg.norm(G))
    theta_hist.append(theta.copy())
    mu_hist.append(mu)
    cond_iters.append(k + 1)
    cond_hist.append((lam_max + mu) / (lam_min + mu))
    lam_min_hist.append(lam_min)
    lam_max_hist.append(lam_max)

    if (k + 1) % print_every == 0:
        print(f"iter {k+1:4d}  L={L:.4e}  |grad|={gn_hist[-1]:.3e}  "
              f"mu={mu:.3e}  cond={cond_hist[-1]:.3e}  lam_min={lam_min:.3e}")

# ================= 結果統計 =================
xt = np.linspace(0, 1, 400)
err = np.max(np.abs(u(theta, xt) - np.sin(np.pi * xt)))
K = len(hist) - 1
print(f"\nTotal K = {K}, final L = {L:.4e}, max |u - sin(pi x)| = {err:.3e}")


# ================= 三尺度繪圖工具 =================
def plot_three_scales(axes, ks, y, y_label):
    """在 3 個子圖由左至右依序繪製 log-log、semilog、(log(-log))-log"""
    pos = y > 0

    # 1. log-log
    if np.any(pos):
        axes[0].loglog(ks[pos], y[pos])
    axes[0].set_title("log-log")
    axes[0].set_xlabel("iteration $k$")
    axes[0].set_ylabel(y_label)
    axes[0].grid(True, which="both", alpha=0.3)

    # 2. semilog
    if np.any(pos):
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


# ---------------- 圖 1: min_{1<=j<=k} ||∇L(θ_j)|| (1x3) ----------------
ks_all = np.arange(1, K + 1)
gn_min = np.minimum.accumulate(np.array(gn_hist[1:]))

fig1, ax1 = plt.subplots(1, 3, figsize=(15, 4.2))
plot_three_scales(
    ax1, ks_all, gn_min,
    y_label=r"$\min_{1\leq j\leq k}\|\nabla L(\theta_j)\|_2$"
)
fig1.suptitle(
    r"LM: Minimum Gradient Norm vs Iteration ($k = 1 \dots K$)", fontsize=13)
plt.tight_layout()

# ---------------- 圖 2: ||θ_k - θ*|| & |L(θ_k) - L(θ*)| (2x3, k = 1..3K/4) ----------------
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
    rf"LM: Convergence to $\theta^*=\theta_K$ ($k = 1 \dots \lfloor 3K/4 \rfloor = {k_end}$)",
    fontsize=13
)
plt.tight_layout()

# ---------------- 圖 3: 誤差與 Residual 不等式驗證 (1x2) ----------------
u_exact = np.sin(np.pi * x)
ux_exact = np.pi * np.cos(np.pi * x)

e_l2 = np.empty(len(theta_hist))
ep_l2 = np.empty(len(theta_hist))
r_l2 = np.empty(len(theta_hist))

for k, th in enumerate(theta_hist):
    e = u_exact - u(th, x)
    ep = ux_exact - u_x(th, x)
    r = residual(th)
    e_l2[k] = np.sqrt(np.mean(e**2))
    ep_l2[k] = np.sqrt(np.mean(ep**2))
    r_l2[k] = np.sqrt(np.mean(r**2))

ks_full = np.arange(len(theta_hist))

fig3, ax3 = plt.subplots(1, 2, figsize=(12, 4.5))

ax3[0].semilogy(ks_full, ep_l2, label=r"$\|e'\|_{L^2}$")
ax3[0].semilogy(ks_full, r_l2 / np.pi, "--",
                label=r"$\frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].set_title(r"LM: $\|e'\|_{L^2} \leq \frac{1}{\pi}\|r\|_{L^2}$")
ax3[0].set_xlabel("iteration $k$")
ax3[0].set_ylabel(r"$L^2$ norm")
ax3[0].legend()
ax3[0].grid(True, which="both", alpha=0.3)

ax3[1].semilogy(ks_full, e_l2, label=r"$\|e\|_{L^2}$")
ax3[1].semilogy(ks_full, r_l2 / (np.pi**2), "--",
                label=r"$\frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].set_title(r"LM: $\|e\|_{L^2} \leq \frac{1}{\pi^2}\|r\|_{L^2}$")
ax3[1].set_xlabel("iteration $k$")
ax3[1].set_ylabel(r"$L^2$ norm")
ax3[1].legend()
ax3[1].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
