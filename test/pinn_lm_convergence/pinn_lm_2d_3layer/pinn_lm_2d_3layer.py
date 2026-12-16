import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

# ================= 1. 問題與訓練設定 =================
nu = 0.0001
T = 1.0                                 # 終止時間
# 3 層 tanh 隱藏層 (3->20->20->20->1，總參數 940)
hidden_dims = [20, 20, 20]
layer_dims = [3] + hidden_dims + [1]    # 輸入為 [cos(pi x), sin(pi x), t]
# collocation points 網格 (m = 1280 > 940)
nx_col, nt_col = 32, 40

# 建立內部 collocation points (x in [-1, 1), t in (0, T])
x_1d = np.linspace(-1.0, 1.0, nx_col, endpoint=False)
t_1d = np.linspace(T / nt_col, T, nt_col)
XX, TT = np.meshgrid(x_1d, t_1d, indexing="ij")
xc = XX.ravel()                         # (m,)
tc = TT.ravel()                         # (m,)
m = len(xc)

# 預先計算週期特徵與初始條件
Cx = np.cos(np.pi * xc)
Sx = np.sin(np.pi * xc)
Cx_x = -np.pi * Sx
Sx_x = np.pi * Cx
Cx_xx = -(np.pi**2) * Cx
Sx_xx = -(np.pi**2) * Sx

# 網路第 0 層輸入與其 (t, x, xx) 導數，形狀皆為 (m, 3)
H0 = np.column_stack([Cx, Sx, tc])
H0_t = np.column_stack([np.zeros(m), np.zeros(m), np.ones(m)])
H0_x = np.column_stack([Cx_x, Sx_x, np.zeros(m)])
H0_xx = np.column_stack([Cx_xx, Sx_xx, np.zeros(m)])


def u0_func(x):
    return 0.6 * np.cos(2.0 * np.pi * x) + 0.4 * np.cos(4.0 * np.pi * x)


def u0_xx_func(x):
    return -0.6 * (2.0 * np.pi)**2 * np.cos(2.0 * np.pi * x) \
           - 0.4 * (4.0 * np.pi)**2 * np.cos(4.0 * np.pi * x)


u0_c = u0_func(xc)
u0_xx_c = u0_xx_func(xc)


# ================= 2. ETDRK4 參考解 (Kassam & Trefethen 2005) =================
def solve_allen_cahn_etdrk4(Nx=256, T_end=1.0, dt=1e-3, save_every=10):
    x = -1.0 + 2.0 * np.arange(Nx) / Nx
    k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=2.0 / Nx)
    L_op = -nu * (k**2)                 # 線性擴散算子

    E = np.exp(dt * L_op)
    E2 = np.exp(0.5 * dt * L_op)

    # 複平面圓周積分避免 L_op = 0 時的數值消去誤差
    M = 32
    r_contour = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L_op[:, None] + r_contour[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4.0 - LR + np.exp(LR) *
                      (4.0 - 3.0 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2.0 + LR + np.exp(LR) *
                      (-2.0 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4.0 - 3.0 * LR - LR**2 +
                      np.exp(LR) * (4.0 - LR)) / LR**3, axis=1))

    u = u0_func(x)
    v = np.fft.fft(u)

    n_steps = int(round(T_end / dt))
    t_list = [0.0]
    u_list = [u.copy()]

    def N_hat(v_hat):
        u_phys = np.real(np.fft.ifft(v_hat))
        return np.fft.fft(5.0 * u_phys - 5.0 * u_phys**3)

    for step in range(1, n_steps + 1):
        Nv = N_hat(v)
        a = E2 * v + Q * Nv
        Na = N_hat(a)
        b = E2 * v + Q * Na
        Nb = N_hat(b)
        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = N_hat(c)
        v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc

        if step % save_every == 0:
            t_list.append(step * dt)
            u_list.append(np.real(np.fft.ifft(v)))

    return x, np.array(t_list), np.array(u_list).T  # shape: (Nx, Nt)


x_ref, t_ref, u_ref = solve_allen_cahn_etdrk4(
    Nx=512, T_end=T, dt=5e-4, save_every=1)
X_ref, T_ref = np.meshgrid(x_ref, t_ref, indexing="ij")


# ================= 3. 硬邊界 + 硬初始條件 3 層神經網路 =================
def init_theta(dims):
    """Xavier 初始化 3 層隱藏層 + 輸出層權重"""
    parts = []
    # 3 層隱藏層 (W, b)
    for d_in, d_out in zip(dims[:-2], dims[1:-1]):
        limit = np.sqrt(6.0 / (d_in + d_out))
        W = np.random.uniform(-limit, limit, (d_in, d_out))
        b = np.zeros(d_out)
        parts.extend([W.ravel(), b])
    # 輸出層 c (無 bias，或可由前層吸收)
    c = 0.1 * np.random.randn(dims[-2])
    parts.append(c)
    return np.concatenate(parts)


def unpack(theta):
    """回傳 [(W1, b1), (W2, b2), (W3, b3)], c"""
    layers = []
    idx = 0
    for d_in, d_out in zip(layer_dims[:-2], layer_dims[1:-1]):
        w_size = d_in * d_out
        W = theta[idx:idx + w_size].reshape(d_in, d_out)
        idx += w_size
        b = theta[idx:idx + d_out]
        idx += d_out
        layers.append((W, b))
    c = theta[idx:idx + layer_dims[-2]]
    return layers, c


def u_eval(theta, x, t):
    """在任意 (x, t) 陣列上評估 u_theta(x, t)"""
    layers, c = unpack(theta)
    h = np.column_stack([np.cos(np.pi * x), np.sin(np.pi * x), t])
    for W, b in layers:
        h = np.tanh(h @ W + b)
    return u0_func(x) + t * (h @ c)


def residual_and_jacobian(theta):
    """同時回傳 PDE 殘差 r (m,) 與 3 層網路解析 Jacobian J (m, P)"""
    layers, c = unpack(theta)

    # ---- 前向傳播 (同步傳播 h, h_t, h_x, h_xx) ----
    h, ht, hx, hxx = H0, H0_t, H0_x, H0_xx
    cache = []

    for W, b in layers:
        z = h @ W + b
        zt = ht @ W
        zx = hx @ W
        zxx = hxx @ W

        sig = np.tanh(z)
        sig1 = 1.0 - sig**2
        sig2 = -2.0 * sig * sig1
        sig3 = -2.0 * sig1 * (1.0 - 3.0 * sig**2)

        cache.append((h, ht, hx, hxx, W, zt, zx, zxx, sig1, sig2, sig3))

        h = sig
        ht = sig1 * zt
        hx = sig1 * zx
        hxx = sig2 * (zx**2) + sig1 * zxx

    # 輸出層 N, N_t, N_xx
    N = h @ c
    N_t = ht @ c
    N_xx = hxx @ c

    u_val = u0_c + tc * N
    ut_val = N + tc * N_t
    uxx_val = u0_xx_c + tc * N_xx

    # PDE 殘差 r = u_t - nu * u_xx + 5 u^3 - 5 u
    r = ut_val - nu * uxx_val + 5.0 * u_val**3 - 5.0 * u_val

    # ---- 逐樣本向量化反向傳播計算 Jacobian J = ∂r/∂θ ----
    # r = alpha * N + beta * N_t + gamma * N_xx + (與 θ 無關項)
    alpha = 1.0 + tc * (15.0 * u_val**2 - 5.0)
    beta = tc
    gamma = -nu * tc

    # 輸出層 c 的 Jacobian (m, d_last)
    J_c = alpha[:, None] * h + beta[:, None] * ht + gamma[:, None] * hxx

    # 初始化傳回最後一層隱藏層的伴隨變數 (adjoints)
    hb = alpha[:, None] * c[None, :]
    htb = beta[:, None] * c[None, :]
    hxb = np.zeros_like(hb)
    hxxb = gamma[:, None] * c[None, :]

    J_layers = []
    for h_in, ht_in, hx_in, hxx_in, W, zt, zx, zxx, sig1, sig2, sig3 in reversed(cache):
        # 通過 tanh 活化函數與其導數
        zxxb = hxxb * sig1
        zxb = hxb * sig1 + 2.0 * hxxb * sig2 * zx
        ztb = htb * sig1
        zb = (hb * sig1
              + htb * sig2 * zt
              + hxb * sig2 * zx
              + hxxb * (sig3 * (zx**2) + sig2 * zxx))

        # 該層參數 (W, b) 的逐樣本梯度
        J_b = zb  # (m, d_out)
        J_W = (np.einsum("mi,mj->mij", h_in, zb)
               + np.einsum("mi,mj->mij", ht_in, ztb)
               + np.einsum("mi,mj->mij", hx_in, zxb)
               + np.einsum("mi,mj->mij", hxx_in, zxxb)).reshape(m, -1)
        J_layers.append((J_W, J_b))

        # 傳回上一層
        hb = zb @ W.T
        htb = ztb @ W.T
        hxb = zxb @ W.T
        hxxb = zxxb @ W.T

    # 依參數順序組合成 Jacobian J (m, P)
    J_parts = []
    for J_W, J_b in reversed(J_layers):
        J_parts.extend([J_W, J_b])
    J_parts.append(J_c)
    J = np.hstack(J_parts)
    return r, J


def loss(theta):
    r, _ = residual_and_jacobian(theta)
    return 0.5 * np.sum(r**2)


def grad(theta):
    r, J = residual_and_jacobian(theta)
    return J.T @ r


# ================= 4. 優化步：僅保留 LM（註解 GN、GD-Wolfe） =================
def lm_step(r, J, mu):
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    coef = S * (U.T @ r) / (S**2 + mu)
    p = -Vt.T @ coef
    return p, S[0]**2, S[-1]**2


# def gn_step(r, J, rcond=1e-8):
#     U, S, Vt = np.linalg.svd(J, full_matrices=False)
#     mask = S > rcond * S[0]
#     coef = np.zeros_like(S)
#     coef[mask] = (U.T @ r)[mask] / S[mask]
#     p = -Vt.T @ coef
#     return p, S[0]**2, S[-1]**2


# def wolfe_line_search(theta, p, L0, g0, c1=1e-4, c2=0.9, t0=1.0, max_iter=60):
#     dg0 = g0 @ p
#     lo, hi, t = 0.0, np.inf, t0
#     for _ in range(max_iter):
#         th = theta + t * p
#         r_t, J_t = residual_and_jacobian(th)
#         Lt = 0.5 * np.sum(r_t**2)
#         if not np.isfinite(Lt) or Lt > L0 + c1 * t * dg0:
#             hi = t
#         else:
#             gt = J_t.T @ r_t
#             if gt @ p < c2 * dg0:
#                 lo = t
#             else:
#                 return t, Lt, r_t, J_t, gt
#         t = 0.5 * (lo + hi) if np.isfinite(hi) else (2.0 *
#                                                      lo if lo > 0 else 2.0 * t)
#     th = theta + t * p
#     r_t, J_t = residual_and_jacobian(th)
#     return t, 0.5 * np.sum(r_t**2), r_t, J_t, J_t.T @ r_t


# ================= 5. 共用訓練函式 =================
def run_optimizer(theta0, method="LM", max_iter=300, tol=1e-8,
                  mu_init=1.0, mu_update_every=2, div_factor=1.3, mul_factor=3.0,
                  gn_rcond=1e-12, print_every=50):
    theta = theta0.copy()
    mu = mu_init if method == "LM" else 0.0

    r, J = residual_and_jacobian(theta)
    L = 0.5 * np.sum(r**2)
    G = J.T @ r
    L_prev = L

    hist = [L]
    gn_hist = [np.linalg.norm(G)]
    theta_hist = [theta.copy()]

    print(f"\n================ Running {method} ================")
    for k in range(max_iter):
        if gn_hist[-1] < tol:
            break

        if method == "LM":
            p, lam_max, lam_min = lm_step(r, J, mu)
            theta_next = theta + p
            r_next, J_next = residual_and_jacobian(theta_next)
            L_next = 0.5 * np.sum(r_next**2)
            G_next = J_next.T @ r_next

        # elif method == "GN":
        #     p, lam_max, lam_min = gn_step(r, J, rcond=gn_rcond)
        #     theta_next = theta + p
        #     r_next, J_next = residual_and_jacobian(theta_next)
        #     L_next = 0.5 * np.sum(r_next**2)
        #     G_next = J_next.T @ r_next

        # elif method == "GD-Wolfe":
        #     p = -G
        #     tk, L_next, r_next, J_next, G_next = wolfe_line_search(
        #         theta, p, L, G)
        #     theta_next = theta + tk * p
        #     lam_max = lam_min = np.nan

        else:
            raise ValueError(f"Unknown method: {method}")

        if not np.isfinite(L_next) or L_next > 1e12:
            print(f"[{method}] iter {k+1:4d} diverged (L={L_next:.3e}), stopping.")
            break

        theta, r, J, L, G = theta_next, r_next, J_next, L_next, G_next

        if method == "LM" and (k + 1) % mu_update_every == 0:
            if L < L_prev:
                mu /= div_factor
            else:
                mu *= mul_factor
            L_prev = L

        hist.append(L)
        gn_hist.append(np.linalg.norm(G))
        theta_hist.append(theta.copy())

        if (k + 1) % print_every == 0:
            print(
                f"[{method:8s}] iter {k+1:4d}  L={L:.4e}  |grad|={gn_hist[-1]:.3e}  mu={mu:.2e}")

    # 與 ETDRK4 參考解比較
    u_pred = u_eval(theta, X_ref.ravel(), T_ref.ravel()).reshape(u_ref.shape)
    rel_l2 = np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref)
    max_err = np.max(np.abs(u_pred - u_ref))
    K = len(hist) - 1
    print(f"[{method}] Total K={K}, final L={L:.4e}, Rel L2={rel_l2:.3e}, Max err={max_err:.3e}")

    return {
        "name": method, "theta": theta, "K": K,
        "hist": np.array(hist), "gn_hist": np.array(gn_hist),
        "theta_hist": np.array(theta_hist),
        "u_pred": u_pred, "rel_l2": rel_l2, "max_err": max_err,
    }


# ================= 6. 初始化、ETDRK4 網格收斂驗證與梯度檢查 =================
theta0 = init_theta(layer_dims)
print(
    f"3-Layer MLP Architecture: {layer_dims}, Total parameters = {len(theta0)}, Collocation points m = {m}")


def grad_check(theta, k=6, eps=1e-6):
    G = grad(theta)
    print("---- Gradient Check ----")
    for i in np.random.choice(len(theta), k, replace=False):
        e = np.zeros_like(theta)
        e[i] = eps
        num = (loss(theta + e) - loss(theta - e)) / (2 * eps)
        print(
            f"idx {i:3d}: analytic={G[i]: .6e}  numeric={num: .6e}  diff={abs(G[i]-num):.2e}")


grad_check(theta0)


def verify_etdrk4_pde_residual(x_ref, t_ref, u_ref, nu=0.0001):
    """用獨立的四階有限差分，檢查所有 (x, t) 格點的 PDE 殘差（含頭尾時間點）"""
    dx = x_ref[1] - x_ref[0]
    dt = t_ref[1] - t_ref[0]

    # 1. 空間 u_xx：所有 (x, t) 格點皆用週期性四階中央差分
    u_p2 = np.roll(u_ref, -2, axis=0)
    u_p1 = np.roll(u_ref, -1, axis=0)
    u_m1 = np.roll(u_ref,  1, axis=0)
    u_m2 = np.roll(u_ref,  2, axis=0)
    u_xx_fd = (-u_p2 + 16.0 * u_p1 - 30.0 * u_ref +
               16.0 * u_m1 - u_m2) / (12.0 * dx**2)

    # 2. 時間 u_t：內部用四階中央差分，頭尾 2 點用四階單側差分
    u_t_fd = np.empty_like(u_ref)
    u_t_fd[:, 2:-2] = (-u_ref[:, 4:] + 8.0 * u_ref[:, 3:-1]
                       - 8.0 * u_ref[:, 1:-3] + u_ref[:, :-4]) / (12.0 * dt)
    u_t_fd[:, 0] = (-25.0 * u_ref[:, 0] + 48.0 * u_ref[:, 1]
                    - 36.0 * u_ref[:, 2] + 16.0 * u_ref[:, 3] - 3.0 * u_ref[:, 4]) / (12.0 * dt)
    u_t_fd[:, 1] = (-3.0 * u_ref[:, 0] - 10.0 * u_ref[:, 1]
                    + 18.0 * u_ref[:, 2] - 6.0 * u_ref[:, 3] + u_ref[:, 4]) / (12.0 * dt)
    u_t_fd[:, -2] = (-u_ref[:, -5] + 6.0 * u_ref[:, -4]
                     - 18.0 * u_ref[:, -3] + 10.0 * u_ref[:, -2] + 3.0 * u_ref[:, -1]) / (12.0 * dt)
    u_t_fd[:, -1] = (3.0 * u_ref[:, -5] - 16.0 * u_ref[:, -4]
                     + 36.0 * u_ref[:, -3] - 48.0 * u_ref[:, -2] + 25.0 * u_ref[:, -1]) / (12.0 * dt)

    # 3. 全部 (Nx, Nt) 格點代入原 PDE
    r_pde = u_t_fd - nu * u_xx_fd + 5.0 * u_ref**3 - 5.0 * u_ref
    ic_err = np.max(np.abs(u_ref[:, 0] - u0_func(x_ref)))

    print("---- Independent PDE Residual Check on ALL (x, t) Grid Points ----")
    print(f"  IC max error (t=0)  = {ic_err:.3e}")
    print(f"  PDE residual (L_inf)= {np.max(np.abs(r_pde)):.3e}")
    print(f"  PDE residual (L2)   = {np.sqrt(np.mean(r_pde**2)):.3e}")


verify_etdrk4_pde_residual(x_ref, t_ref, u_ref, nu=nu)


# ================= 7. 僅執行 LM（註解 GN、GD-Wolfe） =================
res_lm = run_optimizer(theta0, method="LM", max_iter=3500, print_every=50)
# res_gn = run_optimizer(theta0, method="GN", max_iter=300, print_every=50)
# res_gd = run_optimizer(theta0, method="GD-Wolfe", max_iter=1, print_every=1)
results = [res_lm]


# ================= 8. 三尺度繪圖工具（支援自訂 x 軸） =================
def plot_three_scales_multi(axes, curves, y_label, x_label="iteration $k$"):
    has_valid = False
    for xs, y, label, kwargs in curves:
        pos = (xs > 0) & (y > 0)
        if np.any(pos):
            axes[0].loglog(xs[pos], y[pos], label=label, **kwargs)
            axes[1].semilogy(xs[pos], y[pos], label=label, **kwargs)
        valid = (xs > 0) & (y > 0) & (y < 1.0)
        if np.any(valid):
            has_valid = True
            axes[2].semilogx(
                xs[valid], np.log(-np.log(y[valid])), label=label, **kwargs)

    titles = ["log-log", "semilog", r"$(\log(-\log))$-$\log$"]
    ylabels = [y_label, y_label, r"$\ln(-\ln($value$))$"]
    for ax, title, yl in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(yl)
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    if not has_valid:
        axes[2].text(0.5, 0.5, "No data in (0, 1)", ha="center",
                     va="center", transform=axes[2].transAxes)


# ---------------- 圖 1: LM 誤差對時間 t 的三尺度圖 (1x3) ----------------
t_pos = t_ref[1:]
err_slice = res_lm["u_pred"][:, 1:] - u_ref[:, 1:]

err_l2_t = np.sqrt(np.mean(err_slice**2, axis=0))
err_linf_t = np.max(np.abs(err_slice), axis=0)

curves_lm_err_t = [
    (t_pos, err_l2_t, r"LM $L^2$ error", {
     "color": "tab:blue", "linestyle": "-"}),
    (t_pos, err_linf_t, r"LM $L^\infty$ error",
     {"color": "tab:red", "linestyle": "--"}),
]

fig1, ax1 = plt.subplots(1, 3, figsize=(15, 4.2))
plot_three_scales_multi(
    ax1, curves_lm_err_t,
    y_label=r"Error $\|u_{\mathrm{LM}}(\cdot, t) - u_{\mathrm{ref}}(\cdot, t)\|$",
    x_label="time $t$"
)
fig1.suptitle(
    rf"3-Layer LM PINN Error vs Time ($t \in (0, {T}]$)", fontsize=13)
plt.tight_layout()

# ---------------- 圖 2: ETDRK4 參考解 vs LM 預測解與誤差 ----------------
fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4.2))
im0 = ax2[0].pcolormesh(T_ref, X_ref, u_ref, shading="auto",
                        cmap="RdBu_r", vmin=-1, vmax=1)
ax2[0].set_title("ETDRK4 Reference $u(x,t)$")
plt.colorbar(im0, ax=ax2[0])

im1 = ax2[1].pcolormesh(T_ref, X_ref, res_lm["u_pred"],
                        shading="auto", cmap="RdBu_r", vmin=-1, vmax=1)
ax2[1].set_title(f"3-Layer LM PINN (Rel $L^2$={res_lm['rel_l2']:.2e})")
plt.colorbar(im1, ax=ax2[1])

im2 = ax2[2].pcolormesh(T_ref, X_ref, np.abs(res_lm["u_pred"] - u_ref),
                        shading="auto", cmap="inferno")
ax2[2].set_title(f"Abs Error |LM - ETDRK4| (Max={res_lm['max_err']:.2e})")
plt.colorbar(im2, ax=ax2[2])

for a in ax2:
    a.set_xlabel("$t$")
    a.set_ylabel("$x$")
plt.tight_layout()

# ---------------- 圖 3: Loss 對 Iteration 的收斂圖 ----------------
fig3, ax3 = plt.subplots(figsize=(7, 4.5))
iters = np.arange(len(res_lm["hist"]))
ax3.semilogy(iters, res_lm["hist"], color="tab:blue",
             linewidth=1.8, label="LM Loss")
ax3.set_title("3-Layer LM PINN: Loss vs Iteration")
ax3.set_xlabel("iteration $k$")
ax3.set_ylabel(r"Loss $L(\theta_k) = \frac{1}{2}\|r(\theta_k)\|_2^2$")
ax3.grid(True, which="both", alpha=0.3)
ax3.legend()
plt.tight_layout()

plt.show()
