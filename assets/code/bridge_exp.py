"""数值分析 → 地下水模拟：四个可跑的小实验。

对应正文 02-bridge 四页：
  A 局部截断误差与收敛阶      -> 01-error.md
  B 条件数随网格加密的增长    -> 02-linear-algebra.md
  C 迭代法收敛速度对比        -> 02-linear-algebra.md
  D 显式格式的稳定性门槛      -> 03-time.md

运行：python experiments.py   （约 5 秒，依赖 numpy / scipy / matplotlib）
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- A 截断误差
def tridiag(n, h):
    """一维 -u'' 的三对角矩阵，Dirichlet 零边界，返回稀疏矩阵与 h。"""
    main = np.full(n, 2.0 / h**2)
    off = np.full(n - 1, -1.0 / h**2)
    return sp.diags([off, main, off], [-1, 0, 1], format="csr")


def exp_truncation():
    """把差分算子作用在已知光滑解上，看残差随 h 怎么降。

    解 u = sin(pi x)，真解满足 -u'' = pi^2 sin(pi x)。
    离散后 A u_h 与 f 之差的内部最大值就是局部截断误差的量级。
    """
    print("== A 局部截断误差（u = sin(pi x)，二阶中心差分）==")
    rows = []
    for n in [10, 20, 40, 80, 160, 320]:
        h = 1.0 / (n + 1)
        x = np.linspace(h, 1 - h, n)
        A = tridiag(n, h)
        u = np.sin(np.pi * x)
        f = np.pi**2 * np.sin(np.pi * x)
        err = np.max(np.abs(A @ u - f))
        rows.append((n, h, err))
        print(f"  n={n:4d}  h={h:.5f}  最大残差={err:.3e}")
    for i in range(1, len(rows)):
        print(f"  比值 {rows[i-1][2] / rows[i][2]:.3f}")
    return rows


# ---------------------------------------------------------------- B 条件数
def exp_condition():
    print("\n== B 系数矩阵条件数随网格加密的增长 ==")
    rows = []
    for n in [10, 20, 40, 80, 160, 320, 640]:
        h = 1.0 / (n + 1)
        A = tridiag(n, h).toarray()
        c = np.linalg.cond(A)
        rows.append((n, h, c))
        print(f"  n={n:4d}  cond={c:9.1f}   cond*h^2={c * h**2:.4f}")
    return rows


# ---------------------------------------------------------------- C 迭代法
def exp_iterations(n=63, tol=1e-8):
    print("\n== C 迭代法收敛步数（n=63，容差 1e-8）==")
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1 - h, n)
    A = tridiag(n, h).toarray()
    # 注意：不要拿 sin(pi x) 做右端项。它几乎就是离散算子的特征向量，
    # CG 会在 1 步内“精确”收敛，看不出迭代法的差别。用单位源项更真实。
    b = np.ones(n)
    u_exact = np.linalg.solve(A, b)

    def jacobi(omega=None):
        d = np.diag(A).copy()
        r = A - np.diag(d)
        u = np.zeros(n)
        for k in range(1, 200001):
            u = (b - r @ u) / d
            if np.max(np.abs(A @ u - b)) < tol:
                return k, np.max(np.abs(u - u_exact))
        return 200000, np.max(np.abs(u - u_exact))

    def sor(omega):
        u = np.zeros(n)
        for k in range(1, 200001):
            for i in range(n):
                s = b[i] - A[i, :i] @ u[:i] - A[i, i + 1 :] @ u[i + 1 :]
                u[i] = (1 - omega) * u[i] + omega * s / A[i, i]
            if np.max(np.abs(A @ u - b)) < tol:
                return k, np.max(np.abs(u - u_exact))
        return 200000, np.max(np.abs(u - u_exact))

    def cg():
        u = np.zeros(n)
        r = b - A @ u
        p = r.copy()
        rs = r @ r
        for k in range(1, 200001):
            Ap = A @ p
            alpha = rs / (p @ Ap)
            u += alpha * p
            r -= alpha * Ap
            rs_new = r @ r
            if np.sqrt(rs_new) < tol:
                return k, np.max(np.abs(u - u_exact))
            p = r + (rs_new / rs) * p
            rs = rs_new
        return 200000, np.max(np.abs(u - u_exact))

    kj, _ = jacobi()
    kg, _ = sor(1.0)
    w_opt = 2.0 / (1 + np.sin(np.pi * h))
    ks, _ = sor(w_opt)
    kc, _ = cg()
    print(f"  Jacobi            {kj:6d} 步")
    print(f"  Gauss-Seidel      {kg:6d} 步")
    print(f"  SOR (omega={w_opt:.3f}) {ks:6d} 步")
    print(f"  CG                {kc:6d} 步")
    # CG 理论上不超过 n 步收敛（精确算术下），这里看实际
    print(f"  CG / n = {kc / n:.2f}")
    return dict(jacobi=kj, gs=kg, sor=ks, cg=kc, omega=w_opt, n=n)


# ---------------------------------------------------------------- D 稳定性
def exp_stability():
    """一维热传导 u_t = D u_xx，FTCS 显式格式的放大因子。"""
    print("\n== D 显式格式稳定性（u_t = D u_xx，FTCS）==")
    n = 40
    h = 1.0 / (n - 1)
    x = np.linspace(0, 1, n)
    D = 1.0
    for r in [0.25, 0.49, 0.51, 0.75]:
        dt = r * h**2 / D
        u = np.sin(np.pi * x)
        u[0] = u[-1] = 0
        umax = [np.max(np.abs(u))]
        for _ in range(2000):
            u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
            if not np.all(np.isfinite(u)):
                umax.append(np.inf)
                break
            umax.append(np.max(np.abs(u)))
        growth = umax[-1] / umax[0]
        # 理论放大因子，最不稳定模态 k=pi/h
        amp = abs(1 - 4 * r)
        g = "溢出" if not np.isfinite(growth) else f"{growth:.2e}"
        print(f"  r={r:.2f}  理论|G|max={amp:.3f}  2000 步后幅值比={g}  "
              f"{'稳定' if growth <= 1.0001 else '发散'}")
        if r == 0.51:
            print(f"    r=0.51 时 2000 步后幅值 {growth:.2e}，指数增长即数值爆炸")


def exp_scaling():
    """迭代步数随网格加密怎么涨：这是判断算法能不能上大模型的硬指标。"""
    print("\n== C2 迭代步数随网格规模的增长 ==")
    print("     n     GS步数    CG步数   CG/n")
    out = []
    for n in [15, 31, 63, 127, 255]:
        h = 1.0 / (n + 1)
        A = tridiag(n, h).toarray()
        b = np.ones(n)
        u = np.zeros(n)
        for k in range(1, 500001):
            for i in range(n):
                s = b[i] - A[i, :i] @ u[:i] - A[i, i + 1 :] @ u[i + 1 :]
                u[i] = s / A[i, i]
            if np.max(np.abs(A @ u - b)) < 1e-8:
                kg = k
                break
        u = np.zeros(n)
        r = b - A @ u
        p = r.copy()
        rs = r @ r
        for k in range(1, 500001):
            Ap = A @ p
            a = rs / (p @ Ap)
            u += a * p
            r -= a * Ap
            rn = r @ r
            if np.sqrt(rn) < 1e-8:
                kc = k
                break
            p = r + (rn / rs) * p
            rs = rn
        print(f"  {n:5d}  {kg:8d}  {kc:8d}  {kc / n:6.2f}")
        out.append((n, kg, kc))
    return out


def figure(tr, cond, it):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    n = np.array([r[0] for r in tr])
    h = np.array([r[1] for r in tr])
    e = np.array([r[2] for r in tr])
    ax[0].loglog(h, e, "o-", label="实测残差")
    ax[0].loglog(h, e[0] * (h / h[0]) ** 2, "k--", lw=1, label=r"$\propto h^2$")
    ax[0].set_xlabel("h")
    ax[0].set_ylabel("max |A u - f|")
    ax[0].set_title("A 截断误差随 h 二次下降")
    ax[0].legend(fontsize=8)
    ax[0].grid(True, which="both", alpha=0.3)

    nc = np.array([r[0] for r in cond])
    cc = np.array([r[2] for r in cond])
    ax[1].loglog(nc, cc, "s-", label="条件数")
    ax[1].loglog(nc, cc[0] * (nc / nc[0]) ** 2, "k--", lw=1, label=r"$\propto n^2$")
    ax[1].set_xlabel("每边节点数 n")
    ax[1].set_ylabel(r"$\kappa(A)$")
    ax[1].set_title("B 条件数随加密增长")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, which="both", alpha=0.3)

    names = ["Jacobi", "Gauss-Seidel", "SOR", "CG"]
    vals = [it["jacobi"], it["gs"], it["sor"], it["cg"]]
    ax[2].bar(names, vals, color=["#8c8c8c", "#4c78a8", "#f58518", "#54a24b"])
    ax[2].set_yscale("log")
    ax[2].set_ylabel("迭代步数（对数轴）")
    ax[2].set_title(f"C 四种解法（n={it['n']}，容差 1e-8）")
    for i, v in enumerate(vals):
        ax[2].text(i, v * 1.15, str(v), ha="center", fontsize=8)
    ax[2].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig("bridge-three-experiments.png", dpi=140)
    print("\n图已保存：bridge-three-experiments.png")


if __name__ == "__main__":
    tr = exp_truncation()
    cond = exp_condition()
    it = exp_iterations()
    exp_stability()
    exp_scaling()
    figure(tr, cond, it)