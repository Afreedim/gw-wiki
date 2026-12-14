"""潜水面（自由面）问题的实测收敛阶。

二维垂向剖面，无入渗，两侧定水位，非承压：
    div(K grad h) = 0,  自由面上 h = z,  底面隔水
Dupuit 解析解（垂向等势、无垂向流）：
    h(x) = sqrt(H1^2 - (H1^2 - H2^2) x / L)

自由面用"干湿单元"处理：h < z_center 的单元判干并钉住 h=z，
湿-干界面按隔水处理（即渗出面）。自由面位置因此被量化到 dz。

输出：不同 (nx, nz) 下内部水头与自由面高程的误差及收敛阶。
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def exact_h(x, L, H1, H2):
    return np.sqrt(H1**2 - (H1**2 - H2**2) * x / L)


def solve(nx, nz, L=100.0, H=30.0, H1=25.0, H2=15.0, K=1.0, maxit=300):
    dx, dz = L / nx, H / nz
    xc = (np.arange(nx) + 0.5) * dx
    zc = (np.arange(nz) + 0.5) * dz
    X, Z = np.meshgrid(xc, zc, indexing="ij")
    n = nx * nz
    idx = lambda i, j: i * nz + j

    wet = Z < exact_h(X, L, H1, H2)
    h = np.where(wet, exact_h(X, L, H1, H2), zc)

    def assemble(wet):
        rows, cols, vals = [], [], []
        rhs = np.zeros(n)
        for i in range(nx):
            for j in range(nz):
                k = idx(i, j)
                if not wet[i, j]:                       # 干单元：h = z
                    rows.append(k); cols.append(k); vals.append(1.0)
                    rhs[k] = zc[j]
                    continue
                if i == 0 or i == nx - 1:               # 定水头边界：行替换
                    rows.append(k); cols.append(k); vals.append(1.0)
                    rhs[k] = H1 if i == 0 else H2
                    continue
                diag = 0.0
                for di, dj, w in ((1, 0, dz / dx), (-1, 0, dz / dx),
                                  (0, 1, dx / dz), (0, -1, dx / dz)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < nx and 0 <= jj < nz and wet[ii, jj]:
                        rows.append(k); cols.append(idx(ii, jj)); vals.append(-K * w)
                        diag += K * w
                    # 湿-干界面与顶底面：隔水，不加项
                if diag == 0.0:                          # 孤立湿单元，判干
                    rows.append(k); cols.append(k); vals.append(1.0)
                    rhs[k] = zc[j]
                    continue
                rows.append(k); cols.append(k); vals.append(diag)
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), rhs

    for it in range(maxit):
        A, rhs = assemble(wet)
        h_new = spla.spsolve(A, rhs).reshape(nx, nz)
        wet_new = h_new > zc
        changed = np.sum(wet_new != wet)
        h, wet = h_new, wet_new
        if changed == 0:
            break

    # 自由面高程：每列最上面湿单元的水头，截到该单元上界面
    wt = np.full(nx, np.nan)
    for i in range(nx):
        js = np.where(wet[i])[0]
        if len(js):
            j = js.max()
            wt[i] = min(h[i, j], zc[j] + dz / 2)

    inner = (xc > 0.1 * L) & (xc < 0.9 * L)
    hex_ = exact_h(X, L, H1, H2)
    mask = wet & (Z < hex_ - 2 * dz)
    mask &= inner[:, None]
    e_inf = np.max(np.abs(h[mask] - hex_[mask]))
    e_l2 = np.sqrt(np.mean((h[mask] - hex_[mask]) ** 2))
    e_wt = np.nanmax(np.abs(wt[inner] - exact_h(xc[inner], L, H1, H2)))
    return e_inf, e_l2, e_wt, it


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    nzs = [10, 20, 40, 80, 160]
    res = [solve(200, nz) for nz in nzs]
    dz = [30.0 / nz for nz in nzs]
    e_wt = [r[2] for r in res]
    e_in = [r[1] for r in res]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.loglog(dz, e_wt, "o-", label="自由面高程误差（max）")
    ax.loglog(dz, e_in, "s-", label="内部水头误差（L2）")
    ax.loglog(dz, [e_wt[0] * d / dz[0] for d in dz], "k--", lw=1, label=r"$\propto \Delta z$（一阶）")
    ax.set_xlabel("纵剖分 $\Delta z$ (m)")
    ax.set_ylabel("误差 (m)")
    ax.set_title("干湿单元处理的潜水面问题：自由面一阶，内部停滞")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("free-surface-order.png", dpi=140)
    print("\n图已保存：free-surface-order.png")


if __name__ == "__main__":
    def run(label, pairs):
        print(f"\n== {label} ==")
        print("   nx   nz    内部max     内部L2     自由面max   阶(L2)  阶(自由面)  外迭代")
        prev = None
        for nx, nz in pairs:
            e = solve(nx, nz)
            rat = ""
            if prev:
                rat = f"{np.log2(prev[1] / e[1]):7.2f} {np.log2(prev[2] / e[2]):9.2f}"
            print(f"  {nx:4d} {nz:4d}  {e[0]:.3e}  {e[1]:.3e}  {e[2]:.3e}  {rat}  {e[3]:5d}")
            prev = e

    run("加密纵向网格（nx = 200 固定）", [(200, 10), (200, 20), (200, 40), (200, 80)])
    run("加密横向网格（nz = 80 固定）", [(25, 80), (50, 80), (100, 80), (200, 80)])
    run("纵横同时加密", [(30, 15), (60, 30), (120, 60), (240, 120)])
    figure()