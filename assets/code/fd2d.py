"""二维承压含水层有限差分数值模拟（从零实现，用于教学与验证）。

包含三部分：
1. 一维稳定流：与解析解（线性水头剖面）对比；
2. 网格收敛性：加密网格看误差是否按 O(h^2) 下降；
3. 二维非稳定抽水：两口井抽水 365 天，输出水位等值线与水均衡。

运行：python fd2d.py
输出：figure 目录下的 png 文件
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


class Confined2D:
    """二维承压含水层，块中心网格，不等距步长支持。"""

    def __init__(self, nx, ny, dx, dy, T, S, h0, dt=None):
        self.nx, self.ny = nx, ny
        self.dx = np.broadcast_to(np.asarray(dx, float), (nx,))
        self.dy = np.broadcast_to(np.asarray(dy, float), (ny,))
        self.T = np.broadcast_to(np.asarray(T, float), (nx, ny)).copy()
        self.S = np.broadcast_to(np.asarray(S, float), (nx, ny)).copy()
        self.h = np.broadcast_to(np.asarray(h0, float), (nx, ny)).astype(float).copy()
        self.dt = dt
        self.q = np.zeros((nx, ny))          # 源汇项，正为补给，负为抽水（m3/d）
        self.chd = {}                        # {(i, j): 水头}
        self.budget = {}

    # ---------- 辅助 ----------
    def idx(self, i, j):
        return i * self.ny + j

    def _face_T(self, a, b):
        """相邻单元导水系数的调和平均，保证界面通量连续。"""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((a > 0) & (b > 0), 2 * a * b / (a + b), 0.0)

    def _cx(self):
        """x 方向界面导水率 C = T * dy / dx，形状 (nx+1, ny)。"""
        dxf = np.empty(self.nx + 1)
        dxf[1:-1] = 0.5 * (self.dx[:-1] + self.dx[1:])
        dxf[0], dxf[-1] = self.dx[0], self.dx[-1]
        Tf = np.zeros((self.nx + 1, self.ny))
        Tf[1:-1, :] = self._face_T(self.T[:-1, :], self.T[1:, :])
        return Tf * self.dy[None, :] / dxf[:, None]

    def _cy(self):
        dyf = np.empty(self.ny + 1)
        dyf[1:-1] = 0.5 * (self.dy[:-1] + self.dy[1:])
        dyf[0], dyf[-1] = self.dy[0], self.dy[-1]
        Tf = np.zeros((self.nx, self.ny + 1))
        Tf[:, 1:-1] = self._face_T(self.T[:, :-1], self.T[:, 1:])
        return Tf * self.dx[:, None] / dyf[None, :]

    # ---------- 组装与求解 ----------
    def solve(self, h_old=None):
        """稳态时 h_old=None；非稳态传入上一时间步水头。"""
        n = self.nx * self.ny
        A = lil_matrix((n, n))
        b = np.zeros(n)
        cx, cy = self._cx(), self._cy()

        for i in range(self.nx):
            for j in range(self.ny):
                k = self.idx(i, j)
                if (i, j) in self.chd:
                    A[k, k] = 1.0
                    b[k] = self.chd[(i, j)]
                    continue

                cw, ce = cx[i, j], cx[i + 1, j]
                cs, cn = cy[i, j], cy[i, j + 1]
                aP = cw + ce + cs + cn
                rhs = self.q[i, j]

                if h_old is not None:
                    vol = self.dx[i] * self.dy[j]
                    stor = self.S[i, j] * vol / self.dt
                    aP += stor
                    rhs += stor * h_old[i, j]

                A[k, k] = aP
                if i > 0:
                    A[k, self.idx(i - 1, j)] = -cw
                if i < self.nx - 1:
                    A[k, self.idx(i + 1, j)] = -ce
                if j > 0:
                    A[k, self.idx(i, j - 1)] = -cs
                if j < self.ny - 1:
                    A[k, self.idx(i, j + 1)] = -cn
                b[k] = rhs

        h = spsolve(A.tocsr(), b).reshape(self.nx, self.ny)
        self._check_structure(A)
        return h

    def _check_structure(self, A):
        M = A.tocsr()
        d = M.diagonal()
        off = abs(M).sum(axis=1).A1 - abs(d)
        self.budget["diag_dominant"] = bool(np.all(d >= off - 1e-9))
        self.budget["nnz"] = int(M.nnz)


def run_steady(nx=41, ny=3, x0=1.0, x1=10.0):
    """一维稳定流制造解：取 h = ln(x)，反算源项 w = T/x^2 后离散。

    制造解（method of manufactured solutions）的好处是解析解已知且不是多项式，
    中心差分的截断误差不会被“恰好抵消”，能真实反映 O(h^2) 收敛。
    """
    T = 300.0
    dx = (x1 - x0) / (nx - 1)
    m = Confined2D(nx, ny, dx, dy=1.0, T=T, S=1e-4, h0=1.0)
    for j in range(ny):
        m.chd[(0, j)] = np.log(x0)
        m.chd[(nx - 1, j)] = np.log(x1)
    x = x0 + np.arange(nx) * dx
    m.q += (T / x**2 * dx)[:, None] * np.ones((1, ny))
    h = m.solve()
    exact = np.log(x)
    err = np.abs(h[:, ny // 2] - exact)
    return x, h[:, ny // 2], exact, err.max()


def run_transient(nx=81, ny=61, dx=50.0, dy=50.0, days=365.0, nsteps=12):
    """二维非稳定抽水：两侧定水头，两口井定流量。返回降深场。"""
    m = Confined2D(nx, ny, dx, dy, T=300.0, S=1e-4, h0=42.0)
    for j in range(ny):
        m.chd[(0, j)] = 50.0
        m.chd[(nx - 1, j)] = 30.0

    # 先算无抽水的稳态流场作为初始条件
    h_base = m.solve()

    wells = [(20, 30, 2000.0), (55, 20, 1500.0)]
    for i, j, Q in wells:
        m.q[i, j] = -Q
    m.dt = days / nsteps
    h = h_base.copy()
    released = 0.0
    for _ in range(nsteps):
        h_new = m.solve(h_old=h)
        vol = (m.dx[:, None] * m.dy[None, :])
        released += float(np.sum(m.S * vol * (h - h_new)) / m.dt * m.dt)
        h = h_new
    m.h = h

    # 水均衡：定水头边界净流入 + 储存释放 = 抽水量
    cx, cy = m._cx(), m._cy()
    qin = 0.0
    for (i, j), hb in m.chd.items():
        for (ii, jj, C) in ((i - 1, j, cx[i, j]), (i + 1, j, cx[i + 1, j]),
                           (i, j - 1, cy[i, j]), (i, j + 1, cy[i, j + 1])):
            if 0 <= ii < nx and 0 <= jj < ny and (ii, jj) not in m.chd:
                qin += C * (hb - h[ii, jj])
    total_pump = sum(q for _, _, q in wells)
    m.budget["chd_inflow"] = qin
    m.budget["pumping"] = total_pump
    m.budget["error_pct"] = abs(qin - total_pump) / total_pump * 100
    return m, h, h_base


def main(outdir="figures"):
    os.makedirs(outdir, exist_ok=True)

    # 1. 网格收敛性（带面状补给，解析解为抛物线，截断误差非零）
    errs, sizes = [], []
    for nx in (11, 21, 41, 81):
        _, _, _, e = run_steady(nx=nx)
        errs.append(e)
        sizes.append(nx - 1)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.loglog(sizes, errs, "o-", label="max |h_num - h_exact|")
    ref = errs[0] * (np.array(sizes) / sizes[0]) ** -2
    ax.loglog(sizes, ref, "k--", lw=1, label=r"$O(h^2)$ reference")
    ax.set_xlabel("number of intervals")
    ax.set_ylabel("max error (m)")
    ax.set_title("1-D steady flow: grid convergence")
    ax.legend()
    ax.grid(True, which="both", ls=":", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fd-grid-convergence.png"), dpi=160)
    plt.close(fig)
    print("grid convergence errors:", [f"{e:.5f}" for e in errs])

    # 2. 二维抽水（画降深）
    m, h, h_base = run_transient()
    s = h_base - h
    X = (np.arange(m.nx) + 0.5) * m.dx[0] / 1000.0
    Y = (np.arange(m.ny) + 0.5) * m.dy[0] / 1000.0
    fig, ax = plt.subplots(figsize=(6, 4.4))
    cs = ax.contourf(X, Y, s.T, levels=20, cmap="viridis")
    cl = ax.contour(X, Y, s.T, levels=8, colors="w", linewidths=0.5)
    ax.clabel(cl, inline=True, fontsize=6, fmt="%.1f")
    for i, j, _ in [(20, 30, 2000.0), (55, 20, 1500.0)]:
        ax.plot(X[i], Y[j], "r*", ms=12)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("drawdown after 365 d of pumping (m)")
    fig.colorbar(cs, ax=ax, shrink=0.85, label="drawdown (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fd-pumping-cone.png"), dpi=160)
    plt.close(fig)

    print("head range:", f"{h.min():.2f} ~ {h.max():.2f} m")
    print("drawdown max:", f"{s.max():.2f} m")
    print("budget:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.budget.items()})


if __name__ == "__main__":
    main()