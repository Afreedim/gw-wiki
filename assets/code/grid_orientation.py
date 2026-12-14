"""五点格式的网格方向误差：同样半径，沿轴向与对角线算出的水头不一样。

二维稳态，中心一口抽水井（作为汇项），外圈定水头：
    T ∇²h = -Q δ(x)
解析解（径向）： h(r) = Q/(2πT) ln(R/r)

在 r 恒定的圆周上取不同方向，比较数值解与解析解的偏差。
偏差随方向变化，说明离散格式"记得"网格方向 —— 这就是网格方向误差。
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

T, Q, R, L = 100.0, 1000.0, 48.0, 50.0


def solve_cartesian(n):
    dx = 2 * L / n
    x = np.linspace(-L + dx / 2, L - dx / 2, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.hypot(X, Y)
    N = n * n
    A = sp.lil_matrix((N, N))
    b = np.zeros(N)
    idx = lambda i, j: i * n + j
    ic = n // 2

    for i in range(n):
        for j in range(n):
            k = idx(i, j)
            if r[i, j] >= R:
                A[k, k] = 1.0
                b[k] = Q / (2 * np.pi * T) * np.log(R / r[i, j])
                continue
            A[k, k] = 4.0 * T
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n:
                    A[k, idx(ii, jj)] = -T
            b[k] = Q if (i == ic and j == ic) else 0.0

    h = spla.spsolve(A.tocsr(), b).reshape(n, n)
    return x, h, dx


def sample(x, h, r, angle_deg):
    a = np.deg2rad(angle_deg)
    xq, yq = r * np.cos(a), r * np.sin(a)
    n = len(x)
    dx = x[1] - x[0]
    fi = (xq + L) / dx - 0.5
    fj = (yq + L) / dx - 0.5
    i0 = min(max(int(np.floor(fi)), 0), n - 2)
    j0 = min(max(int(np.floor(fj)), 0), n - 2)
    ti, tj = fi - i0, fj - j0
    return ((1 - ti) * (1 - tj) * h[i0, j0] + ti * (1 - tj) * h[i0 + 1, j0]
            + (1 - ti) * tj * h[i0, j0 + 1] + ti * tj * h[i0 + 1, j0 + 1])


def run(n):
    x, h, dx = solve_cartesian(n)
    print(f"网格 {n}x{n}，dx = {dx:.3f} m（半径 5 m 内约 {5/dx:.0f} 个单元）")
    print("   r(m)   0°轴向    22.5°      45°对角   max-min    相对偏差")
    for r in [5.0, 10.0, 20.0, 40.0]:
        vals = [sample(x, h, r, a) - Q / (2 * np.pi * T) * np.log(R / r)
                for a in (0, 22.5, 45)]
        spread = max(vals) - min(vals)
        rel = spread / abs(Q / (2 * np.pi * T) * np.log(R / r))
        print(f"  {r:5.1f} {vals[0]:9.4f} {vals[1]:9.4f} {vals[2]:9.4f}"
              f" {spread:9.4f} {rel*100:9.2f}%")
    print()


if __name__ == "__main__":
    for n in (50, 100, 200, 400):
        run(n)