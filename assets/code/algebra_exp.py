"""线性代数 → 网格方程：三个小实验。

A 秩与可解性：没有边界条件时矩阵奇异，零空间是常数向量；补一个定水头就唯一。
B 求逆 vs 分解：解一次、解多次的精度与耗时差异。
C 超定/欠定的反演：敏感矩阵的条件数与"参数不可识别"。
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def laplacian_1d(n):
    """一维 -u'' 加上两端零通量（Neumann），天然奇异：零空间是常数向量。"""
    main = np.full(n, 2.0)
    main[0] = main[-1] = 1.0
    off = np.full(n - 1, -1.0)
    return sp.diags([off, main, off], [-1, 0, 1], format="csr")


def exp_rank():
    print("== A 秩与可解性 ==")
    n = 20
    A = laplacian_1d(n).toarray()
    print(f"  无边界条件：rank={np.linalg.matrix_rank(A)} / {n}，零空间维数={n - np.linalg.matrix_rank(A)}")
    # 零空间向量
    w, v = np.linalg.eigh(A)
    null = v[:, np.argmin(np.abs(w))]
    print(f"  最小特征值={w.min():.2e}，对应零空间向量是否常数：{np.allclose(null / null[0], 1)}")
    # 补一个定水头（行替换）
    A2 = A.copy()
    A2[0, :] = 0
    A2[0, 0] = 1
    print(f"  加一个定水头：rank={np.linalg.matrix_rank(A2)} / {n}，条件数={np.linalg.cond(A2):.3e}")
    A3 = A.copy()
    A3[0, :] = 0
    A3[0, 0] = 1
    A3[-1, :] = 0
    A3[-1, -1] = 1
    print(f"  两端定水头：条件数={np.linalg.cond(A3):.3e}")

    # 两个互不连通子域
    A4 = sp.block_diag([laplacian_1d(10), laplacian_1d(10)]).toarray()
    print(f"  两个互不连通子域（各 10 个单元）：rank={np.linalg.matrix_rank(A4)} / 20，"
          f"秩亏={20 - np.linalg.matrix_rank(A4)}")


def exp_inverse():
    print("\n== B 求逆 vs 分解 ==")
    n = 400
    A = laplacian_1d(n)
    A = (A + sp.eye(n) * 2).tocsr()   # 加储存项使其正定
    b = np.random.default_rng(0).random(n)

    t0 = time.perf_counter()
    Ainv = np.linalg.inv(A.toarray())
    t_mkinv = time.perf_counter() - t0
    t0 = time.perf_counter()
    x_inv = Ainv @ b
    t_inv = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_solve = np.linalg.solve(A.toarray(), b)
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    lu = spla.splu(A.tocsc())
    x_lu = lu.solve(b)
    t_lu = time.perf_counter() - t0

    print(f"  求逆本身耗 {t_mkinv*1e3:.1f} ms（一次性），之后每解 1 次 ")
    print(f"  A^{-1}b      相对残差 {np.linalg.norm(A @ x_inv - b) / np.linalg.norm(b):.2e}，"
          f"{t_inv*1e3:.1f} ms")
    print(f"  solve(b)     相对残差 {np.linalg.norm(A @ x_solve - b) / np.linalg.norm(b):.2e}，"
          f"{t_solve*1e3:.1f} ms")
    print(f"  稀疏 LU      相对残差 {np.linalg.norm(A @ x_lu - b) / np.linalg.norm(b):.2e}，"
          f"{t_lu*1e3:.1f} ms")

    # 多情景：20 个右端项
    B = np.random.default_rng(1).random((n, 20))
    t0 = time.perf_counter()
    for k in range(20):
        lu.solve(B[:, k])
    t_reuse = time.perf_counter() - t0
    t0 = time.perf_counter()
    for k in range(20):
        np.linalg.solve(A.toarray(), B[:, k])
    t_naive = time.perf_counter() - t0
    print(f"  20 个情景：复用 LU {t_reuse*1e3:.1f} ms，每次重解 {t_naive*1e3:.1f} ms，"
          f"提速 {t_naive / t_reuse:.1f} 倍")


def exp_inverse_least_squares():
    print("\n== C 反演的秩与可识别性 ==")
    rng = np.random.default_rng(3)
    nobs, npar = 30, 3
    # 敏感性矩阵：30 个观测点，3 个参数区
    x = np.linspace(0, 1, nobs)
    J = np.column_stack([np.exp(-((x - 0.2) / 0.25) ** 2),
                         np.exp(-((x - 0.5) / 0.25) ** 2),
                         np.exp(-((x - 0.8) / 0.25) ** 2)])
    print(f"  三个相距较远的参数区：cond(J)={np.linalg.cond(J):.1f}，秩={np.linalg.matrix_rank(J)}")
    # 让后两个参数区几乎重合
    J2 = J.copy()
    J2[:, 2] = J2[:, 1] * 1.02 + 1e-4 * rng.random(nobs)
    print(f"  后两个参数区几乎重合：cond(J)={np.linalg.cond(J2):.1e}，秩={np.linalg.matrix_rank(J2)}")
    # 观测不足
    J3 = J[:2, :]
    print(f"  只有 2 个观测、3 个参数：秩={np.linalg.matrix_rank(J3)}，零空间维数={3 - np.linalg.matrix_rank(J3)}")


if __name__ == "__main__":
    exp_rank()
    exp_inverse()
    exp_inverse_least_squares()