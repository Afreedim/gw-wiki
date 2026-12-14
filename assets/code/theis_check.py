"""推导自检：把 Theis 解析解代回原方程，看残差是不是零。

如果你刚推完一个解，最省事的验证不是"再看一遍推导"，而是：
把它代回原 PDE，用差分算残差。残差接近 0，说明推导没错；
残差不收敛到 0，说明中间某一步丢了项。

方程（承压、轴对称、无垂向流）：
    S ∂s/∂t = T (∂²s/∂r² + (1/r) ∂s/∂r)
解：
    s(r,t) = Q/(4πT) · W(u),  u = r²S/(4Tt)
"""

import numpy as np
from scipy.special import exp1


def theis_s(r, t, Q=1000.0, T=100.0, S=1e-4):
    u = r**2 * S / (4 * T * t)
    return Q / (4 * np.pi * T) * exp1(u)


def residual(r, t, h=1e-3, Q=1000.0, T=100.0, S=1e-4):
    """用中心差分把解析解代回 PDE，返回残差与各项量级。"""
    # 时间导数（前向/中心都行，这里用中心）
    dsdt = (theis_s(r, t + h, Q, T, S) - theis_s(r, t - h, Q, T, S)) / (2 * h)
    # 径向二阶导
    d2s = (theis_s(r + h, t, Q, T, S) - 2 * theis_s(r, t, Q, T, S)
           + theis_s(r - h, t, Q, T, S)) / h**2
    # 一阶导
    ds = (theis_s(r + h, t, Q, T, S) - theis_s(r - h, t, Q, T, S)) / (2 * h)

    lhs = S * dsdt
    rhs = T * (d2s + ds / r)
    return lhs - rhs, abs(lhs), abs(rhs)


if __name__ == "__main__":
    print("把 Theis 解代回 PDE：残差与项的量级")
    print("  r(m)   t(d)      LHS        RHS        残差        相对残差")
    for r, t in [(10, 1), (50, 5), (100, 10), (200, 30)]:
        res, l, rr = residual(r, t)
        print(f"  {r:4d}  {t:5.1f}  {l:9.3e}  {rr:9.3e}  {res:9.3e}  {abs(res)/max(l, rr):9.2e}")

    # 步长缩小时的残差（差分本身的截断误差应与 h^2 成正比）
    print("\n差分步长对残差的影响（截断误差 O(h^2)，过小则被浮点抵消吃掉）")
    r, t = 100.0, 10.0
    prev = None
    for h in [2.0, 1.0, 0.5, 0.25, 0.1, 0.01]:
        res, l, rr = residual(r, t, h=h)
        rel = abs(res) / max(l, rr)
        print(f"  h={h:.0e}  相对残差={rel:.3e}" + (f"  比值={prev/rel:.2f}" if prev else ""))
        prev = rel