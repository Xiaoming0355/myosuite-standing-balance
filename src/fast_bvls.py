"""Warm-started active-set solver for bounded least squares: min |Ax - y|^2, lo <= x <= hi.

The controller solves one such problem every 10 ms. Consecutive problems are similar, so
starting from the previous active set is much faster than a cold start.
"""
import numpy as np
from scipy.linalg.lapack import dgeqrf


class FastBVLS:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = None
        self.state = None  # -1: at lower bound, 0: free, 1: at upper bound

    def __call__(self, A, y, lo, hi, tol=1e-13, max_iter=600):
        """Return the solution, or None if the iteration limit is reached."""
        n = A.shape[1]
        # Compress [A y] to a small triangular system; every later solve is cheaper.
        R = np.triu(dgeqrf(np.column_stack([A, y]), overwrite_a=1)[0][: n + 1, : n + 1])
        A, y = R[:, :n], R[:, n]
        if self.x is None or len(self.x) != n:
            state = np.zeros(n, np.int8)
            x = np.clip(np.linalg.lstsq(A, y, rcond=-1)[0], lo, hi)
            state[x <= lo] = -1
            state[x >= hi] = 1
        else:
            state = self.state
            x = np.clip(self.x, lo, hi)
        x = np.where(state < 0, lo, np.where(state > 0, hi, x))
        last_freed, banned = -1, set()

        for _ in range(max_iter):
            free = np.where(state == 0)[0]
            if len(free):
                bound = state != 0
                z = np.linalg.lstsq(A[:, free], y - A[:, bound] @ x[bound], rcond=None)[0]
                dx = z - x[free]
                with np.errstate(divide="ignore", invalid="ignore"):
                    alpha = np.where(
                        z < lo[free], (lo[free] - x[free]) / dx,
                        np.where(z > hi[free], (hi[free] - x[free]) / dx, 1.0))
                step = max(0.0, float(alpha.min()))
                if step < 1.0:  # a bound blocks the full step: move up to it and fix it
                    x[free] = np.clip(x[free] + step * dx, lo[free], hi[free])
                    hit = alpha <= step + 1e-12
                    j = free[hit]
                    state[j] = np.where(z[hit] < lo[j], -1, 1)
                    x[j] = np.where(state[j] < 0, lo[j], hi[j])
                    if step == 0.0 and last_freed in j:
                        banned.add(last_freed)  # freed and blocked at once: numerical noise
                    continue
                x[free] = z
            grad = A.T @ (A @ x - y)
            gain = np.where(state < 0, -grad, np.where(state > 0, grad, 0.0))
            gain = gain / np.sqrt(np.einsum("ij,ij->j", A, A))
            if banned:
                gain[list(banned)] = 0
            last_freed = int(np.argmax(gain))
            if gain[last_freed] <= tol * (1 + np.linalg.norm(y)):
                self.x, self.state = x, state
                return x.copy()
            state[last_freed] = 0
        self.reset()
        return None
