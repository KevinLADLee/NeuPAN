"""
Fast deployment-oriented NRMP solver.

This module rewrites the cvxpylayers NRMP problem as a standard sparse QP and
solves it with OSQP. It is intentionally non-differentiable; the existing
cvxpylayers path remains the reference/training implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Sequence

import numpy as np
import osqp
from scipy import sparse


def _as_np(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


@dataclass
class FastNRMPResult:
    state: np.ndarray
    control: np.ndarray
    distance: np.ndarray | None
    status: str
    iterations: int
    objective: float


class FastNRMP:
    """Sparse-QP NRMP solver for deployment benchmarks."""

    def __init__(
        self,
        receding: int,
        max_num: int,
        no_obs: bool,
        robot,
        ro_obs: float,
        bk: float,
        *,
        eps_abs: float = 1e-4,
        eps_rel: float = 1e-4,
        max_iter: int = 4000,
        polish: bool = True,
        verbose: bool = False,
    ) -> None:
        self.T = receding
        self.M = max_num
        self.no_obs = no_obs
        self.robot = robot
        self.ro_obs = float(ro_obs)
        self.bk = float(bk)
        self.settings = {
            "eps_abs": eps_abs,
            "eps_rel": eps_rel,
            "max_iter": max_iter,
            "polish": polish,
            "verbose": verbose,
            "warm_start": True,
        }

        self.state_dim = 3
        self.control_dim = 2
        self.ns = self.state_dim * (self.T + 1)
        self.nu = self.control_dim * self.T
        self.nd = 0 if self.no_obs else self.T
        self.nr = 0 if self.no_obs else self.T * self.M
        self.nx = self.ns + self.nu + self.nd + self.nr

        self._last_x: np.ndarray | None = None
        self._last_y: np.ndarray | None = None

    def solve(
        self,
        *,
        nom_s,
        gamma_a,
        gamma_b,
        A_list: Sequence,
        B_list: Sequence,
        C_list: Sequence,
        fa_list: Sequence | None,
        fb_list: Sequence | None,
        q_s,
        p_u,
        eta,
        d_min,
        d_max,
    ) -> FastNRMPResult:
        nom_s_np = _as_np(nom_s)
        gamma_a_np = _as_np(gamma_a)
        gamma_b_np = _as_np(gamma_b).reshape(self.T)
        q_s_np = _as_np(q_s)
        p_u_value = float(_as_np(p_u).reshape(-1)[0])

        P, q = self._build_cost(nom_s_np, gamma_a_np, gamma_b_np, q_s_np, p_u_value, eta)
        A, l, u = self._build_constraints(
            nom_s_np=nom_s_np,
            A_list=A_list,
            B_list=B_list,
            C_list=C_list,
            fa_list=fa_list,
            fb_list=fb_list,
            d_min=d_min,
            d_max=d_max,
        )

        solver = osqp.OSQP()
        solver.setup(P=P, q=q, A=A, l=l, u=u, **self.settings)
        if self._last_x is not None and self._last_x.shape[0] == self.nx:
            solver.warm_start(x=self._last_x, y=self._last_y)

        result = solver.solve()
        if result.info.status.lower() != "solved":
            raise RuntimeError(
                f"OSQP did not solve the QP: {result.info.status} "
                f"(iter={result.info.iter}, obj={result.info.obj_val})"
            )
        if result.x is None:
            raise RuntimeError("OSQP reported solved but returned no primal solution")

        self._last_x = result.x.copy()
        if getattr(result, "y", None) is not None:
            self._last_y = result.y.copy()

        state = result.x[: self.ns].reshape(self.T + 1, self.state_dim).T
        control = result.x[self.ns : self.ns + self.nu].reshape(self.T, self.control_dim).T
        distance = None
        if not self.no_obs:
            distance = result.x[self._d_slice()]

        return FastNRMPResult(
            state=state,
            control=control,
            distance=distance.reshape(1, self.T) if distance is not None else None,
            status=result.info.status,
            iterations=int(result.info.iter),
            objective=float(result.info.obj_val),
        )

    def _s_idx(self, t: int, j: int) -> int:
        return t * self.state_dim + j

    def _u_idx(self, t: int, j: int) -> int:
        return self.ns + t * self.control_dim + j

    def _d_idx(self, t: int) -> int:
        return self.ns + self.nu + t

    def _r_idx(self, t: int, i: int) -> int:
        return self.ns + self.nu + self.nd + t * self.M + i

    def _d_slice(self) -> slice:
        return slice(self.ns + self.nu, self.ns + self.nu + self.nd)

    def _build_cost(
        self,
        nom_s: np.ndarray,
        gamma_a: np.ndarray,
        gamma_b: np.ndarray,
        q_s: np.ndarray,
        p_u: float,
        eta,
    ) -> tuple[sparse.csc_matrix, np.ndarray]:
        diag = np.zeros(self.nx, dtype=np.float64)
        q = np.zeros(self.nx, dtype=np.float64)

        q_s_flat = q_s.reshape(-1)
        if q_s_flat.size == 1:
            q_weights = np.full(self.state_dim, q_s_flat[0], dtype=np.float64)
        else:
            q_weights = q_s_flat[: self.state_dim]

        for t in range(self.T + 1):
            for j in range(self.state_dim):
                idx = self._s_idx(t, j)
                if not (self.robot.kinematics == "omni" and j == 2):
                    weight = q_weights[j]
                    diag[idx] += 2.0 * weight * weight
                    q[idx] += -2.0 * weight * gamma_a[j, t]

                diag[idx] += self.bk
                q[idx] += -self.bk * nom_s[j, t]

        p_sq = p_u * p_u
        for t in range(self.T):
            idx = self._u_idx(t, 0)
            diag[idx] += 2.0 * p_sq
            q[idx] += -2.0 * p_u * gamma_b[t]

        if not self.no_obs:
            eta_value = float(_as_np(eta).reshape(-1)[0])
            for t in range(self.T):
                q[self._d_idx(t)] += -eta_value
            for t in range(self.T):
                for i in range(self.M):
                    diag[self._r_idx(t, i)] += self.ro_obs

        return sparse.diags(diag, format="csc"), q

    def _build_constraints(
        self,
        *,
        nom_s_np: np.ndarray,
        A_list: Sequence,
        B_list: Sequence,
        C_list: Sequence,
        fa_list: Sequence | None,
        fb_list: Sequence | None,
        d_min,
        d_max,
    ) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray]:
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        lower: list[float] = []
        upper: list[float] = []

        def add_row(entries: list[tuple[int, float]], lb: float, ub: float) -> None:
            row = len(lower)
            for col, value in entries:
                if value != 0.0:
                    rows.append(row)
                    cols.append(col)
                    data.append(float(value))
            lower.append(float(lb))
            upper.append(float(ub))

        # Linearized dynamics: s[t+1] - A[t]s[t] - B[t]u[t] = C[t].
        for t in range(self.T):
            A_t = _as_np(A_list[t])
            B_t = _as_np(B_list[t])
            C_t = _as_np(C_list[t]).reshape(self.state_dim)
            for j in range(self.state_dim):
                entries: list[tuple[int, float]] = [(self._s_idx(t + 1, j), 1.0)]
                entries += [(self._s_idx(t, k), -A_t[j, k]) for k in range(self.state_dim)]
                entries += [(self._u_idx(t, k), -B_t[j, k]) for k in range(self.control_dim)]
                add_row(entries, C_t[j], C_t[j])

        # Initial state.
        for j in range(self.state_dim):
            add_row([(self._s_idx(0, j), 1.0)], nom_s_np[j, 0], nom_s_np[j, 0])

        # Speed bounds.
        speed_bound = np.asarray(self.robot.speed_bound, dtype=np.float64).reshape(self.control_dim)
        for t in range(self.T):
            for j in range(self.control_dim):
                add_row([(self._u_idx(t, j), 1.0)], -speed_bound[j], speed_bound[j])

        # Acceleration bounds within the horizon.
        acce_bound = np.asarray(self.robot.acce_bound, dtype=np.float64).reshape(self.control_dim)
        for t in range(1, self.T):
            for j in range(self.control_dim):
                add_row(
                    [(self._u_idx(t, j), 1.0), (self._u_idx(t - 1, j), -1.0)],
                    -acce_bound[j],
                    acce_bound[j],
                )

        if not self.no_obs:
            d_min_value = float(_as_np(d_min).reshape(-1)[0])
            d_max_value = float(_as_np(d_max).reshape(-1)[0])
            for t in range(self.T):
                add_row([(self._d_idx(t), 1.0)], d_min_value, d_max_value)

            if fa_list is None or fb_list is None:
                raise ValueError("Obstacle coefficients are required when no_obs is false")

            for t in range(self.T):
                fa_t = _as_np(fa_list[t])
                fb_t = _as_np(fb_list[t]).reshape(self.M)
                for i in range(self.M):
                    # r >= 0.
                    add_row([(self._r_idx(t, i), 1.0)], 0.0, inf)

                    # r - d + gamma_c * s_xy[t+1] >= zeta_a.
                    entries = [
                        (self._r_idx(t, i), 1.0),
                        (self._d_idx(t), -1.0),
                        (self._s_idx(t + 1, 0), fa_t[i, 0]),
                        (self._s_idx(t + 1, 1), fa_t[i, 1]),
                    ]
                    add_row(entries, fb_t[i], inf)

        matrix = sparse.coo_matrix((data, (rows, cols)), shape=(len(lower), self.nx)).tocsc()
        return matrix, np.asarray(lower), np.asarray(upper)
