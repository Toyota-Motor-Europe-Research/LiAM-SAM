import numpy as np

# TODO : IMPLEMENT KF3DCVzA

# --- Chi-square 95% gates by DOF
_CHI2_95 = {1: 3.841, 2: 5.991, 3: 7.815}
_CHI2_99 = {1: 6.635, 2: 9.210, 3: 11.345}
def _chi2_gate(
        dof, 
        p=0.95, # 99% for stricter rejection)
    ):
    if p == 0.95: return _CHI2_95.get(dof, 7.815)
    # optional 99%:
    if p == 0.99:
        return {1: 6.635, 2: 9.210, 3: 11.345}.get(dof, 11.345)
    return _CHI2_95.get(dof, 7.815)

def _sym(A: np.ndarray) -> np.ndarray:
    """Symmetrize and keep float32."""
    return ((A + A.T) * 0.5).astype(np.float32)

def _force_spd(A: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Project to nearest SPD by clamping eigenvalues; return float32.
    """
    A = _sym(A)
    try:
        np.linalg.cholesky(A)
        return A.astype(np.float32)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(A.astype(np.float64))
        w = np.maximum(w, eps)
        A2 = (V * w) @ V.T
        return _sym(A2.astype(np.float32))

class KF3DCV:
    """
    3D constant-velocity KF in normalized coords - XY and Z separate.
    State: [x, y, z, vx, vy, vz]^T
    Meas:  [x, y, z]^T  (any can be NaN -> skipped)
    """
    def __init__(
            self, 
            dt=1.0/30,
            sigma_a_xy=0.05, 
            sigma_a_z=0.10,
            r_xy=0.01, 
            r_z=0.02,
            x0=None, 
            P0=None
        ):
        self.dt = float(dt)
        self.I  = np.eye(6, dtype=np.float32)

        # storing params to rebuild Q/R on demand
        self.sigma_a_xy = float(sigma_a_xy)
        self.sigma_a_z  = float(sigma_a_z)
        self.r_xy_base  = float(r_xy)
        self.r_z_base   = float(r_z)

        # base measurement covariance (can be overridden per update)
        self.R = np.diag([self.r_xy_base**2, self.r_xy_base**2, self.r_z_base**2]).astype(np.float32)

        # observation model 
        self.H = np.zeros((3,6), dtype=np.float32)
        self.H[0,0]=self.H[1,1]=self.H[2,2]=1.0

        # state mean/cov
        self.x = (np.zeros((6,1), np.float32) if x0 is None else x0.astype(np.float32).reshape(6,1))
        self.P = (np.diag([0.5,0.5,0.5,1.0,1.0,1.0]).astype(np.float32) if P0 is None else P0.astype(np.float32))

        # process noise scaling
        self.q_scale = 1.0

        # build F and Q
        self._rebuild_F_Q()

        # telemetry
        self.last_nis = None
        self.last_dof = None
        self.last_update_accepted = None

    # ---------- internals ----------
    def _cv_q_block(self, dt, sigma_a2):
        dt2 = dt*dt
        dt3 = dt2*dt
        dt4 = dt2*dt2
        return sigma_a2 * np.array([[dt4/4.0, dt3/2.0],
                                    [dt3/2.0,  dt2     ]], dtype=np.float32)
    def _rebuild_F_Q(self):
        """Rebuild F, Q_base, and Q given current dt, sigmas, and q_scale."""
        # state transition
        self.F = np.eye(6, dtype=np.float32)
        self.F[0,3] = self.dt
        self.F[1,4] = self.dt
        self.F[2,5] = self.dt

        # base process noise
        Qb = np.zeros((6,6), dtype=np.float32)
        Qb[np.ix_([0,3],[0,3])] = self._cv_q_block(self.dt, self.sigma_a_xy**2)
        Qb[np.ix_([1,4],[1,4])] = self._cv_q_block(self.dt, self.sigma_a_xy**2)
        Qb[np.ix_([2,5],[2,5])] = self._cv_q_block(self.dt, self.sigma_a_z**2)
        self.Q_base = Qb
        self.Q = self.Q_base * self.q_scale

    # ---------- public setters ----------
    def set_q_scale(self, scale: float):
        self.q_scale = float(np.clip(scale, 1e-3, 1e3))
        self.Q = self.Q_base * self.q_scale

    def set_dt(self, dt: float):
        """Update the timestep and rebuild F/Q accordingly (preserves q_scale)."""
        self.dt = float(dt)
        self._rebuild_F_Q()

    # ---------- filtering ----------
    def predict_inplace(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update_inplace(self, z_vec, gate_chi2: float = None, r_override=None):
        """
        z_vec:      iterable of len 3 for [x,y,z] (NaNs allowed to drop components)
        gate_chi2:  optional chi-square gate value
        r_override: optional (r_x, r_y, r_z) stds for this update only
        """
        z = np.asarray(z_vec, np.float32).reshape(3)
        valid = ~np.isnan(z)
        if not np.any(valid):
            self.last_nis = None; self.last_dof = 0; self.last_update_accepted = False
            return {'accepted': False, 'nis': None, 'dof': 0}

        # measurement covariance for this call
        if r_override is not None:
            rx, ry, rz = map(float, r_override)
            R_use = np.diag([rx**2, ry**2, rz**2]).astype(np.float32)
        else:
            R_use = self.R

        Hm = self.H[valid,:]
        Rm = R_use[np.ix_(valid, valid)]
        zm = z[valid].reshape(-1,1)

        innov = zm - (Hm @ self.x)
        S  = Hm @ self.P @ Hm.T + Rm

        # NIS gate
        nis = float((innov.T @ np.linalg.inv(S) @ innov)[0,0])
        dof = int(np.sum(valid))
        thr = _chi2_gate(dof) if gate_chi2 is None else gate_chi2
        if nis > thr:
            self.last_nis = nis; self.last_dof = dof; self.last_update_accepted = False
            return {'accepted': False, 'nis': nis, 'dof': dof}

        K  = self.P @ Hm.T @ np.linalg.inv(S)
        I_KH = self.I - K @ Hm
        self.x = self.x + K @ innov
        self.P = I_KH @ self.P @ I_KH.T + K @ Rm @ K.T

        self.last_nis = nis; self.last_dof = dof; self.last_update_accepted = True
        return {'accepted': True, 'nis': nis, 'dof': dof}

    def peek_next_prediction(self):
        x_next = self.F @ self.x
        return x_next[:3,0].copy()  # (x,y,z) for k+1|k
    
    def peek_next_Sxy(self, rx=None, ry=None, r_xy=None):
        """
        Return predicted measurement covariance S for XY at k+1|k.
        Args:
            rx, ry: optional per-axis measurement stds.
            r_xy:   optional scalar std (used only if rx and ry are both None).
        """
        # resolving RX/RY
        if rx is None and ry is None:
            base = self.r_xy_base if r_xy is None else float(r_xy)
            rx = base; ry = base
        elif rx is None and ry is not None:
            ry = float(ry); rx = ry
        elif rx is not None and ry is None:
            rx = float(rx); ry = rx
        else:
            rx = float(rx); ry = float(ry)

        # floors to avoid zero/too-small
        rx = max(rx, getattr(self, 'r_xy_floor', 0.0))
        ry = max(ry, getattr(self, 'r_xy_floor', 0.0))

        # predicted cov at next step
        Hxy = np.zeros((2, 6), np.float32); Hxy[0,0] = 1.0; Hxy[1,1] = 1.0
        Pp  = self.F @ self.P @ self.F.T + self.Q
        Rm  = np.diag([rx**2, ry**2]).astype(np.float32)
        S   = Hxy @ Pp @ Hxy.T + Rm

        # nsuring SPD (either via helper or tiny jitter)
        try:
            return _force_spd((S + S.T) * 0.5)
        except NameError:
            eps = 1e-9
            return (S + S.T) * 0.5 + np.eye(2, dtype=np.float32) * eps



def _chol_psd(A: np.ndarray) -> np.ndarray:
    """
    Robust Cholesky for PSD/near-SPD matrices:
    try plain, then with growing jitter, finally eigen clamp.
    Returns lower-triangular L such that A ≈ L @ L.T
    """
    A = _sym(A)
    try:
        return np.linalg.cholesky(A).astype(np.float32)
    except np.linalg.LinAlgError:
        I = np.eye(A.shape[0], dtype=np.float32)
        for j in (1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
            try:
                return np.linalg.cholesky(A + j * I).astype(np.float32)
            except np.linalg.LinAlgError:
                pass
        # eigen fix
        w, V = np.linalg.eigh(A.astype(np.float64))
        w = np.clip(w, 1e-8, None)
        A_pos = (V * w) @ V.T
        return np.linalg.cholesky(_sym(A_pos).astype(np.float32)).astype(np.float32)
