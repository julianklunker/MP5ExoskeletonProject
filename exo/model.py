import math


class ExoModel:
    """Foot and brace:  J*th'' + b*th' + k*th = tau_s(th) + F*c(th),  th in rad, + = toes up."""

    def __init__(self, p, r_pulley):
        self.A, self.BL, self.CL, self.D = (_mm_to_m(v) for v in (p.A, p.BL, p.CL, p.D))
        self.ks = p.ks
        self.L0 = p.L0/1e3
        self.b, self.k = p.b, p.k
        th0 = math.radians(p.th0)
        self.J = p.J + p.J_motor*(self.moment_arm(th0)/r_pulley)**2

    def spring_torque(self, th):
        B = _rotate(th, self.BL)
        rx, ry = B[0] - self.A[0], B[1] - self.A[1]
        L = math.hypot(rx, ry)
        f = -self.ks*(L - self.L0)
        return _cross(B, (f*rx/L, f*ry/L))

    def moment_arm(self, th):
        # negative: the wire pulls the toes down
        C = _rotate(th, self.CL)
        dx, dy = self.D[0] - C[0], self.D[1] - C[1]
        n = math.hypot(dx, dy)
        return _cross(C, (dx/n, dy/n))

    def inverse_dynamics(self, th, dth, ddth):
        """Wire force [N] needed for the foot to follow th(t)."""
        return (self.J*ddth + self.b*dth + self.k*th - self.spring_torque(th))/self.moment_arm(th)


def _mm_to_m(v):
    return (float(v[0])/1e3, float(v[1])/1e3)


def _rotate(th, v):
    c, s = math.cos(th), math.sin(th)
    return (c*v[0] - s*v[1], s*v[0] + c*v[1])


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]
