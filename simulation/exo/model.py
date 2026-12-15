"""Foot + brace dynamics (report ch. 5/6), only what the controller needs. Angles in rad, + = toes up.
    J*th'' + b*th' + k*th = tau_s(th) + F*c(th)
"""
import math


class ExoModel:
    def __init__(self, p, r_pulley):
        self.A, self.BL, self.CL, self.D = (_metres(v) for v in (p.A, p.BL, p.CL, p.D))
        self.ks = p.ks
        self.L0 = p.L0/1e3
        self.J, self.Jm, self.b, self.k = p.J, p.J_motor, p.b, p.k
        self.r_pulley = r_pulley
        self.th0 = math.radians(p.th0)
        self.Jt = self.J + self.Jm*(self.moment_arm(self.th0)/r_pulley)**2

    def spring_torque(self, th):
        """Spring torque ON THE FOOT about the ankle [Nm], + = towards toes up."""
        B = _rotate(th, self.BL)
        rx, ry = B[0] - self.A[0], B[1] - self.A[1]
        L = math.hypot(rx, ry)
        f = -self.ks*(L - self.L0)
        return _cross(B, (f*rx/L, f*ry/L))

    def moment_arm(self, th):
        """Cable torque per newton [m]; negative = the cable pulls the toes down."""
        C = _rotate(th, self.CL)
        dx, dy = self.D[0] - C[0], self.D[1] - C[1]
        n = math.hypot(dx, dy)
        return _cross(C, (dx/n, dy/n))

    def inverse_dynamics(self, th, dth, ddth):
        """Cable force [N] that makes the foot follow th(t): the full nonlinear equation solved for F."""
        return (self.Jt*ddth + self.b*dth + self.k*th - self.spring_torque(th))/self.moment_arm(th)


def _metres(v):
    return (float(v[0])/1e3, float(v[1])/1e3)


def _rotate(th, v):
    c, s = math.cos(th), math.sin(th)
    return (c*v[0] - s*v[1], s*v[0] + c*v[1])


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]
