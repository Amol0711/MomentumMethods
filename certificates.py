"""Exact certificate checks for supplement pages S2 and S3 (Python 3.12)."""

from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb

# Run, sqrt(kappa), a, upper triangle of P in the order 11,12,13,22,23,33.
S2_ROWS = (
    ("R048", 10, "50", "-21 17 9 35 -8 -5"),
    ("R104", 100, "21.78", "63.35 34.25 .137 21.51 -9.625 8.921"),
    ("R160", 1000, "29.745", "-1.625 21.205 .69 29.47 -13.73 11.095"),
)
WEIGHTS = ("0 11 5/2 0", "1/4 19 1/10 1/25", "1/4000 27 13/625 0")


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def radical_sign(a, b, u):
    """Sign of a + b sqrt(u) for u > 0, by comparing squares if signs differ."""
    sa, sb = sign(a), sign(b)
    if sa * sb >= 0:
        return sa or sb
    return sa * sign(a*a - u*b*b)


def sign(x):
    if isinstance(x, Surd):
        return radical_sign(x.a, x.b, 2)
    return (x > 0) - (x < 0)


@dataclass(frozen=True)
class Surd:
    """An exact a + b sqrt(2) for the transition tuning."""
    a: Q
    b: Q

    def __neg__(self):
        return Surd(-self.a, -self.b)

    def __add__(self, v):
        if isinstance(v, Surd):
            return Surd(self.a + v.a, self.b + v.b)
        return Surd(self.a + v, self.b)

    __radd__ = __add__

    def __sub__(self, v):
        return self + (-v)

    def __rsub__(self, v):
        return -self + v

    def __mul__(self, v):
        if isinstance(v, Surd):
            return Surd(self.a*v.a + 2*self.b*v.b, self.a*v.b + self.b*v.a)
        return Surd(self.a*v, self.b*v)

    __rmul__ = __mul__

    def __rtruediv__(self, v):
        return Surd(self.a, -self.b) * (v / (self.a*self.a - 2*self.b*self.b))

    def __truediv__(self, v):
        if isinstance(v, Surd):
            return self * (1/v)
        return Surd(self.a/v, self.b/v)

    def __pow__(self, n):
        if n != 2:
            raise ValueError("Only squares are used")
        return self*self


def leading_minors(form, n):
    """Recover the symmetric matrix by polarization and its minors by elimination."""
    e = [tuple(Q(i == j) for i in range(n)) for j in range(n)]
    diag = [form(*v) for v in e]
    mat = [[None]*n for _ in e]
    for i in range(n):
        mat[i][i] = diag[i]
        for j in range(i):
            val = form(*(a+b for a, b in zip(e[i], e[j])))
            mat[i][j] = mat[j][i] = (val - diag[i] - diag[j])/2

    # On the interpolation grid a leading block might be singular. Pivot
    # separately within each block so this does not affect the larger minors.
    for size in range(1, n+1):
        block = [row[:size] for row in mat[:size]]
        det = Q(1)
        for i in range(size):
            pivot = next((j for j in range(i, size) if sign(block[j][i])), None)
            if pivot is None:
                det = Q(0)
                break
            if pivot != i:
                block[i], block[pivot] = block[pivot], block[i]
                det = -det
            det *= block[i][i]
            for j in range(i+1, size):
                c = block[j][i]/block[i][i]
                for k in range(i+1, size):
                    block[j][k] -= c*block[i][k]
        yield det


def finite_minors(row, weights):
    """S2. Evaluate t² times the three storage differences after interpolation."""
    label, n, scale, entries = row
    a, t = Q(scale), Q(1, n)
    p11, p12, p13, p22, p23, p33 = map(Q, entries.split())
    r, u, w, c = map(Q, weights.split())
    q, beta = 1-t/128, (1-t)/(1+t)
    coeff = ((1-q)*a+r+w, r, q*a+u-r, u, a+w, w)
    edges = ((0, 2), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0))
    require(min(*coeff, a-1, 100-a+c, c) >= 0, label + " weights")
    # Coefficients of the free values at x, y, x+ before subtracting the slacks.
    flow = [0, q*a, 0, -a]
    for (i, j), weight in zip(edges, coeff):
        flow[i] -= weight
        flow[j] += weight
    require(flow[1:] == [0, 0, 0], label + " function values")

    def V(x, d, g):
        X, v = t*x, (1-t)*d  # scaled by t, as is g = t h
        return ((p11*X*X + p22*v*v + p33*g*g)/2
                + p12*X*v + p13*X*g + p23*v*g)

    def J(dx, gi, gj):
        # Quadratic part after cancellation of the free function values.
        return -gj*dx - t*t*dx*dx/2 - (gi-gj-t*t*dx)**2/(2*(1-t*t))

    def decrease(x, d, gx, gy, gp):
        dp = beta*d - gy
        X = (0, x, x + beta*d/2, x + dp)
        g = (0, gx, gy, gp)
        slacks = sum(v*J(X[i]-X[j], g[i], g[j]) for (i, j), v in zip(edges, coeff))
        return q*V(x, d, gx) - V(x+dp, dp, gp) - slacks

    def lower(x, d, gx):
        return V(x, d, gx) - ((1-t)*d)**2/2 - (a-1)*J(x, gx, 0)

    def upper(x, d, gx):
        return (50*((1-t)*d)**2 - V(x, d, gx)
                - (100-a+c)*J(x, gx, 0) - c*J(-x, 0, gx))

    yield from leading_minors(decrease, 5)
    yield from leading_minors(lower, 3)
    yield from leading_minors(upper, 3)


def tunings():
    """R104 through R112. The last field selects the current certificate."""
    th = Q(51, 100)
    yield Q(1, 2), Q(1), None
    for step in ("0.05", "0.20", "0.50"):
        yield th, Q(step), None
    yield th, (2*th-1)/th**2, "K0"
    for angle in (th, Surd(Q(2), Q(-1))):
        yield angle, (4*angle-2)/(angle**2*angle), "Kf"
    yield Q(2, 3), Q(207, 125), "rank2"
    yield Q(1), Q(4, 3), "full"


def current(th, K, case):
    """Return -(1+t)² R_t from Section 5.2 in (x,p,H,g,D) coordinates."""
    omega = Q(1, 128)
    lam, m, nu, rho = 1-th, Q(0), Q(0), Q(1)
    if case == "rank2":
        lam, eta, m, rho = Q(2, 5), Q(5, 6), Q(1, 5), Q(6, 5)
    elif case == "full":
        eta = rho = Q(3, 2)
    elif case == "Kf":
        eta = th*(2-th)/(2-th*th*K)
    else:
        require(case == "K0", "unknown current tuning")
        eta = Q(0)
    j = (lam-m)/th
    i, b = 1+m-nu+j, rho-1-m+nu
    require(sign(lam-(1-th)*rho-nu) == 0, case + " multiplier identity")
    require(all(sign(v) >= 0 for v in (i-omega/7, j, rho, b, m, nu)), case + " weights")
    Cg = eta + (i+j+m+nu)/K
    delta = (m+nu)/(K*Cg)
    A = (m+(i+j)/K)/(Cg-(m+nu)/K)
    sigma = 2+2*lam*A
    tau = lam*delta/(A*(1-delta)) if sign(delta) else (1-2*lam*A)/2
    if case == "K0":
        tau = Q(0)
    if case == "rank2":
        require((delta, A, tau) == (Q(10, 169), Q(888, 1325), Q(25, 666)), case)
        # Equation (6.5). A positive leading 2-by-2 block and the given
        # null vector certify rank two for the limiting matrix in Section 4.
        matrix = ((1-2*lam, eta-m, th*rho-eta),
                  (eta-m, Cg, -(m+nu)/K),
                  (th*rho-eta, -(m+nu)/K, (rho+b+m+nu)/K-eta))
        require(matrix[0][0] == Q(1, 5) and
                matrix[0][0]*Cg-matrix[0][1]**2 == Q(49, 6900) and
                all(-25*x+9*y+21*z == 0 for x, y, z in matrix), "R111 limiting rank")
    require(all(sign(v) >= 0 for v in
                (lam, Q(1, 2)-lam, sigma, 3-sigma, tau, eta-tau/7, Q(3, 2)-eta)),
            case + " comparison")

    def residual(t, x, p, H, g, D):
        def E(X, P, h):
            return (omega*(2-omega)*X**2/2 + omega*X*P + (1+sigma*t)*P**2/2
                    - lam*(1+2*t)*P*h + (eta-tau*t)*h**2/2)

        def I(l, k):
            return -G[k]*(Z[l]-Z[k]) - (G[l]-G[k])**2/(2*K)

        u, y = p-H, x+th*t*p
        Z, G = (0, th*p, u), (H+g, H, H+D)
        slacks = ((i-omega*t)*I(0, 1) + j*I(1, 0) + rho*I(1, 2)
                  + b*I(2, 1) + m*I(2, 0) + nu*I(0, 2))
        inc = E(x+t*u, (1-t)*u/(1+t), H+D) - (1-omega*t)*E(x, p, H+g)
        return -(1+t)**2 * (inc + slacks + omega*(H*y - t*y*y/2))

    return residual


def query(th, K, case, extra):
    """Return (1+t)² (K-t²) R_q(t) on S3 in (X,u,s,D) coordinates."""
    omega, chi = (Q(1, 25), Q(0)) if case == "full" else (Q(1, 2), Q(1, 2))
    b = th + (Q(3, 4)-th/2)*omega
    J = omega*(1-omega)
    for t in (Q(0), Q(1, 7)):
        mt = omega + omega*(b-2+omega)*t
        require(all(sign(v) >= 0 for v in (1-b*t-Q(47, 56), b*t,
                    Q(1, 2)-mt, Q(1, 2)+mt, J-Q(24, 625), Q(1, 4)-J,
                    omega-(t/4 if extra else 0))), "query comparison or weights")

    def residual(t, X, u, s, D):
        beta, q = (1-t)/(1+t), 1-omega*t
        r, U = s-D, beta*u-s
        Y, y = X+th*t*beta*u, X-t*u+th*t*(u+r)
        mt = omega + omega*(b-2+omega)*t

        def E(z, v, g):
            return -g*g/4 + J*z*z + ((1-b*t)*v+mt*z+chi*t*g)**2/2

        def A(z, g):
            return g*z/t - z*z/2 - (g-t*z)**2/(2*(K-t*t))

        I = s*(Y-y)/t - D*D/(2*K)
        d = t*t/4 if extra else 0
        R = q*E(X, u, r) - E(X+t*U, U, s) - (q+d)*I - (1-q-d)*A(Y, s) - d*A(y, r)
        return (1+t)**2 * (K-t*t) * R

    return residual


def interpolate(samples):
    """Newton interpolation at t = 2, 3, ... . Return monomial coefficients."""
    coeff = [Q(0)]*len(samples)
    basis = [Q(1)]
    for j in range(len(samples)):
        for k, v in enumerate(basis):
            coeff[k] += samples[0]*v
        samples = [b-a for a, b in zip(samples, samples[1:])]
        basis = [(a-(j+2)*b)/(j+1) for a, b in zip([Q(0)]+basis, basis+[Q(0)])]
    while len(coeff) > 1 and not sign(coeff[-1]):
        coeff.pop()
    return coeff


def polynomials(form, n, degree):
    """An order-r determinant has degree <= r times the entry degree.

    Clearing denominators leaves degree <= 5 for the current form (the
    t*y² term) and <= 8 for the query form (the next T² and extra slacks).
    Integer interpolation nodes t >= 2 avoid all poles since K < 2.
    """
    grid = [tuple(leading_minors(lambda *v: form(Q(t), *v), n))
            for t in range(2, n*degree+3)]
    for r, samples in enumerate(zip(*grid), 1):
        coeff = interpolate(samples)
        require(len(coeff)-1 <= r*degree, "residual degree")
        yield coeff


def check_certificates():
    """Check every leading minor on S2 and S3 without floating-point tests."""
    finite = 0
    for row, weights in zip(S2_ROWS, WEIGHTS, strict=True):
        minors = list(finite_minors(row, weights))
        for j, value in enumerate(minors):
            bound = (Q("5e-11") if j < 5 else Q("1e-5") if j < 8 else Q("3e-5"))
            require(value > (bound if row[0] == "R160" else 0), f"{row[0]} minor {j+1}")
            finite += 1

    uniform = 0
    for index, (th, K, case) in enumerate(tunings(), 104):
        require(sign(K-Q(1, 49)) > 0 and sign(Q(12, 7)-K) >= 0, f"R{index} step")
        extra = index in (110, 111)
        if extra:
            # Original determinant at kappa = 100. Split P(t) as a + b*t.
            det = list(polynomials(query(th, K, case, False), 4, 8))[-1]
            u = K/100
            a = b = Q(0)
            for v in reversed(det):
                a, b = v+u*b, a
            require(radical_sign(a, b, u) < 0, f"R{index-56:03d} uncorrected determinant")

        forms = [(query(th, K, case, extra), 4, 8)]
        if case:
            forms.append((current(th, K, case), 5, 5))
        for form, n, degree in forms:
            for r, coeff in enumerate(polynomials(form, n, degree), 1):
                # Coefficients of (1+z)^m P(z/[7(1+z)]), in increasing order.
                m = len(coeff)-1
                transformed = [sum(coeff[k]*comb(m-k, j-k)/7**k for k in range(j+1))
                               for j in range(m+1)]
                require(all(sign(v) >= 0 for v in transformed) and sign(transformed[-1]) > 0,
                        f"R{index} {n}x{n} minor {r}")
                uniform += 1

    # S3 comparison bounds, with c² = (9 sqrt(12/7) / 14)².
    c2 = Q(81*12, 7*14**2)
    require(c2 < (1-Q(1, 128)-Q(2, 16))**2 and
            c2 < (5-1-Q(3, 128)-Q(3, 7)-Q(18, 7))**2, "current bounds")
    require(8*Q(56, 47)**2*(Q(2, 40)+Q(6, 343)) < 1 and
            max(35*7, Q(10*625, 24), 40*2) <= 261 and
            4+Q(6, 4)+Q(3, 2)*(40+Q(6, 4)+Q(16, 196)) <= 72, "query bounds")
    require((finite, uniform) == (33, 61), "minor counts")
    return (f"Exact certificates: {finite} finite minors, {uniform} polynomial minors, "
            "additional interpolation inequality verified for R054 and R055.")


if __name__ == "__main__":
    print(check_certificates())
