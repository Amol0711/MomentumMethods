"""Reproduce the numerical results for look-ahead momentum (Python 3.12)."""

import argparse
import csv
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from decimal import Decimal as D, ROUND_CEILING, localcontext
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt
from pathlib import Path

from certificates import S2_ROWS, check_certificates


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decimal(value):
    """Convert exact (possibly very large) fractions without binary floats."""
    return D(value.numerator) / value.denominator


# Experiment order and horizons on pages S1 and S4-S6.
KAPPAS = (100, 10_000, 1_000_000)
RAMP_PAIR = ("3.6", "3.3")     # (reported x_0, preceding x_{-1})
TOP_PAIR = ("1", "1")
SQUARE_PAIR = ((Q(1), Q(0)), (Q(0), Q(-1)))
SQUARE_THETA, SQUARE_K, SQUARE_KAPPA = Q(1, 4), Q(23, 10), 230
SQUARE_STEPS = 64
SWEEP_STEPS = 160
ENDPOINT_STEPS = 320
PROFILE_STEPS = 160
SCALED_HORIZON = 6
# Use strings so that no decimal parameter is rounded through binary floats.
NESTED = ("0.05", "0.20", "0.50")
BOUNDARIES = ("0.5", "0.51", "0.75", "1")
CURRENT = (("0.51", "K0"), ("0.51", "Kf"), ("transition", "Kf"),
           ("2/3", "207/125"), ("1", "Kq"))


def number(token):
    if token == "transition":
        return 2 - D(2).sqrt()
    q = Q(token)
    return decimal(q)


def step(theta, token):
    if token == "K0":
        return (2*theta - 1) / theta**2
    if token == "Kf":
        return (4*theta - 2) / theta**3
    if token == "Kq":
        return 4 / (1 + 2*theta)
    return number(token)


@dataclass(frozen=True)
class Case:
    label: str
    group: str
    theta: str
    K: str
    kappa: int
    steps: int


def cases(kind):
    """A deterministic, ordered design. Symbolic steps are evaluated at run precision."""
    if kind not in ("ramp", "quadratic"):
        raise ValueError(kind)
    ramp = kind == "ramp"
    design = []
    grid = [str(Q(i, 40)) for i in range(41)]
    grid += ["0.49", "0.51", "transition", "2/3", "5/6", "0.84"]
    for k in KAPPAS:
        for th in sorted(grid, key=number):
            design.append(("sweep", th, "1" if ramp else "1.5", k, SWEEP_STEPS))
        if ramp:
            design.append(("half", "0.5", "1", k, PROFILE_STEPS))
            for K in NESTED:
                t = (D(K)/k).sqrt()
                n = int((SCALED_HORIZON/t).to_integral_value(rounding=ROUND_CEILING))
                design.append(("nested", "0.51", K, k, n))
            for th, K in CURRENT:
                design.append(("current", th, K, k, PROFILE_STEPS))
        else:
            for th in BOUNDARIES:
                cap = 4 / (1 + 2*Q(th))
                for ratio in (Q(99, 100), Q(1), Q(101, 100)):
                    K = "Kq" if ratio == 1 else str(ratio*cap)
                    design.append(("endpoint", th, K, k, ENDPOINT_STEPS))
    for i, spec in enumerate(design, 1):
        yield Case(f"{'R' if ramp else 'Q'}{i:03d}", *spec)


# Objective values, gradients and projections. The origin minimizes every objective.
def top(z, kappa):
    return kappa*z*z/2, kappa*z


def rise(z, start, width):
    """Primitive and slope of a unit ramp starting at 'start'."""
    s = max(z - start, D(0))
    r = max(s - width, D(0))
    return (s*s - r*r) / (2*width), (s-r) / width


def ramps(z, kappa):
    # The derivative of phi rises from 0 to 1 and then from 1 to 1.1.
    a, ap = rise(z, D(0), D("1.5"))
    b, bp = rise(z, D("3.6"), D("0.15"))
    return z*z/2 + kappa*(a+b/10), z + kappa*(ap+bp/10)


def plus(x, y):
    return x[0]+y[0], x[1]+y[1]


def minus(x, y):
    return x[0]-y[0], x[1]-y[1]


def scale(c, x):
    return c*x[0], c*x[1]


def dot(x, y):
    return x[0]*y[0] + x[1]*y[1]


def cross(x, y):
    return x[0]*y[1] - x[1]*y[0]


def square_vertices():
    a, b = Q(2095, 5038), Q(1435, 5038)
    return ((a, b), (-b, a), (-a, -b), (b, -a))


def project(z):
    """Euclidean projection on the filled square, using its four closed edges."""
    vertices = square_vertices()
    best, shortest = None, None
    inside = True
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        edge, delta = minus(b, a), minus(z, a)
        if cross(edge, delta) < 0:
            inside = False
        s = max(Q(0), min(Q(1), dot(delta, edge)/dot(edge, edge)))
        p = plus(a, scale(s, edge))
        residual = minus(z, p)
        dist2 = dot(residual, residual)
        if shortest is None or dist2 < shortest:
            best, shortest = p, dist2
    return z if inside else best


def square(z, kappa):
    p = project(z)
    residual = minus(z, p)
    f = (dot(z, z) + (kappa-1)*dot(residual, residual))/2
    return f, plus(z, scale(kappa-1, residual)), p


def diagonal(z, kappa):
    g = z[0], kappa*z[1]
    return dot(z, g)/2, g, None


def text(value):
    """Export twenty significant digits for Decimal, and exact rational text otherwise."""
    if value is None:
        return ""
    if isinstance(value, D):
        return format(value, ".19E") if value else "0"
    return str(value)


def query_energy(th, boundary, t, p, x, G, r):
    # Equation (7.2), with r=t*f'(y). The endpoint uses chi=0.
    omega = D("0.04") if boundary else D("0.5")
    b = th + (D("0.75") - th/2)*omega
    m = omega + omega*(b-2+omega)*t
    u = p-r
    X = x+t*u
    T = (1-b*t)*u + m*X + (0 if boundary else t*r/2)
    return G-r*r/4 + omega*(1-omega)*X*X + T*T/2


def current_coefficients(c, th):
    """Endpoint parameters of (5.2)-(5.4) used as trajectory diagnostics.

    For a smaller step use the same endpoint parameters by smoothness nesting.
    No current trace is assigned at K=0.50, theta=0.51. The exclusion is asymptotic.
    """
    if c.group not in ("nested", "current") or c.K == "0.50":
        return None
    lam = 1-th
    if c.K in ("K0", "0.05"):
        eta, A, tau = D(0), D(1), D(0)
    elif c.K in ("Kf", "0.20"):
        end = step(th, "Kf")
        eta = th*(2-th)/(2-th*th*end)
        v = (2-th)/(th*end)   # (i+j)/Kf
        A = v/(eta+v)
        tau = (1-2*lam*A)/2
    elif c.K == "207/125":
        lam, eta = D(2)/5, D(5)/6
        A, tau = D(888)/1325, D(25)/666
    elif c.K == "Kq" and th == 1:
        eta, A, tau = D("1.5"), D(1)/3, D("0.5")
    else:
        raise ValueError(c)
    return lam, eta, 2+2*lam*A, tau


def current_energy(params, t, p, x, F, h):
    if params is None:
        return None
    lam, eta, sigma, tau = params
    omega = D(1)/128
    return (F + omega*(2-omega)*x*x/2 + omega*x*p + (1+sigma*t)*p*p/2
            - lam*(1+2*t)*p*h + (eta-tau*t)*h*h/2)


def scalar_rows(kind, c):
    ramp = kind == "ramp"
    objective = ramps if ramp else top
    x, prev = map(D, RAMP_PAIR if ramp else TOP_PAIR)
    th, k = number(c.theta), c.kappa
    K = step(th, c.K)
    alpha = K/k
    t = alpha.sqrt()
    beta = (1-t)/(1+t)
    par = current_coefficients(c, th) if ramp else None
    for j in range(c.steps+1):
        d = x-prev
        y = x + th*beta*d
        G, grad = objective(y, k)
        # Only grad enters the feedback law. Other samples are diagnostics.
        nxt = x + beta*d - alpha*grad
        F, hx = objective(x, k)
        v = (1-t)*d/t
        B = F + v*v/2
        row = [c.label, c.group, c.theta, c.K, k, j, x, y, grad, F, B]
        if ramp:
            p, h = v/(1+t), t*hx
            Eq = None if c.group == "sweep" else query_energy(
                th, c.K == "Kq", t, p, x, G, t*grad)
            Ec = current_energy(par, t, p, x, F, h)
            trial = B-v*h/2 if c.group == "half" else None
            row.extend((Eq, Ec, trial))
        yield tuple(row)
        prev, x = x, nxt


def planar_rows(objective):
    """Both planar examples are advanced in exact rational arithmetic."""
    x, prev = SQUARE_PAIR
    k = SQUARE_KAPPA
    alpha = SQUARE_K / k
    t = Q(isqrt(alpha.numerator), isqrt(alpha.denominator))
    if t*t != alpha:
        raise ValueError("The exact planar example requires a rational t.")
    beta = (1-t)/(1+t)
    for j in range(SQUARE_STEPS+1):
        d = minus(x, prev)
        y = plus(x, scale(SQUARE_THETA*beta, d))
        _, grad, py = objective(y, k)
        nxt = minus(plus(x, scale(beta, d)), scale(alpha, grad))
        F, _, px = objective(x, k)
        v = scale((1-t)/t, d)
        B = F + dot(v, v)/2
        projections = (*px, *py) if px is not None else ()
        yield (j, *x, *y, *projections, *grad, F, B)
        prev, x = x, nxt


def exact_ramps(z, k):
    """Piecewise evaluation for the independent rational replay in Table S2."""
    value, gradient = z*z/2, z
    for b, width, scale in [(0, Q(3, 2), k), (Q(18, 5), Q(3, 20), Q(k, 10))]:
        d = min(width, max(Q(0), z-b))
        value += scale*d*(z-b-d/2)/width
        gradient += scale*d/width
    return value, gradient


def replay(label, n, scale, entries):
    a = Q(scale)
    k, t = n*n, Q(1, n)
    beta = (1-t)/(1+t)
    A, C, H, D22, J, W = map(Q, entries.split())
    x, prev = Q(18, 5), Q(33, 10)
    trial, current, query = [], [], []
    for j in range(PROFILE_STEPS+1):
        v = (1-t)*(x-prev)/t
        y = x+beta*(x-prev)/2
        F, grad = exact_ramps(x, k)
        G, gy = exact_ramps(y, k)
        h, r = t*grad, t*gy
        nxt = 2*y-x-t*r
        T = (1-3*t/4)*((nxt-x)/t+nxt/2)+t*r/2
        trial.append(F+v*v/2-v*h/2)
        current.append(a*F+(A*x*x+D22*v*v+W*h*h)/2+C*x*v+H*x*h+J*v*h)
        query.append(G-r*r/4+nxt*nxt/4+T*T/2)
        prev, x = x, nxt
    ratios = [y/x for x, y in zip(current, current[1:])]
    peak = max(ratios)
    require(peak <= 1-t/128, f"{label}: current storage fails to contract")
    return (t*t*(trial[1]-trial[0]), query[1]/query[0], ratios[0],
            peak, ratios.index(peak), 1-t/128)


def step_grid():
    """Validate Figure 2's three branches and return its sampled table."""
    def root(function, left, right):
        positive = function(left) > 0
        if positive == (function(right) > 0):
            raise ValueError('Unbracketed root')
        for _ in range(155):
            mid = (left + right) / 2
            if positive == (function(mid) > 0):
                left = mid
            else:
                right = mid
        return (left + right) / 2

    def quartic(x):
        def polynomial(k):
            return (x**4*k**4 - 2*x*(x**3+2*x**2-1)*k**3
                    + x*(x**3+6*x**2+11*x-12)*k**2 - 2*(9*x**2-5*x-2)*k + 8*x-7)
        return root(polynomial, D("1.4"), D(2))

    def radical(x):
        q = (3-2*x).sqrt()
        return (q+1)*(5-3*q)/(q**4-q**3-4*q**2+2*q+5)

    with localcontext() as ctx:
        ctx.prec = 60
        half, tc = D('0.5'), 2-D(2).sqrt()
        first = root(lambda x:x**3-4*x+2, half, tc)
        star = root(lambda q:q**5-3*q**3-3*q**2+2*q+5, D(5)/4, D(9)/7)
        bar = (3-star**2)/2
        # The first interior quartic knot is for figure sampling only.
        knots = [('F', (half, first, tc), (32, 38), lambda x:(4*x-2)/x**3),
                 ('Q', (tc, D('0.59696828323731522'), D(2)/3, bar), (5, 30, 22), quartic),
                 ('R', (bar, D('0.85'), D(1)), (56, 63), radical)]
        rows, check = [], sha256()
        for branch, xs, counts, evaluate in knots:
            for i, n in enumerate(counts):
                for j in range(int(i > 0), n+1):
                    x = xs[i] + (xs[i+1] - xs[i])*j/n
                    k = evaluate(x)
                    k0, kq = (2*x-1)/x**2, 4/(1+2*x)
                    missed, bound = 100*(1-k/kq), 100*(1-x)**2/(2+x**2)
                    require(k0 <= k <= kq, "Figure 2 step order")
                    if tc < x < 1:
                        require(0 < missed < bound, "Figure 2 missed interval")
                    rows.append((branch, x, k, k0, kq, missed, bound if x >= tc else None))
                    line = f'\\StepSample{{{branch}}}{{{x:.15f}}}{{{k:.15f}}}\n'
                    check.update(line.encode('ascii'))
        if check.hexdigest() != 'd8a81c0b4f6b980a92a9fcb8ab6c03f719515b3285df60efb0d45851fffa3654':
            raise ValueError('Figure 2 sample mismatch')
        return rows, first, tc, bar, quartic(D(2)/3), radical(D("0.9"))


# Benchmarks below use the precision printed in the manuscript and supplement.
def check_line(name, values, expected):
    """Compare by decimal place, including trailing zeros. Indices must be exact."""
    display = []
    for value, ref in zip(values, expected.split(), strict=True):
        if isinstance(value, Q):
            value = decimal(value)
        want = D(ref)
        actual = D(value).quantize(want) if "." in ref else D(value)
        require(actual == want, f"{name}: obtained {value}, expected {ref}")
        display.append(str(actual))
    print(f"  {name:<12} " + "  ".join(display))


def analytic_checks(write):
    rows, first, tc, bar, third, ninth = step_grid()
    emit = write("figure2", "branch theta S K0 Kq missed_percent bound_percent")
    for row in rows:
        emit(row)
    require(len(rows) == 249 and first < tc < bar, "Figure 2 knot order")
    require(D("1.6586") < third < D("1.6587"), "S(2/3)")
    th = Q(51, 100)
    k0, kf, kq = (step(th, name) for name in ("K0", "Kf", "Kq"))
    require((k0, kf, kq) == (Q(200, 2601), Q(40000, 132651), Q(200, 101))
            and Q(1, 20) < k0 < Q(1, 5) < kf < Q(1, 2) < kq, "S1 step order")
    print("Figures 1-2 and Section 9.3 (249 step samples)")
    check_line("theta1, bar", (first, bar), "0.539189 0.717920")
    check_line("percentages", (100*kf/kq, 100*(1-ninth*D("2.8")/4)), "15.23 0.10861")

    # Section 9.2. Remove the unit-curvature term to evaluate the limiting profile.
    def profile(z):
        f, g = exact_ramps(z, 1)
        return f-z*z/2, g-z

    x, d = Q(18, 5), Q(3, 10)
    y = x+d/2
    Dnext = d-profile(y)[1]
    X = x+Dnext
    f, g = profile(x)
    F, G = profile(X)
    change = F-f+(Dnext**2-d**2-Dnext*G+d*g)/2
    require(y == Q(15, 4) and X == Q(14, 5) and g == G == 1 and change == Q(1, 40),
            "Figure 3 limiting increment")
    print(f"  Figure 3     limiting increment {change}")


def serialized(row):
    return tuple(map(text, row))


# In the cancellation case x_j=(-1/2)^j. These fields fall on opposite
# sides of exact decimal midpoints when evaluated at the two precisions.
ROUNDING = {("Q031", 29, 6), ("Q031", 30, 6), ("Q149", 29, 6),
            ("Q149", 30, 6), ("Q149", 14, 9)}


def precision_check(kind, c, rows, emit, ties):
    with localcontext() as ctx:
        ctx.prec = 90
        for raw, high in zip(rows, scalar_rows(kind, c), strict=True):
            lo, hi = serialized(raw), serialized(high)
            emit(lo)
            if lo == hi:
                continue
            j = raw[5]
            for col, (a, b) in enumerate(zip(lo, hi, strict=True)):
                if a == b:
                    continue
                key = (c.label, j, col)
                require(key in ROUNDING, f"60/90 digit mismatch at {key}")
                x = Q(-1, 2)**j
                exact = x if col == 6 else c.kappa*x*x/2
                unit = D(1).scaleb(D(a).adjusted()-19)
                require((Q(a)+Q(b))/2 == exact and abs(D(a)-D(b)) == unit,
                        f"Not a rounding tie at {key}")
                ties.add(key)


def energy_checks(c, rows, t, counts):
    for col, name, lower, upper, rate in (
            (11, "query", 261, 72, D("0.04") if c.K == "Kq" else D("0.5")),
            (12, "current", 16, 5, D(1)/128)):
        if rows[0][col] is None:
            continue
        previous = None
        for row in rows:
            E, B = row[col], row[10]
            require(0 < B <= lower*E and E <= upper*B, f"{c.label} {name} comparison at {row[5]}")
            if previous is not None:
                require(E <= (1-rate*t)*previous, f"{c.label} {name} decay at {row[5]}")
                counts[name] += 1
            previous = E
    if c.group == "half":
        require(all(r[10] <= 2*r[13] <= 3*r[10] for r in rows), f"{c.label} trial bounds")


def base_runs(write):
    keep = {}
    counts, designs, ties = Counter(), set(), set()
    repeats = {"R048": "R022", "R104": "R078", "R160": "R134"}
    fields = "case group theta K kappa j x y grad F B"
    for kind in ("ramp", "quadratic"):
        emit = write(kind, fields + (" E_query E_current V_trial" if kind == "ramp" else ""))
        for c in cases(kind):
            th = number(c.theta)
            K = step(th, c.K)
            t = (K/c.kappa).sqrt()
            rows = list(scalar_rows(kind, c))
            require(len(rows) == c.steps+1, f"{c.label} length")
            precision_check(kind, c, rows, emit, ties)
            designs.add((kind, th, K, c.kappa))
            counts["runs"] += 1
            counts[kind] += len(rows)
            if kind == "ramp":
                energy_checks(c, rows, t, counts)
                if c.label in repeats:
                    other = keep[repeats[c.label]][1]
                    require(all(a[5:11] == b[5:11] for a, b in zip(rows, other, strict=True)),
                            f"{c.label} repeated sweep")
                    counts["repeated"] += len(rows)
            elif th == D("0.5") and K == 2:
                require(all(text(r[6]) == text(D((-1)**r[5])) and
                            text(r[9]) == text(D(c.kappa)/2) for r in rows), f"{c.label} reflection")
                counts["reflected"] += len(rows)
            if (c.label in repeats.values() or c.group in ("half", "endpoint")
                    or c.kappa == 10000 and c.group in ("nested", "current")):
                keep[c.label] = (t, rows)
    expected = Counter(runs=345, ramp=79708, quadratic=34257, repeated=483,
                       reflected=963, query=56980, current=47080)
    require(counts == expected and len(designs) == 342, f"Base design {counts}, {len(designs)}")
    require(ties == ROUNDING, f"Unexpected set of rounding differences {ties}")
    print(f"Scalar runs: {counts['runs']}, {len(designs)} distinct, "
          f"{counts['ramp']+counts['quadratic']:,} states, {len(ties)} verified rounding differences.")
    print(f"  {counts['repeated']} repeated states, {counts['reflected']} reflected states.")
    print(f"  {counts['query']:,} query and {counts['current']:,} current contraction steps.")
    return keep, counts["runs"], len(designs), counts["ramp"]+counts["quadratic"]


def matched_row(kind, c):
    K = step(number(c.theta), c.K)
    t = (K/c.kappa).sqrt()
    start = 9*c.steps//10
    best, profile = -1, []
    for row in scalar_rows(kind, c):
        j = row[5]
        if j == 0:
            initial = row[10]
        ratio = row[9]/initial
        if j >= start and ratio > best:
            best, peak = ratio, j
        if c.group == "endpoint":
            profile.append((c.label, c.kappa, j, j*t, ratio))
    return (c.label, kind, c.group, c.theta, K, c.kappa, c.steps, c.steps*t,
            start, peak, best, ratio), profile


def matched_runs(write):
    emit = write("matched", "base_id objective group theta K kappa N Nt tail_start tail_max_at M F_N_over_B0")
    points = write("profiles", "base_id kappa j jt F_j_over_B0")
    matched, profiles = {}, {}
    for kind in ("ramp", "quadratic"):
        for c in cases(kind):
            if c.group != "sweep" and not (c.group == "endpoint" and number(c.theta) == D("0.75")
                                           and c.K != "Kq" and Q(c.K) == Q(202, 125)):
                continue
            n = isqrt(c.kappa)
            require(n*n == c.kappa and n % 10 == 0, "Matched horizon")
            use = replace(c, steps=(6 if kind == "ramp" else 1)*n)
            row, profile = matched_row(kind, use)
            with localcontext() as ctx:
                ctx.prec = 90
                other, high = matched_row(kind, use)
                require(serialized(row) == serialized(other), f"{c.label} matched precision")
                require(all(serialized(a) == serialized(b) for a, b in zip(profile, high, strict=True)),
                        f"{c.label} profile precision")
            matched[c.label] = row
            emit(row)
            if profile:
                profiles[c.label] = profile
                for p in profile:
                    points(p)
    steps = sum(row[6] for row in matched.values())
    size = sum(map(len, profiles.values()))
    require((len(matched), steps, len(profiles), size) == (285, 366300, 3, 1113), "Matched counts")
    print(f"Matched runs: {len(matched)}, {steps:,} updates, {size:,} profile points.")
    return matched, profiles


def clipping(z):
    """Second projection formula using the two orthogonal edge directions."""
    a, b = square_vertices()[:2]
    p = (Q(0), Q(0))
    for e in (plus(a, b), minus(a, b)):
        w = min(Q(1, 2), max(Q(-1, 2), dot(e, z)/dot(e, e)))
        p = plus(p, scale(w, e))
    return p


def planar_checks(write):
    cycle, pair = list(planar_rows(square)), list(planar_rows(diagonal))
    for label, data, proj in (("four_cycle", cycle, "px1 px2 py1 py2 "),
                              ("quadratic_pair", pair, "")):
        emit = write(label, "j x1 x2 y1 y2 " + proj + "g1 g2 F B")
        require(len(data) == 65, label)
        for row in data:
            emit(row)
    orbit = ((1, 0), (0, 1), (-1, 0), (0, -1))
    corners = square_vertices()
    value = Q(1299317985661, 28587929480)
    for j, row in enumerate(cycle):
        x, y, px, py = row[1:3], row[3:5], row[5:7], row[7:9]
        require(x == orbit[j % 4] and row[-2:] == (value, value+81), f"Cycle at {j}")
        require(px == clipping(x) and py == clipping(y) == corners[j % 4], f"Projection at {j}")
    y, gradient = cycle[0][3:5], cycle[0][9:11]
    require(y == (Q(53, 44), Q(9, 44)) and gradient == (Q(2000, 11), Q(-200, 11)),
            "First planar query")
    A, rot = corners[:2]
    require(cycle[0][5:7] == plus(A, scale(Q(312317, 1289650), minus(corners[-1], A))),
            "First edge projection")
    require(minus(orbit[0], cycle[0][5:7]) == scale(Q(1133589, 1289650), plus(A, corners[-1])),
            "Outward edge normal")
    v = minus(gradient, y)
    require(dot(v, A)-abs(dot(v, rot)) == Q(1194625, 110836), "Normal cone margin")
    # The discriminant numerator is convex in alpha times curvature.
    def discriminant(z):
        return (80-53*z)**2-176*(36-9*z)
    require(discriminant(Q(1, 100)) == Q(-46791, 10000) and
            discriminant(Q(23, 10)) == Q(-93719, 100) and
            (36-9*Q(1, 100))/44 == Q(3591, 4400) < 1, "Quadratic modes")
    require(pair[0][-1] == Q(163, 2), "Diagonal normalization")
    ratios = [r[-2]/pair[0][-1] for r in pair]
    print("Figure 4 and page S6 (16 exact periods)")
    check_line("F, F/B0", (value, value/cycle[0][-1]), "45.44988 0.359430")
    check_line("peak, final", (ratios.index(max(ratios)), ratios[-1]), "2 1.79494e-5")
    return cycle, pair


NESTED_IDS = ("R105", "R106", "R107")
SWEEP_IDS = ("Q040", "Q099", "Q158")
ENDPOINT_IDS = ("Q056", "Q115", "Q174")


def ramp_tables(base, write):
    print("Table S1   K, N, terminal gap / B0, peak index")
    targets = ("0.05 2684 1.93504e-4 5", "0.20 1342 1.75748e-4 1", "0.50 849 1.56374e-4 0")
    for label, ref in zip(NESTED_IDS, targets, strict=True):
        t, rows = base[label]
        N, gaps = len(rows)-1, [r[9] for r in rows]
        require(6 <= N*t < 6+t and 1000*gaps[-1] < gaps[0], f"{label} terminal gap")
        check_line(label, (D(rows[0][3]), N, gaps[-1]/rows[0][10], gaps.index(max(gaps))), ref)

    print("Table S2   scaled increment, query ratio, first and maximum current ratios, index, q")
    emit = write("witnesses", "base_id kappa scaled_trial_increment query_first current_first "
                 "current_max max_at_j q")
    targets = ("-0.08490028 0.85785244 0.77819057 0.90961903 16 0.99921875",
               "+0.01515410 0.98430073 0.96504576 0.99483138 36 0.999921875",
               "+0.02401961 0.99694124 0.99214252 0.99757035 159 0.9999921875")
    for spec, ref in zip(S2_ROWS, targets, strict=True):
        label, n = spec[:2]
        result = replay(*spec)
        t, rows = base[label]
        a, b = rows[:2]
        require(t*n == 1 and all(abs(u-decimal(w)) < D("1e-48") for u, w in zip(
            (t*t*(b[13]-a[13]), b[11]/a[11]), result[:2], strict=True)), f"{label} exact replay")
        check_line(label, result, ref)
        emit((label, n*n, *(decimal(v) if isinstance(v, Q) else v for v in result)))

    print("Table S3   minimum current and query slopes")
    targets = ("0.113992 0.781463", "0.142081 0.603804", "0.017665 0.573625",
               "0.017953 0.574626", "0.026896 0.084989")
    for index, ref in enumerate(targets, 108):
        label = f"R{index}"
        t, rows = base[label]
        slopes = [min((1-b[i]/a[i])/t for a, b in zip(rows, rows[1:])) for i in (12, 11)]
        check_line(label, slopes, ref)


def at_minus_one(theta, K, k):
    t = (K/k).sqrt()
    return (4-K*(1+2*theta)+K*(2*theta-1)*t)/(1+t)


def sweep(matched, kind, k):
    group = [r for r in matched.values() if r[1] == kind and r[2] == "sweep" and r[5] == k]
    require(len(group) == 47, f"{kind} grid at {k}")
    return group


def quadratic_tables(base, matched):
    print("Table S4   threshold, count above threshold, N, terminal and tail gaps / B0")
    targets = ("0.879856 5 10 0.0805423 0.0944612", "0.837466 8 100 1.16458 1.16458",
               "0.833742 8 1000 2.56333e12 2.56333e12")
    for label, ref in zip(SWEEP_IDS, targets, strict=True):
        r = matched[label]
        K, k, N = r[4:7]
        require(number(r[3]) == D("0.84") and K == D("1.5"), label)
        t = (K/k).sqrt()
        threshold = D(5)/6+t/(3*(1-t))
        grid = [number(row[3]) for row in sweep(matched, "quadratic", k)]
        require(all((th > threshold) == (at_minus_one(th, K, k) < 0) for th in grid), label)
        check_line(label, (threshold, sum(th > threshold for th in grid), N, r[11], r[10]), ref)
    print("Table S5   P_K(-1), N, matched and 320-step gaps / B0")
    targets = ("0.055641 10 0.185728 1.50038e-14", "-0.029355 100 55.5079 2.27007e6",
               "-0.038923 1000 1.82120e27 3.02702e8")
    for label, ref in zip(ENDPOINT_IDS, targets, strict=True):
        r = matched[label]
        th, K, k, N = number(r[3]), *r[4:7]
        require(th == D("0.75") and K == D("1.616"), label)
        k_star = K*(K*(2*th-1)/(K*(1+2*th)-4))**2
        require(k_star == D("659.39264") and at_minus_one(th, K, k_star) == 0, "Critical kappa")
        _, rows = base[label]
        check_line(label, (at_minus_one(th, K, k), N, r[11], rows[320][9]/rows[0][10]), ref)


# Reference digests of the published TikZ path coordinates. Panel and trace
# order follow the source. Each pair is formatted as x,y in pt to four places.
DIGEST = {
    "S1": "2c65daf4474daec454d9e21cfc0c28f0fcfc7d9fd63495d055f1c00f2ffa0c40",
    "S2": "9759b73e436195c517ef550d1be5286f6f00cfa7e439508879fadceadf114cbf",
    "S3": "626505e999b72431771336b1488ca764e48681a9889a6b0336a7b750170759d4",
    "S4": "2789d4d32d3232792af84e406b30b585a308df25c48a023c50a1f11d3b1e7816",
}


def figure_checks(base, matched, profiles, planar, write):
    emit = write("traces", "figure panel series x y")
    hashes = {label: sha256() for label in DIGEST}
    counts = Counter()

    def path(label, panel, series, axes, data):
        x0, xmin, xmax, ymin, ymax, height = map(D, axes.split())
        for x, y in data:
            X = x0+(D(x)-xmin)*188/(xmax-xmin)
            Y = (D(y)-ymin)*height/(ymax-ymin)
            hashes[label].update(f"{X:.4f},{Y:.4f}\n".encode("ascii"))
            emit((label, panel, series, x, y))
            counts[label] += 1

    for name in NESTED_IDS:
        _, rows = base[name]
        path("S1", "a", name, "29 -0.5 22.5 -0.03 1.04 105",
             ((r[5], r[9]/rows[0][10]) for r in rows[:23]))
    for name in NESTED_IDS:
        t, rows = base[name]
        path("S1", "b", name, "262 -0.05 6.07 -3.8 0.12 105",
             ((r[5]*t, (r[11]/rows[0][11]).log10()) for r in rows))
    for k in KAPPAS:
        path("S2", "a", k, "29 -0.018 1.018 1.1 6.8 137",
             ((number(r[3]), 10000*r[10]) for r in sweep(matched, "ramp", k)))
    for k in KAPPAS:
        path("S2", "b", k, "262 0.798 0.902 -0.22 0.22 137",
             ((number(r[3]), at_minus_one(number(r[3]), r[4], k))
              for r in sweep(matched, "quadratic", k) if D("0.8") <= number(r[3]) <= D("0.9")))
    for name in ("Q107", "Q108", "Q109"):
        _, rows = base[name]
        path("S3", "a", name, "29 -5 325 -13 12 130",
             ((r[5], (r[9]/rows[0][10]).log10()) for r in rows))
    for name in ENDPOINT_IDS:
        path("S3", "b", name, "262 -0.018 1.29 -2 29 130",
             ((r[3], r[4].log10()) for r in profiles[name]))
    for name, rows in zip(("square", "diagonal"), planar, strict=True):
        path("S4", "b", name, "262 -1.2 65.2 -5.1 0 125",
             ((r[0], decimal(r[-2]/rows[0][-1]).log10()) for r in rows))
    for name, digest in hashes.items():
        require(digest.hexdigest() == DIGEST[name], f"Figure {name} trace mismatch")
    require(sum(counts.values()) == 7315, "Figure point count")
    print(f"Figures S1-S4: {sum(counts.values()):,} trace points matched.")


def run(out):
    with localcontext() as ctx, ExitStack() as files:
        ctx.prec = 60

        def write(name, fields):
            if out is None:
                return lambda row: None
            dest = files.enter_context((out/(name+".csv")).open("x", newline="", encoding="utf-8"))
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(fields.split())
            return lambda row: writer.writerow(serialized(row))

        print(check_certificates())
        analytic_checks(write)
        base, runs, distinct, states = base_runs(write)
        planar = planar_checks(write)
        runs += len(planar)
        distinct += len(planar)
        states += sum(map(len, planar))
        require((runs, distinct, states) == (347, 344, 114095), "Page S6 totals")
        ramp_tables(base, write)
        matched, profiles = matched_runs(write)
        quadratic_tables(base, matched)
        figure_checks(base, matched, profiles, planar, write)
    print(f"PASS   {runs} base runs, {distinct} distinct configurations, "
          f"{states:,} states and {len(matched)} matched runs.")
    if out is not None:
        print(f"CSV files written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="also export the data to a new directory")
    args = parser.parse_args()
    if args.out is not None:
        try:
            args.out.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            parser.error(f"choose a new, writable output directory ({exc})")
    run(args.out)
