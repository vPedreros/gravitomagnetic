"""
Independent sympy check of the nDGP brane equations at Post-Friedmann order.
Reproduces Koyama & Silva (2007) and the c^-3 gravitomagnetic (0i) equation.
See README.md for conventions. Run:  python3 ndgp_pf_sympy.py   (about 1-2 minutes)

Setup (cosmic time t, lam = 1/c is the only expansion parameter):
  ds^2 = -N^2 (1 + 2 lam^2 Phi)/lam^2 dt^2 + 2 lam^2 A^2 B_i dt dx^i + A^2 (1 - 2 lam^2 Psi) dx^2 + dY^2
  N = 1 + sigma lam Y a''/a',   A = a (1 + sigma lam Y H)      (Deffayet, flat 5D bulk)
  brane bent at Y = r_c phi = lam R vphi,  R = r_c/c fixed,  phi = lam^2 vphi  (vphi = Koyama-Silva phi)
  Bulk functions are Taylor-expanded about Y = 0: f = f0 + Y f1 + Y^2 f2/2.
  Israel: I = G - (1/r_c)(K - gamma K);  Gauss: R4 - K^2 + K.K = 0.
Note: the first, linearised step (O(eps) in the 4D metric perturbation) is exact at the orders kept,
because the metric perturbation is O(lam^2) relative to the background.
"""
import sympy as sp, time

lam, s, R = sp.symbols('lambda sigma R', real=True)
t, x1, x2, x3, Y = sp.symbols('t x1 x2 x3 Y', real=True)
X4 = [t, x1, x2, x3]; X5 = [t, x1, x2, x3, Y]; xs = (x1, x2, x3)
a = sp.Function('a')(t); H = a.diff(t)/a; Hd = H.diff(t)
F = lambda n: sp.Function(n)(*X4)
Phi0, Phi1, Phi2, Psi0, Psi1, Psi2, ph = [F(n) for n in ['Phi0','Phi1','Phi2','Psi0','Psi1','Psi2','vphi']]
Bs = [[F(f'B{i}_{k}') for k in range(3)] for i in (1, 2, 3)]

def lamdeg(term):
    return sum(ex for b, ex in (f.as_base_exp() for f in sp.Mul.make_args(term)) if b == lam)
def trunc(e, nmax):
    e = sp.expand(e)
    return sp.Add(*[tm for tm in sp.Add.make_args(e) if lamdeg(tm) <= nmax])
def taylor(f0, f1, f2): return f0 + Y*f1 + Y**2*f2/2

def build():
    Phi = taylor(Phi0, Phi1, Phi2); Psi = taylor(Psi0, Psi1, Psi2)
    B = [taylor(*Bs[i]) for i in range(3)]
    N = 1 + lam*s*Y*(H + Hd/H); A = a*(1 + lam*s*Y*H)
    g = sp.zeros(5)
    g[0, 0] = -N**2*(1 + 2*lam**2*Phi)/lam**2
    for i in range(3):
        g[0, i+1] = g[i+1, 0] = A**2*lam**2*B[i]
        g[i+1, i+1] = A**2*(1 - 2*lam**2*Psi)
    g[4, 4] = 1
    iN2 = trunc(sp.series(1/N**2, lam, 0, 6).removeO(), 5)
    iA2 = trunc(sp.series(1/A**2, lam, 0, 6).removeO(), 5)
    gi = sp.zeros(5)
    gi[0, 0] = trunc(-lam**2*iN2*(1 - 2*lam**2*Phi), 6)
    for i in range(3):
        gi[i+1, i+1] = trunc(iA2*(1 + 2*lam**2*Psi), 5)
        gi[0, i+1] = gi[i+1, 0] = trunc(lam**4*iN2*B[i], 6)
    gi[4, 4] = 1
    return [[trunc(e, 6) for e in r] for r in g.tolist()], gi.tolist()

def christoffel(g, gi, nmax=4):
    dg = [[[sp.diff(g[A][B], X5[D]) for D in range(5)] for B in range(5)] for A in range(5)]
    low = [[[(dg[D][B][A] + dg[D][A][B] - dg[A][B][D])/2 for B in range(5)] for A in range(5)] for D in range(5)]
    Gam = [[[None]*5 for _ in range(5)] for _ in range(5)]
    for C in range(5):
        for A in range(5):
            for B in range(A, 5):
                Gam[C][A][B] = Gam[C][B][A] = trunc(sum(gi[C][D]*low[D][A][B] for D in range(5) if gi[C][D] != 0), nmax)
    return Gam

def brane_quantities(g, gi, Gam, nmax=3):
    f = lam*R*ph
    on = lambda e: trunc(e.subs(Y, f), nmax+2)
    df = [sp.diff(f, v) for v in X4]
    m = [-d for d in df] + [1]
    norm2 = trunc(sum(gi[A][B].subs(Y, f)*m[A]*m[B] for A in range(5) for B in range(5)), nmax+2)
    u = sp.Symbol('u')
    inorm = trunc(sp.series(1/sp.sqrt(1 + (norm2 - 1)*u), u, 0, 3).removeO().subs(u, 1), nmax+2)
    n = [trunc(mi*inorm, nmax+2) for mi in m]
    e = [[1 if A == mu else (df[mu] if A == 4 else 0) for A in range(5)] for mu in range(4)]
    GamOn = [[[on(Gam[C][A][B]) for B in range(5)] for A in range(5)] for C in range(5)]
    gOn = [[on(g[A][B]) for B in range(5)] for A in range(5)]
    gam = sp.zeros(4); K = sp.zeros(4)
    for mu in range(4):
        for nu in range(mu, 4):
            gam[mu, nu] = gam[nu, mu] = trunc(sum(e[mu][A]*e[nu][B]*gOn[A][B] for A in range(5) for B in range(5)), nmax+1)
            k = sum(e[nu][B]*sp.diff(n[B], X4[mu]) for B in range(5))
            k -= sum(e[mu][A]*e[nu][B]*GamOn[C][A][B]*n[C] for A in range(5) for B in range(5) for C in range(5) if GamOn[C][A][B] != 0)
            K[mu, nu] = K[nu, mu] = trunc(k, nmax)
    return gam, K

ep = sp.Symbol('ep')
def lin(e):
    e = sp.expand(e); return e.coeff(ep, 0) + ep*e.coeff(ep, 1)
def einstein_lin(gam, nmax=4):
    gb = sp.diag(-1/lam**2, a**2, a**2, a**2)
    d = (gam - gb).applyfunc(lambda e: trunc(e, nmax))
    G = gb + ep*d; gbi = gb.inv(); Gi = gbi - ep*gbi*d*gbi
    dG = [[[sp.diff(G[A, B], X4[C]) for C in range(4)] for B in range(4)] for A in range(4)]
    Gam = [[[lin(sum(Gi[l, k]*(dG[k][i][j] + dG[k][j][i] - dG[i][j][k]) for k in range(4))/2)
             for j in range(4)] for i in range(4)] for l in range(4)]
    Ric = sp.zeros(4)
    for i in range(4):
        for j in range(i, 4):
            e = sum(sp.diff(Gam[l][i][j], X4[l]) - sp.diff(Gam[l][i][l], X4[j]) for l in range(4))
            e += sum(Gam[l][l][m]*Gam[m][i][j] - Gam[l][j][m]*Gam[m][i][l] for l in range(4) for m in range(4))
            Ric[i, j] = Ric[j, i] = lin(e)
    Rs = lin(sum(Gi[i, j]*Ric[i, j] for i in range(4) for j in range(4)))
    return (Ric - G*Rs/2).applyfunc(lin).subs(ep, 1), Gi.subs(ep, 1)

if __name__ == '__main__':
    t0 = time.time()
    g, gi = build(); Gam = christoffel(g, gi)
    gam, K = brane_quantities(g, gi, Gam)
    Ein, gami = einstein_lin(gam)
    Ktr = trunc(sum(gami[i, j]*K[i, j] for i in range(4) for j in range(4)), 3)
    I = Ein - (lam/R)*(K - gam*Ktr)
    Kup = [[trunc(sum(gami[i, k]*gami[j, l]*K[k, l] for k in range(4) for l in range(4)), 3) for j in range(4)] for i in range(4)]
    KK = trunc(sum(Kup[i][j]*K[i, j] for i in range(4) for j in range(4)), 2)
    R4 = -trunc(sum(gami[i, j]*Ein[i, j] for i in range(4) for j in range(4)), 2)
    print(f'geometry built in {time.time()-t0:.0f} s')

    S1 = {s**2: 1}
    lap = lambda f: sum(sp.diff(f, v, 2) for v in xs)
    Q = lap(ph)**2 - sum(sp.diff(ph, p, q)**2 for p in xs for q in xs)
    beta = 1 - 2*s*R*H*(1 + Hd/(3*H**2)); alpha = 1 - s*R*(2*H + Hd/H)
    zero = {Phi0: 0, Psi0: 0, ph: 0}
    for fs in Bs: zero.update({f: 0 for f in fs})
    chk = lambda e: sp.simplify(sp.expand(e).subs(S1))

    # t-components: 00 at lam^0, ij and Gauss and 0i at lam^2 (= c^-2, c^-2, c^-3 in x^0 components)
    I00 = sp.expand(trunc(I[0, 0], 0)).subs(S1)
    Iii = sum(sp.expand(trunc(I[i, i], 2)/lam**2) for i in (1, 2, 3)).subs(S1)
    I12 = sp.expand(trunc(I[1, 2], 2)/lam**2).subs(S1)
    Gs = sp.expand(trunc(R4 - Ktr**2 + KK, 2)/lam**2).subs(S1)
    bg = lambda e: e.subs(zero).doit()
    print('background I00 - (3H^2 - 3 sigma H/R):', chk(bg(I00) - (3*H**2 - 3*s*H/R)))
    print('background Gauss:', chk(bg(Gs)))
    I00p = I00 - bg(I00); Iiip = Iii - bg(Iii)
    print('I00 check:', chk(I00p - (2*lap(Psi0)/a**2 + (1 - 2*s*R*H)*lap(ph)/a**2 + R**2*Q/(2*a**4))))
    print('I12 check:', chk(I12 - (-sp.diff(Phi0 - Psi0 - alpha*ph, x1, x2)
          + R**2/a**2*(sp.diff(ph, x3, 2)*sp.diff(ph, x1, x2) - sp.diff(ph, x1, x3)*sp.diff(ph, x2, x3)))))
    print('Gauss check:', chk(Gs - 2*lap(2*Psi0 - Phi0)/a**2))
    ydf = [Phi1, Phi2, Psi1, Psi2] + [Bs[i][k] for i in range(3) for k in (1, 2)]
    eqs = [I00, Iii, I12, Gs] + [trunc(I[0, i], 2) for i in (1, 2, 3)]
    print('no normal derivatives (d_y Phi, d_y Psi, d_y B) survive:', not any(e.has(f) for e in eqs for f in ydf))
    print('Koyama-Silva closure:', chk(I00p - Iiip/a**2 - Gs - (3*beta*lap(ph)/a**2 + R**2*Q/a**4)))
    PhiInd = sp.expand(-(gam[0, 0]*lam**2 + 1)/(2*lam**2)).subs(lam, 0)
    print('Phi_ind - [Phi0 + sigma R (H + Hd/H) phi]:', chk(PhiInd - Phi0 - s*R*(H + Hd/H)*ph))
    print('linear Phi_ind - (1+3beta)/2 phi:', chk(PhiInd.subs({Phi0: 2*alpha*ph}) - (1 + 3*beta)/2*ph))
    u = sp.diff(ph, t) - H*ph; Bv = [Bs[i][0] for i in range(3)]
    def exp0i(i):
        xi = xs[i]
        return (sp.Rational(1, 2)*(sum(sp.diff(Bv[k], xi, xs[k]) for k in range(3)) - lap(Bv[i]))
                + sp.diff(2*(sp.diff(Psi0, t) + H*Phi0) + (1 - 2*s*R*H)*u, xi)
                + R**2/a**2*(sp.diff(u, xi)*lap(ph) - sum(sp.diff(u, xs[j])*sp.diff(ph, xi, xs[j]) for j in range(3))))
    print('0i checks:', [chk(sp.expand(trunc(I[0, i+1], 2)/lam**2) - exp0i(i)) for i in range(3)])
    print(f'done in {time.time()-t0:.0f} s  (every check above should print 0 / True)')
