"""Token-lean harness: WHY does g_obs-g_bar have a max, and what sets where it sits?
Units G=a0=1.  Each candidate is g(M,r).  One table out; --plot for the figure; --why for the derivation checks.
  python3 DTF_extremum_harness.py [--only SUBSTR] [--plot] [--why]
"""
import sys, numpy as np
PHI = (1 + 5**.5) / 2

def inv(mu):
    """g(x) from x = g*mu(g), vectorised bisection in log g (mu monotone)."""
    def g(x):
        x = np.atleast_1d(x).astype(float); lo = np.full_like(x, -9.); hi = np.full_like(x, 10.)
        for _ in range(70):
            m = (lo + hi) / 2; v = 10**m * mu(10**m)
            up = v < x; lo = np.where(up, m, lo); hi = np.where(up, hi, m)
        return 10**((lo + hi) / 2)
    return g

ACC = {  # acceleration-controlled: g depends on M,r only via g_N=M/r^2
 "DTF quad (n=2)": lambda x: np.sqrt((x**2 + x*np.sqrt(x**2 + 4)) / 2),
 "simple   (n=1)": lambda x: (x + np.sqrt(x**2 + 4*x)) / 2,
 "RAR exp":        lambda x: x / (1 - np.exp(-np.sqrt(x))),
 "n=4":  inv(lambda y: y / (1 + y**4)**.25),
 "n=8":  inv(lambda y: y / (1 + y**8)**.125),
 "n=32": inv(lambda y: y / (1 + y**32)**(1/32)),
}
def dens(k):  # user's idea: far law is native (g=sqrt(M)/r); Newtonian takes over where mean density rho>rho_c
    rc = 3 / (4*np.pi)
    def f(M, r):
        gN = M / r**2; gf = np.sqrt(M) / r; rho = 3*M / (4*np.pi*r**3)
        w = 1 / (1 + (rc / rho)**k); return w*gN + (1 - w)*gf
    return f
CANDS = {n: (lambda f: (lambda M, r: f(M / r**2)))(f) for n, f in ACC.items()}
CANDS.update({"density gate k=1": dens(1), "density gate k=3": dens(3)})

def xview(f):
    x = np.logspace(-4, 4, 4001); g = f(x); d = g - x; lx = np.log(x)
    i = int(np.argmax(d)); s = np.gradient(np.log(g), lx); ds = np.gradient(s, lx)
    p = np.log(d[3000] / d[4000]) / (lx[4000] - lx[3000]) if d[4000] > 1e-300 else np.inf
    return x[i], d[i], g[i], x[int(np.argmax(ds))], p

def mscan(fMr):
    Ms = np.logspace(-2, 4, 13); rs, ex = [], 1.0
    for M in Ms:
        r = np.logspace(-3, 4, 3001) * np.sqrt(M); d = fMr(M, r) - M / r**2; rs.append(r[int(np.argmax(d))])
    e = np.polyfit(np.log(Ms), np.log(rs), 1)[0]
    gN = 0.5; g = np.array([fMr(M, np.sqrt(M / gN)) for M in Ms]); scat = np.std(np.log10(g))
    mn = min(float(np.min(fMr(M, np.logspace(-3, 4, 2001)*np.sqrt(M)) / (M / (np.logspace(-3, 4, 2001)*np.sqrt(M))**2))) for M in Ms)
    return e, scat, mn

def table(only=""):
    print(f"{'candidate':<17}{'x*=gN@max':>10}{'D*/a0':>7}{'g*/a0':>7}{'x@infl':>8}{'tail p':>7}{'r*~M^e':>8}{'scat dex':>9}{'min g/gN':>9}")
    for n, f in CANDS.items():
        if only and only not in n: continue
        e, sc, mn = mscan(f)
        v = xview(ACC[n]) if n in ACC else (np.nan,)*5
        print(f"{n:<17}{v[0]:>10.3f}{v[1]:>7.3f}{v[2]:>7.3f}{v[3]:>8.3f}{v[4]:>7.2f}{e:>8.3f}{sc:>9.3f}{mn:>9.3f}")
    print("D*=max(g-gN); tail p: D~x^-p at large x; scat: spread of log g at fixed gN over 6 decades of M; min g/gN<1 => weaker than baryons")

def why():
    g = ACC["DTF quad (n=2)"]; x = np.logspace(-3, 3, 200001); d = g(x) - x; i = np.argmax(d)
    u = 1/PHI; gs = np.sqrt(u); xs = u/np.sqrt(1 + u)
    print(f"max of D=g-gN <=> dgN/dg = 1.  quad mu: gN=g^2/sqrt(g^2+1) -> dgN/dg=g(g^2+2)/(g^2+1)^1.5=1 -> u^2+u-1=0, u=g^2=1/phi")
    print(f"analytic: g*={gs:.5f} x*={xs:.5f} D*={gs-xs:.5f} | numeric: x*={x[i]:.5f} D*={d[i]:.5f}")
    xs_ = ACC["simple   (n=1)"](x) - x
    print(f"max is NOT forced: it needs the tail D->0.  quad: D*x->{d[-1]*x[-1]:.3f} (=a0^2/2, 1-mu~a0^2/2a^2).  simple (kappa=a+a0): D(1e3)={xs_[-1]:.3f}->a0 const, no max")
    print("=> the max is the fingerprint of QUADRATURE (squares add) vs additive; it is where the cosmic share is being washed out fastest")
    print("location set by sharpness: n=2,4,8,32 above -> x* moves toward 1/4 (hard-cut limit sqrt(x)-x peak)")

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2)); x = np.logspace(-3, 2, 800)
    for n, f in ACC.items():
        d = f(x) - x; i = np.argmax(d); l, = a.semilogx(x, d, label=n, lw=2.2 if "DTF" in n else 1.2); a.plot(x[i], d[i], "o", c=l.get_color())
    a.set(xlabel=r"$g_N/a_0$", ylabel=r"$(g-g_N)/a_0$", title="extra gravity: max is forced; sharpness sets where"); a.legend(fontsize=8); a.grid(alpha=.3)
    r = np.logspace(-2, 2, 600)
    b.loglog(r, 1/r, ":", c="gray", label="far law  $\\sqrt{GMa_0}/r$"); b.loglog(r, 1/r**2, "--", c="k", label="Newton (M=1)")
    b.loglog(r, CANDS["DTF quad (n=2)"](1, r), c="C3", lw=2, label="DTF bend (M=1)")
    rt = 1.0; b.axvline(rt, c="C3", ls=":", lw=1)
    for M, ls in ((1, "-"), (100, "--")):
        rr = r * np.sqrt(M); b.loglog(rr, CANDS["density gate k=3"](M, rr), ls, c="C0", label=f"density gate k=3 (M={M})")
    b.loglog(r*10, M/(r*10)**2, ":", c="k", lw=.8, label="Newton (M=100)")
    b.loglog(r*10, CANDS["DTF quad (n=2)"](100, r*10), c="C3", ls="--", lw=1.2, label="DTF (M=100)")
    b.set(xlabel="r", ylabel="g", title="point mass: acceleration gate vs density gate (G=a0=1)"); b.legend(fontsize=7); b.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig("DTF_extremum.png", dpi=130); print("DTF_extremum.png")

def hyb(X, Xc, k=2):  # user's inversion: far law g=sqrt(GM a0)/r is native; Newtonian switches on when control X > Xc
    def f(M, r):
        gN = M / r**2; gf = np.sqrt(M) / r; w = 1 / (1 + (Xc / X(M, r))**k); return gf + (gN - gf)*w
    return f
RHO = lambda M, r: 3*M / (4*np.pi*r**3)
CONTROLS = {  # all four calibrated to knee at (M=1,r=1) so they differ only in WHAT controls the knee
 "accel a=GM/r^2":    hyb(lambda M, r: M/r**2, 1.),
 "motion v^2=GM/r":   hyb(lambda M, r: M/r, 1.),
 "density rho":       hyb(RHO, 3/(4*np.pi)),
 "rho*v^2 (dens+mot)": hyb(lambda M, r: RHO(M, r)*M/r, 3/(4*np.pi)),
 "DTF quad (ref)":    CANDS["DTF quad (n=2)"],
}
def controls():
    print(f"{'knee controlled by':<20}{'r_knee~M^e':>11}{'scat dex @fixed gN':>20}{'min g/gN':>10}")
    for n, f in CONTROLS.items():
        e, sc, mn = mscan(f); print(f"{n:<20}{e:>11.3f}{sc:>20.3f}{mn:>10.3f}")
    c = 2.99792458e8; Mpc = 3.0856775815e22; H0 = 67.4e3/Mpc; a0 = c*H0/(2*np.pi)
    print("identity (bound system): rho*v^2 = 3 g^2/(4 pi G)  => 'density with motion' IS acceleration^2 = gravity-field energy density g^2/8piG")
    print(f"field energy density at a0 / critical density = {(a0**2/8)/(3*H0**2*c**2/8):.5f} (1/12pi^2={1/(12*np.pi**2):.5f}); with a0=cH0 it would be 1/3")

def lagrangian():
    """AQUAL form: L = -rho*Phi - (a0^2/8piG) F(y), y=|gradPhi|^2/a0^2, field eq div(mu gradPhi)=4piG rho, mu=F'(sqrt-arg)."""
    from math import asinh
    Fs = {"quad (DTF)": (lambda y: np.sqrt(y*(1+y)) - np.arcsinh(np.sqrt(y)), lambda y: np.sqrt(y/(1+y))),
          "simple":     (lambda y: y - 2*np.sqrt(y) + 2*np.log1p(np.sqrt(y)), lambda y: np.sqrt(y)/(1+np.sqrt(y)))}
    for n, (F, mu) in Fs.items():
        y = np.logspace(-8, 6, 200001); d = np.gradient(F(y), y); err = np.max(np.abs(d/mu(y) - 1)[10:-10])
        sl = np.log(F(1e-6)/F(1e-7))/np.log(10); big = [F(v) - v for v in (1e2, 1e4)]
        print(f"{n:<11} F'=mu err {err:.1e} | small-y F~y^{sl:.3f} (deep: cubic 1.5) | F-y at y=1e2,1e4: {big[0]:+.2f},{big[1]:+.2f}")
    print("quad: a0^2 F = g*kappa_eff - a0^2 asinh(g/a0): the geometric-mean product plus a log of (g+kappa_eff)/a0")
    print("limits: small field ~ |gradPhi|^3/a0 (dilatation-invariant, 'native'); large field ~ |gradPhi|^2 (Newtonian/Poisson) + log correction")

def entropy():
    """Shannon-only route (no temperature, no area/4G): two independent rate-gradient spreads, local sigma_l=g and cosmic sigma_c=a0."""
    dx = 0.002; x = np.arange(-30, 30, dx)
    pdfs = {"gaussian": lambda s: np.exp(-x**2/(2*s*s))/np.sqrt(2*np.pi*s*s),
            "uniform":  lambda s: np.where(abs(x) <= s*np.sqrt(3), 1/(2*s*np.sqrt(3)), 0.),
            "laplace":  lambda s: np.exp(-abs(x)*np.sqrt(2)/s)*np.sqrt(2)/(2*s)}
    h = lambda p: -np.sum(np.where(p > 1e-300, p*np.log(np.where(p > 1e-300, p, 1)), 0))*dx
    Np = lambda p: np.exp(2*h(p))/(2*np.pi*np.e)        # Shannon entropy power
    print(f"{'spread shape':<10}{'var(X+Y)':>10}{'N(X)+N(Y)':>11}{'N(X+Y)':>9}{'EPI ratio':>10}   (g=a0=1: quadrature predicts var 2)")
    for n, f in pdfs.items():
        a, b = f(1.0), f(1.0); c = np.convolve(a, b, "same")*dx; v = np.sum(c*x**2)*dx
        print(f"{n:<10}{v:>10.4f}{Np(a)+Np(b):>11.4f}{Np(c):>9.4f}{Np(c)/(Np(a)+Np(b)):>10.4f}")
    y = np.logspace(-9, -6, 5); gs = {"count-share mu=g/k": inv(lambda t: t/np.sqrt(1+t*t)), "entropy-share mu=g^2/k^2": inv(lambda t: t*t/(1+t*t))}
    for n, g in gs.items():
        sl = np.polyfit(np.log(y), np.log(g(y)), 1)[0]; print(f"{n:<26} deep slope dlng/dlng_bar = {sl:.3f} (flat curves need 0.500)")
    m = np.linspace(-0.99, 0.99, 9); yy = m**2/(1-m**2); Fy = np.sqrt(yy*(1+yy)) - np.arcsinh(np.sqrt(yy)); Fm = m/(1-m**2) - np.arctanh(m)
    print(f"F in the share mu=g/k:  F = mu/(1-mu^2) - artanh(mu), artanh(mu) = 1/2 logit(p), p=(1+mu)/2 ; max|F(y)-F(mu)| = {np.max(abs(abs(Fy)*np.sign(m)-Fm)):.1e}")

def maxent():
    """Gaussian-channel (Shannon-Hartley) route: signal power g^2 (local gradient) over noise power a0^2 (cosmic spread)."""
    y = np.logspace(-4, 7, 4001); N = np.sqrt(1 + y)  # y>=1e-4: N-1 cancels in float below that
    Fq = np.sqrt(y*(1+y)) - np.arcsinh(np.sqrt(y))
    print("capacity C=1/2 ln(1+g^2/a0^2) nats => distinguishable levels N=e^C=kappa/a0=sqrt(1+y)  [Shannon-Hartley]; mu=sqrt(1-1/N^2)=g/kappa")
    print(f"F(N)=N sqrt(N^2-1)-arccosh(N) vs F(y): max rel err {np.max(abs((N*np.sqrt(N*N-1)-np.arccosh(N))/Fq-1)):.1e}")
    cands = {"KL shift, width a0 (Newton)": lambda y: y, "KL shift, width kappa": lambda y: y - .5*np.log1p(y),
             "KL width change": lambda y: y - np.log1p(y), "Gauss-flux share of capacity (DTF)": lambda y: np.sqrt(y*(1+y)) - np.arcsinh(np.sqrt(y))}
    print(f"{'candidate F(y)':<36}{'small-y exp':>12}{'large-y: F-y ~ c ln y, c':>26}")
    for n, f in cands.items():
        e = np.log(f(1e-6)/f(1e-7))/np.log(10); c = (f(1e6)-1e6 - (f(1e4)-1e4))/np.log(1e6/1e4)
        print(f"{n:<36}{e:>12.3f}{c:>26.3f}")
    print("target (flat curves + Newtonian limit): exponent 1.5, c=-0.5 -> only the capacity/flux form hits both; KL-shift hits c=-0.5 but is linear (not cubic) at small y")
    c_, G, hb, Mpc = 2.99792458e8, 6.6743e-11, 1.054571817e-34, 3.0856775815e22; H0 = 67.4e3/Mpc; a0 = c_*H0/(2*np.pi)
    SH = np.pi*c_**5/(G*hb*H0**2)
    print(f"G role: Newtonian field energy g^2/8piG = (a0^2/4piG) * KL, KL=y/2 nats  => G = a0^2/(4 pi * energy-per-nat-per-volume)")
    print(f"G <-> horizon count: G = pi c^5/(hbar H0^2 S_H), S_H={SH:.2e} nats (circular unless S_H is derived); one H0-quantum per R_H^3 misses G by {(a0**2/(8*np.pi*hb*H0**4/c_**3))/G:.1e}")

def relation():
    """Is G a constant or a relation?  G <-> stiffness K of u <-> areal density sigma of resolved states."""
    c_, G, hb, Mpc, yr = 2.99792458e8, 6.6743e-11, 1.054571817e-34, 3.0856775815e22, 3.15576e7
    K = c_**4/(8*np.pi*G); sig = c_**3/(4*G*hb)            # sigma = 1/(4 l_P^2): nats per m^2 (area-law normalisation, used as a DEFINITION)
    print(f"stiffness of u: K=c^4/8piG={K:.3e} N ; areal state density sigma={sig:.3e} /m^2 ; K*2pi/(hbar c sigma) = {K*2*np.pi/(hb*c_*sig):.6f} (=1 => K = hbar c sigma/2pi)")
    H0 = 67.4e3/Mpc; Om, OL = 0.315, 0.685; Hf = lambda a: H0*np.sqrt(Om*a**-3 + OL)
    a = np.logspace(-6, 4, 200001)
    def Reh(a0):  # future event horizon, proper radius at scale factor a0
        m = a >= a0; aa = a[m]; f = 1/(aa**2*Hf(aa)); return c_*a0*np.sum(0.5*(f[1:]+f[:-1])*np.diff(aa))
    for lab, a0 in (("today a=1", 1.0), ("z=1   a=.5", 0.5)):
        R = Reh(a0); H = Hf(a0); S = np.pi*R**2*c_**3/(G*hb)
        print(f"{lab}: R_eh={R/(c_*yr*1e9):.2f} Gly  S_eh={S:.2e} nats  dlnS/dt=2(H-c/R)={2*(H-c_/R)*yr:.2e}/yr")
    print("if G = pi R_eh^2 c^3/(hbar S) with S fixed, dlnG/dt = 2(H-c/R) ~1e-11/yr; lunar-laser/planetary bounds on Gdot/G are ~1e-13/yr (from memory, not rechecked) => S must track R^2, or G is not tied to the evolving horizon")

def phase():
    """Entropy vs phase: Shannon entropy of a clock's phase distribution; coherence order parameter; link to the a0 knee."""
    ph = np.linspace(0, 2*np.pi, 8192, endpoint=False); dp = ph[1]-ph[0]; n = np.arange(1, 80)
    print(f"{'sigma_phi (rad)':>15}{'S wrapped (nats)':>18}{'order param r':>15}   [synced: sigma=0 -> S=-inf(delta; S=0 on N=1 cells); uniform: ln2pi={np.log(2*np.pi):.3f}]")
    for sg in (0.05, 0.3, 1.0, 2.0, 4.0):
        r = np.exp(-n**2*sg**2/2); p = (1 + 2*np.sum(r[:, None]*np.cos(n[:, None]*ph[None, :]), 0))/(2*np.pi); p = np.clip(p, 1e-300, None)
        print(f"{sg:>15.2f}{-np.sum(p*np.log(p))*dp:>18.4f}{np.exp(-sg**2/2):>15.4f}")
    c_, Mpc = 2.99792458e8, 3.0856775815e22; H0 = 67.4e3/Mpc; a0 = c_*H0/(2*np.pi); duH = a0*(c_/H0)/c_**2
    print(f"g=a0 across R_H=c/H0: delta u = gR_H/c^2 = {duH:.4f} = 1/2pi ({1/(2*np.pi):.4f}) => s=g/a0 = 2pi*delta u_H: s=1 is one radian of phase across the horizon")
    qd = inv(lambda t: t/np.sqrt(1+t*t)); x = np.logspace(-3, 3, 600)
    def coh(k): return inv(lambda t: np.sqrt(-np.expm1(-(t/k)**2/2)))   # decohered fraction mu^2 = 1 - r, r=exp(-s^2/2), a0 -> k*a0
    best = min(((np.max(abs(np.log10(qd(x)/coh(k)(x)))), k) for k in np.linspace(.4, 2.0, 41)))
    d1 = np.max(abs(np.log10(qd(x)/coh(1.0)(x)))); gc = coh(best[1])(x); dd = gc - x
    print(f"phase-coherence mu=sqrt(1-r) vs quadrature: max gap {d1:.3f} dex at k=1; best a0 rescale k={best[1]:.2f} -> {best[0]:.3f} dex (SPARC scatter ~0.2 dex); coherence Delta peaks at gN={x[np.argmax(dd)]:.3f} a0 (quad 0.486), tail ~exp not 1/x")

def proper():
    """Which acceleration enters kappa_a?  A: body's proper accel (0 for geodesic).  B: acceleration of the rate-congruence = field g.
    B has a price: the external-field effect (EFE).  Quasi-linear AQUAL, internal field g_i << external g_e (approximate)."""
    mu = lambda s: s/np.sqrt(1+s*s); gq = ACC["DTF quad (n=2)"]
    print("A (body proper accel): geodesic orbit a=0 -> kappa_eff=a0, mu=0 -> g_bar=0 for every orbit: degenerate, not a candidate")
    print("B (congruence accel = field g = c^2 grad ln u, paper SS rate 'drive'; = body accel RELATIVE to congruence, a=v^2/r): what AQUAL uses")
    print(f"{'g_e/a0':>7}{'G_eff/G perp':>14}{'G_eff/G par':>13}{'isolated g/gN @gi=.01':>23}{'@gi=.001':>10}")
    for se in (0.03, 0.1, 0.3, 1.0, 2.0):
        L = 1/(1+se*se); print(f"{se:>7.2f}{1/mu(se):>14.2f}{1/(mu(se)*(1+L)):>13.2f}{float(gq(0.01))/0.01:>23.2f}{float(gq(0.001))/0.001:>10.2f}")
    print("EFE: uniform external field (locally removable in GR) changes internal dynamics. Isolated deep enhancement ~sqrt(a0/gN) is capped at ~1/mu(g_e). Milky Way at the Sun: g_e~2 a0.")

def alpha():
    """What the clock/entropy picture can and cannot say about alpha (the paper: 'DTF does NOT derive alpha')."""
    e, eps0, hb, c_, me = 1.602176634e-19, 8.8541878128e-12, 1.054571817e-34, 2.99792458e8, 9.1093837015e-31
    al = e**2/(4*np.pi*eps0*hb*c_); lam = hb/(me*c_); w = me*c_**2/hb
    print(f"alpha=1/{1/al:.3f}; Coulomb energy at the clock's own radian length / hbar*omega_C = {e**2/(4*np.pi*eps0*lam)/(hb*w):.6f}  (= alpha: exact identity, i.e. alpha = r_e/lambda_C, not a derivation)")
    wL = 0.375*al**2*me*c_**2/hb; A = (2/3)**8*al**5*me*c_**2/hb
    print(f"H 2p->1s: omega={wL:.3e}/s, A={A:.3e}/s => ticks per decay omega/A={wL/A:.2e} = {wL/A*al**3:.2f}/alpha^3  (alpha^3 = alpha x (a_B/lambda)^2 dipole size: textbook QED)")
    print(f"numerology: exp(-pi^2/2)=1/{1/np.exp(-np.pi**2/2):.2f} vs 1/{1/al:.3f} ({100*(1/np.exp(-np.pi**2/2)/(1/al)-1):+.1f}%): chance-level given how many combinations exist, NOT a result")
    d = (2/(3*np.pi))*np.log(91187.6/0.51099895); print(f"running: electron-only one loop 1/alpha(M_Z)={1/al-d:.2f} (log of scale ratio ~ ln N; full SM ~128, from memory) => alpha is a relation to resolution scale")

if __name__ == "__main__":
    A = sys.argv[1:]; only = A[A.index("--only") + 1] if "--only" in A else ""
    table(only)
    if "--why" in A: why()
    if "--controls" in A: controls()
    if "--lagrangian" in A: lagrangian()
    if "--entropy" in A: entropy()
    if "--maxent" in A: maxent()
    if "--relation" in A: relation()
    if "--phase" in A: phase()
    if "--proper" in A: proper()
    if "--alpha" in A: alpha()
    if "--plot" in A: plot()
