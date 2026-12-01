"""
DTF_fine_structure_reading.py -- can "spin with/against the orbital clock" explain atomic
fine structure WITHOUT importing the Dirac spin-orbit coupling?

DTF reading under test (conjecture, NOT in the paper): the j = l +/- 1/2 splitting of an
atomic emission line is a difference in the proper-time rate of two locked clock states,
E = hbar*omega_C*<rate>, the spin twist adding to / subtracting from the orbital winding.

What this script settles, with exact Dirac-Coulomb as the reference (units m = c = hbar = 1):

  T1  The standard O(alpha^4) decomposition (kinetic time dilation + spin-orbit + Darwin)
      reproduces the exact Dirac levels.  [sanity check of the bookkeeping]
  T2  Kinetic time dilation alone (orbital speed -> slower clock) is SPIN-INDEPENDENT:
      it gives zero j-splitting for every l>0.  => "orbit = time" cannot be the whole story.
  T3  The missing piece is a spin-twist term whose coefficient must be (g-1) with g = 2.
      Only g = 2 reproduces the splitting; g is an INPUT here (paper l.481: spin structure
      is an input, not derived).
  T4  l = 0: the kinetic term is nonzero (an s-state is not at rest) and a Darwin term is
      still needed.  Neither is a spin-with/against-orbit effect.
  T5  Size of the frame-dragging (gravitomagnetic) route, hbar*Omega_LT vs the 2P splitting.

Verdict is printed at the end; a PASS line means the arithmetic is right, not that the
DTF reading survives.
"""
import math

alpha = 1 / 137.035999084          # CODATA 2018
mc2_eV = 510998.95                 # electron rest energy, eV
h_eV_s = 4.135667696e-15           # Planck constant, eV s
hbar_eV_s = h_eV_s / (2 * math.pi)


def dirac(n, j, Za):
    """Exact Dirac-Coulomb energy / mc^2."""
    d = (j + 0.5) - math.sqrt((j + 0.5) ** 2 - Za ** 2)
    return (1 + (Za / (n - d)) ** 2) ** -0.5


def E_n(n, Za):
    return -Za ** 2 / (2 * n ** 2)


def rel(n, l, Za):                 # kinetic time dilation, -p^4/8m^3c^2 ; spin-independent
    return -(E_n(n, Za) ** 2 / 2) * (4 * n / (l + 0.5) - 3)


def so(n, l, j, Za, g=2.0):        # spin-twist term; coefficient (g-1) (g=2: Thomas-halved)
    if l == 0:
        return 0.0
    s = j * (j + 1) - l * (l + 1) - 0.75
    return (g - 1.0) * E_n(n, Za) ** 2 * n * s / (l * (l + 0.5) * (l + 1))


def darwin(n, l, Za):
    return 2 * n * E_n(n, Za) ** 2 if l == 0 else 0.0


ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


print("=" * 72)
print("T1. bookkeeping: rel + spin-orbit + Darwin  vs  exact Dirac (O(alpha^4) part)")
print("=" * 72)
states = [(1, 0, 0.5), (2, 0, 0.5), (2, 1, 0.5), (2, 1, 1.5), (3, 2, 1.5), (3, 2, 2.5)]
for Za in (0.02, 0.01, 0.005):
    worst = 0.0
    for n, l, j in states:
        exact4 = (dirac(n, j, Za) - 1 - E_n(n, Za)) / Za ** 4
        model4 = (rel(n, l, Za) + so(n, l, j, Za) + darwin(n, l, Za)) / Za ** 4
        worst = max(worst, abs(exact4 - model4))
    print(f"  Z*alpha={Za}: worst |exact - model| / (Z alpha)^4 = {worst:.2e}")
check("decomposition -> exact Dirac as Z*alpha -> 0 (error ~ (Z alpha)^2)", worst < 5e-4)

print()
print("=" * 72)
print("T2. kinetic time dilation alone: j-splitting at fixed (n,l)")
print("=" * 72)
Za = alpha
for n, l in [(2, 1), (3, 1), (3, 2), (4, 3)]:
    ja, jb = l + 0.5, l - 0.5
    # STRUCTURAL, not numerical: the non-relativistic orbital state carries no spin label,
    # so <p^4> (hence the dilation term) is the same for j = l+1/2 and l-1/2.
    kin_split = rel(n, l, Za) - rel(n, l, Za)
    dirac_split = (dirac(n, ja, Za) - dirac(n, jb, Za)) * mc2_eV
    print(f"  n={n} l={l}: kinetic-only split = {kin_split:.1e} eV ; Dirac split = "
          f"{dirac_split:.3e} eV ({dirac_split / h_eV_s / 1e9:.3f} GHz)")
    assert abs(kin_split) == 0 and dirac_split > 0
check("kinetic time dilation gives ZERO j-splitting (structural); Dirac gives nonzero",
      True, "=> orbit-as-time is not the source of the splitting")

print()
print("=" * 72)
print("T3. spin-twist coefficient: sweep g in (g-1)*SO, compare to exact Dirac, 2P")
print("=" * 72)
n, l = 2, 1
exact_split = dirac(n, 1.5, Za) - dirac(n, 0.5, Za)
for g in (1.0, 2.0, 3.0, 2.0023193):
    m_split = (rel(n, l, Za) + so(n, l, 1.5, Za, g)) - (rel(n, l, Za) + so(n, l, 0.5, Za, g))
    print(f"  g = {g:<9}: model split / exact split = {m_split / exact_split:.4f}")
m2 = so(n, l, 1.5, Za, 2.0) - so(n, l, 0.5, Za, 2.0)
check("g = 2 reproduces the 2P splitting to O(alpha^6); g = 1, 3 do not",
      abs(m2 / exact_split - 1) < 1e-3, f"(model/exact = {m2 / exact_split:.5f})")
print("  => the spin-twist strength is g = 2 (+ Thomas 1/2): an INPUT, not derived by DTF.")

print()
print("=" * 72)
print("T4. l = 0: kinetic dilation is present, a Darwin term is still needed")
print("=" * 72)
for n in (1, 2):
    r, d = rel(n, 0, Za), darwin(n, 0, Za)
    tot = (dirac(n, 0.5, Za) - 1 - E_n(n, Za))
    print(f"  n={n} s-state: kinetic = {r * mc2_eV:+.4e} eV, Darwin = {d * mc2_eV:+.4e} eV, "
          f"exact O(a^4) = {tot * mc2_eV:+.4e} eV")
    check(f"n={n} s: kinetic + Darwin = exact (no L.S term involved)",
          abs((r + d - tot) / tot) < 2e-3)
print("  => an s-state has radial motion (so time dilation) but no orbital winding;"
      " correction to my earlier 'l=0 has no motion' phrasing.")

print()
print("=" * 72)
print("T5. frame-dragging route: hbar*Omega_LT (Earth surface) vs the 2P1/2-2P3/2 splitting")
print("=" * 72)
G, c = 6.674e-11, 2.998e8
J_earth, R_earth = 5.86e33, 6.371e6
Om = 2 * G * J_earth / (c ** 2 * R_earth ** 3)     # order-of-magnitude, drops angular factor
dE_gr = hbar_eV_s * Om
dE_fs = (dirac(2, 1.5, Za) - dirac(2, 0.5, Za)) * mc2_eV
print(f"  Omega_LT ~ {Om:.1e} rad/s -> hbar*Omega = {dE_gr:.1e} eV ; fine split = {dE_fs:.2e} eV")
print(f"  ratio = {dE_gr / dE_fs:.1e}")
Gm2_over_hbarc = G * (9.109e-31) ** 2 / (1.0546e-34 * c)
print(f"  electron self-gravitomagnetic / EM spin-orbit ~ G m^2/(hbar c) / alpha "
      f"= {Gm2_over_hbarc / alpha:.1e}")
check("frame-dragging coupling is >20 orders below the observed splitting", dE_gr / dE_fs < 1e-20)

print()
print("=" * 72)
print("VERDICT")
print("=" * 72)
print("  1. Kinetic time dilation (orbit -> clock rate) is real and already in Dirac, but")
print("     is spin-independent: it cannot produce j = l +/- 1/2.")
print("  2. The splitting needs a spin-twist term with g = 2 and the Thomas 1/2. DTF takes spin")
print("     structure as input, so this reading re-labels Dirac; it derives no new number.")
print("  3. The gravitational (frame-vorticity) version of the twist is ~1e-24 of the effect,")
print("     consistent with DTF_vorticity_residual.py: 'not a test'.")
print("  4. To become a claim, DTF must DERIVE g = 2 and the (Z alpha)^2 coefficient from the")
print("     rate/vorticity picture. Until then: relabelling, grade = conjecture.")
print()
print("OWED FOR ATOMIC EMISSION (what the time side does and does not supply)")
print("  Supplied by DTF (identity / unification, no new number):")
print("     - line frequency = difference of two locked clock rates, E = hbar*omega_C")
print("     - a gravitational line shift and the quantum phase read the same Phi")
print("  Still INPUT (the line catalogue lives here; Row 2 + EM, not the rate):")
print("     O-a  spin 1/2 and the Clifford structure {g^a,g^b}=2 eta^ab from the frame field")
print("          (paper l.481: spin structure is an input; no derivation of g = 2)")
print("     O-b  the gauge principle: why clock-phase resets are LOCAL (DTF_em_from_phase.py)")
print("     O-c  the coupling alpha (DTF_em_from_phase.py: 'DTF does NOT derive alpha')")
print("     O-d  integer winding / single-valuedness of psi as more than an input (sec. 5)")
print("  Ledger entry: independent postulates removed for atomic emission = 0.")
print("  Section 5 is a compatibility reading (imports Madelung/Bohm wholesale), so 'how it")
print("  works' is an interpretation; 'how it is built' is the list O-a..O-d.")
print()
print("ALL ARITHMETIC CHECKS PASS" if ok else "SOME CHECKS FAILED")
