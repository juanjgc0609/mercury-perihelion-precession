#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Precesión del perihelio de Mercurio — verificación completa y figuras
=====================================================================
Modelo (Binet + Relatividad General):   u'' + u = GM/L^2 + (3GM/c^2) u^2 ,  u = 1/r
Adimensional (w = p u, p = L^2/GM, alpha = 3GM/(c^2 p)):  w'' = -w + 1 + alpha w^2

Uso:  python3 precesion_perihelio.py            (genera figuras/ y resultados.json)
Requiere: numpy, scipy, mpmath, sympy, matplotlib
"""
import os, json, sys
import numpy as np
import mpmath as mp
import sympy as sp
from scipy.integrate import solve_ivp, cumulative_simpson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figuras"
os.makedirs(OUT, exist_ok=True)
RES = {}                      # resultados que se guardan en JSON
LOG = []                      # líneas de la verificación

if hasattr(sys.stdout, "reconfigure"):          # la consola de Windows no usa UTF-8 por defecto
    sys.stdout.reconfigure(encoding="utf-8")

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.append(s)

# ------------------------------------------------------------------ datos
G, M_SUN, C = 6.67430e-11, 1.98847e30, 2.99792458e8
A_M, E_M, T_M_DIAS, N_SIGLO = 5.7909e10, 0.20563, 87.969, 415.20
GM = G * M_SUN
P_M = A_M * (1 - E_M**2)
ALPHA_M = 3 * GM / (C**2 * P_M)
ARCSEC = 180.0 / np.pi * 3600.0
AU = 1.495978707e11
PLANETAS = {                  # a [m], e   (valores de referencia estándar)
    "Mercurio": (A_M, E_M),
    "Venus":    (0.723332 * AU, 0.006772),
    "Tierra":   (1.000000 * AU, 0.016709),
    "Marte":    (1.523679 * AU, 0.093400),
    "Ícaro":    (1.0779 * AU, 0.8269),
}

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.28, "axes.titlesize": 10.5,
    "savefig.dpi": 220, "savefig.bbox": "tight", "legend.framealpha": 0.92,
})
NAVY, RED, GREEN, ORANGE, GREY, PURPLE = "#1f3b73", "#c0392b", "#2e8b57", "#e08a1e", "#7f8c8d", "#7d3c98"

# ------------------------------------------------------------------ núcleo numérico
def rhs(alpha):
    return lambda t, y: [y[1], -y[0] + 1.0 + alpha * y[0] ** 2]

def integrar(alpha, e, phi_max, rtol=1e-12, atol=1e-14, perihelios=True):
    """Integra w''=-w+1+alpha w^2 desde el perihelio (w=1+e, w'=0). Devuelve sol densa y tiempos de perihelio."""
    ev = lambda t, y: y[1]
    ev.direction = -1                                  # w' pasa de + a - : máximo de w = perihelio
    sol = solve_ivp(rhs(alpha), (0, phi_max), [1 + e, 0.0], method="DOP853",
                    rtol=rtol, atol=atol, dense_output=True, events=ev if perihelios else None)
    peri = np.array([t for t in sol.t_events[0] if t > 0.5]) if perihelios else None
    return sol, peri

def energia(alpha, w, v):
    return v**2 + w**2 - 2 * w - (2 * alpha / 3) * w**3

def delta_phi_exacto(alpha, e, dps=70):
    """Avance exacto por órbita (rad) vía integral elíptica completa K(m).
    P(w)=C+2w-w^2+(2a/3)w^3 = (2a/3)(w-r1)(w-r2)(w-r3);  movimiento acotado entre r1<r2 (r3 = raíz de la barrera).
    Devuelve None si no hay órbita acotada (raíces complejas o w0 = 1+e fuera del pozo)."""
    mp.mp.dps = dps
    al, wp = mp.mpf(alpha), 1 + mp.mpf(e)
    A3 = 2 * al / 3
    q1 = -1 + A3 * wp                      # P(w) = (w-wp)(A3 w^2 + q1 w + q0)
    q0 = 2 + q1 * wp
    D = q1**2 - 4 * A3 * q0
    if D <= 0: return None
    sD = mp.sqrt(D)
    s_big, s_small = (-q1 + sD) / (2 * A3), 2 * q0 / (-q1 + sD)
    r1, r2, r3 = sorted([wp, s_small, s_big])
    if wp == r3: return None
    m = (r2 - r1) / (r3 - r1)
    Phi = 4 * mp.ellipk(m) / mp.sqrt(A3 * (r3 - r1))
    return float(Phi - 2 * mp.pi)

def rk4(alpha, y0, phi_end, n):
    h = phi_end / n
    w, v = y0
    for _ in range(n):
        a1, b1 = v, -w + 1 + alpha * w * w
        w2, v2 = w + h / 2 * a1, v + h / 2 * b1
        a2, b2 = v2, -w2 + 1 + alpha * w2 * w2
        w3, v3 = w + h / 2 * a2, v + h / 2 * b2
        a3, b3 = v3, -w3 + 1 + alpha * w3 * w3
        w4, v4 = w + h * a3, v + h * b3
        a4, b4 = v4, -w4 + 1 + alpha * w4 * w4
        w += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        v += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
    return w, v

def w_PL(alpha, e, phi):          # solución Poincaré–Lindstedt a O(alpha)
    tau = (1 - alpha) * phi
    return (1 + e * np.cos(tau) + alpha * ((1 + e**2 / 2) - e**2 / 6 * np.cos(2 * tau) - (1 + e**2 / 3) * np.cos(tau)))

def w_naive(alpha, e, phi):       # desarrollo regular (con término secular)
    return 1 + e * np.cos(phi) + alpha * ((1 + e**2 / 2) + e * phi * np.sin(phi) - e**2 / 6 * np.cos(2 * phi)
                                           - (1 + e**2 / 3) * np.cos(phi))

def w_pm(alpha):                  # equilibrios
    s = np.sqrt(1 - 4 * alpha)
    return (1 - s) / (2 * alpha), (1 + s) / (2 * alpha)

# =============================================================================
# 1. VERIFICACIONES SIMBÓLICAS (sympy)
# =============================================================================
def verificaciones_simbolicas():
    log("\n=== 1. VERIFICACIONES SIMBÓLICAS ===")
    phi = sp.symbols("phi", real=True)
    GMs, L, c, e_, al = sp.symbols("GM L c e alpha", positive=True)
    u = sp.Function("u")(phi)
    # (a) Binet newtoniano:  r'' - r phi'^2 = -GM/r^2
    phidot = L * u**2
    rdot = -L * sp.diff(u, phi)
    rddot = sp.diff(rdot, phi) * phidot
    eq = rddot - (1 / u) * phidot**2 + GMs * u**2
    binet = sp.simplify(eq / (-L**2 * u**2) - (sp.diff(u, phi, 2) + u - GMs / L**2))
    log("(a) Binet newtoniano, residuo =", binet)
    # (b) geodésica de Schwarzschild: derivar la ecuación de energía
    rs = 2 * GMs / c**2
    Efun = sp.diff(u, phi)**2 + (1 - rs * u) * (c**2 / L**2 + u**2)
    claim = 2 * sp.diff(u, phi) * (sp.diff(u, phi, 2) + u - GMs / L**2 - 3 * GMs / c**2 * u**2)
    geo = sp.simplify(sp.expand(sp.diff(Efun, phi) - claim))
    log("(b) Geodésica Schwarzschild: d/dphi(energía) - 2u'(u''+u-GM/L^2-3GM u^2/c^2) =", geo)
    # (c) primera integral adimensional
    w = sp.Function("w")(phi)
    Ew = sp.diff(w, phi)**2 + w**2 - 2 * w - sp.Rational(2, 3) * al * w**3
    dE = sp.diff(Ew, phi).subs(sp.diff(w, phi, 2), -w + 1 + al * w**2)
    log("(c) dE/dphi sobre soluciones =", sp.simplify(dE))
    # (d) Poincaré–Lindstedt: residuo hasta O(alpha)
    tau = (1 - al) * phi
    wPL = 1 + e_ * sp.cos(tau) + al * ((1 + e_**2 / 2) - e_**2 / 6 * sp.cos(2 * tau) - (1 + e_**2 / 3) * sp.cos(tau))
    resid = sp.diff(wPL, phi, 2) + wPL - 1 - al * wPL**2
    ser = sp.series(resid, al, 0, 2).removeO()
    log("(d) Residuo de la solución P-L, orden alpha^0 y alpha^1 =", sp.simplify(ser))
    log("    w_PL(0) - (1+e) =", sp.simplify(wPL.subs(phi, 0) - (1 + e_)),
        " ; w_PL'(0) =", sp.simplify(sp.diff(wPL, phi).subs(phi, 0)))
    # (e) término resonante del desarrollo regular: w1''+w1 = w0^2
    w0 = 1 + e_ * sp.cos(phi)
    w1 = (1 + e_**2 / 2) + e_ * phi * sp.sin(phi) - e_**2 / 6 * sp.cos(2 * phi)
    log("(e) w1''+w1 - w0^2 =", sp.simplify(sp.diff(w1, phi, 2) + w1 - w0**2))
    # (f) frecuencia lineal y fórmula de Delta phi
    for a_ in (0.01, 0.05, 0.1, 0.2):
        wm, _ = w_pm(a_)
        log(f"(f) alpha={a_}: omega^2 = 1-2 alpha w_- = {1 - 2 * a_ * wm:.12f}  vs sqrt(1-4 alpha) = {np.sqrt(1 - 4 * a_):.12f}")
    # (g) Delta phi = 6 pi GM/(c^2 p) con p = L^2/GM
    Lsym, pp = sp.symbols("L p", positive=True)
    ex = sp.simplify(2 * sp.pi * (3 * GMs / c**2) * (GMs / Lsym**2) - 6 * sp.pi * GMs / (c**2 * (Lsym**2 / GMs)))
    log("(g) 2π·ε·A - 6πGM/(c² p) con p=L²/GM =", ex)
    # (h) w_L = 3/(2 alpha) - 2 w_+  (raíz simple del pozo a la altura de la barrera)
    wp_ = (1 + sp.sqrt(1 - 4 * al)) / (2 * al)
    V = lambda x: x**2 - 2 * x - sp.Rational(2, 3) * al * x**3
    wL = 3 / (2 * al) - 2 * wp_
    log("(h) V(w_L) - V(w_+) en alpha=0.1:", sp.N((V(wL) - V(wp_)).subs(al, 0.1), 12),
        " ; V'(w_+) en alpha=0.1:", sp.N(sp.diff(V(sp.Symbol('x')), sp.Symbol('x')).subs(sp.Symbol('x'), wp_).subs(al, 0.1), 12))

# =============================================================================
# 2. RESULTADOS PARA MERCURIO
# =============================================================================
def mercurio():
    log("\n=== 2. MERCURIO ===")
    T_kepler = 2 * np.pi * np.sqrt(A_M**3 / GM)
    log(f"GM = {GM:.6e} m^3/s^2 ; p = a(1-e^2) = {P_M:.6e} m ; L^2 = GM p = {GM*P_M:.6e}")
    log(f"T (Kepler) = {T_kepler:.6e} s = {T_kepler/86400:.4f} d (dato: 7.6005e6 s, 87.969 d)")
    log(f"N = 36525/87.969 = {36525/T_M_DIAS:.4f}  (dato: 415.20)")
    log(f"alpha = 3GM/(c^2 p) = {ALPHA_M:.6e} ; epsilon=3GM/c^2 = {3*GM/C**2:.4f} m ; A = 1/p = {1/P_M:.6e} 1/m")
    log(f"r_s = 2GM/c^2 = {2*GM/C**2:.3f} m ; r_p(perihelio) = {A_M*(1-E_M):.6e} m ; r_a = {A_M*(1+E_M):.6e} m")
    d1 = 2 * np.pi * ALPHA_M
    d_cir = 2 * np.pi * ((1 - 4 * ALPHA_M) ** -0.25 - 1)
    d_pl = 2 * np.pi * (1 / (1 - ALPHA_M) - 1)
    d_ex = delta_phi_exacto(ALPHA_M, E_M)
    d_T = 24 * np.pi**3 * A_M**2 / ((T_M_DIAS * 86400) ** 2 * C**2 * (1 - E_M**2))
    log(f"Delta phi (1er orden, 6πGM/(c² p)) = {d1:.10e} rad = {d1*ARCSEC:.6f} arcsec/orbita")
    log(f"Delta phi (exacto, integral elíptica) = {d_ex:.10e} rad = {d_ex*ARCSEC:.6f} arcsec/orbita")
    log(f"Delta phi (P-L 2π/(1-α)-2π)           = {d_pl:.10e} rad")
    log(f"Delta phi (lineal órbita circular)     = {d_cir:.10e} rad")
    log(f"Delta phi (24π³a²/(T²c²(1-e²)))       = {d_T:.10e} rad  (T dado)")
    log(f"Por siglo, 1er orden, N=415.20: {d1*N_SIGLO*ARCSEC:.4f} arcsec ; exacto: {d_ex*N_SIGLO*ARCSEC:.4f} ; con fórmula T: {d_T*N_SIGLO*ARCSEC:.4f}")
    # integración numérica de N=415 órbitas
    Nint = 415
    sol, peri = integrar(ALPHA_M, E_M, 2 * np.pi * (Nint + 2), rtol=1e-13, atol=1e-16)
    peri = peri[:Nint]
    k = np.arange(1, len(peri) + 1)
    Phi = peri - 2 * np.pi * k                 # avance acumulado (rad)
    dnum = Phi[-1] / len(peri)
    log(f"Integración DOP853 (rtol=1e-13), {len(peri)} perihelios detectados:")
    log(f"   avance medio por órbita = {dnum:.10e} rad = {dnum*ARCSEC:.6f} arcsec ; error rel. vs exacto = {abs(dnum-d_ex)/d_ex:.2e}")
    log(f"   avance acumulado tras {len(peri)} órbitas = {Phi[-1]*ARCSEC:.6f} arcsec ; escalado a N=415.20: {dnum*N_SIGLO*ARCSEC:.5f} arcsec/siglo")
    # conservación de energía
    phs = np.linspace(0, 2 * np.pi * Nint, 200001)
    y = sol.sol(phs)
    E0 = energia(ALPHA_M, 1 + E_M, 0.0)
    drift = np.max(np.abs(energia(ALPHA_M, y[0], y[1]) - E0))
    log(f"   deriva máxima de la primera integral sobre {Nint} órbitas: {drift:.2e}")
    RES["mercurio"] = dict(alpha=ALPHA_M, dphi1=d1, dphi_exact=d_ex, dphi_num=dnum, dphi_T=d_T,
                           arcsec_orbita=d1 * ARCSEC, arcsec_siglo=d1 * N_SIGLO * ARCSEC,
                           arcsec_siglo_exacto=d_ex * N_SIGLO * ARCSEC, arcsec_siglo_num=dnum * N_SIGLO * ARCSEC,
                           p=P_M, GM=GM, T_kepler_dias=T_kepler / 86400, drift=drift)
    return k, Phi

def planetas():
    log("\n=== 3. TABLA DE PLANETAS (primer orden, T de Kepler) ===")
    out = {}
    for nom, (a, e) in PLANETAS.items():
        p = a * (1 - e**2)
        T = 2 * np.pi * np.sqrt(a**3 / GM) / 86400
        d = 6 * np.pi * GM / (C**2 * p)
        n = 36525 / T
        ex = delta_phi_exacto(3 * GM / (C**2 * p), e)
        out[nom] = dict(a=a, e=e, T=T, dphi=d, arcsec_orb=d * ARCSEC, arcsec_siglo=d * ARCSEC * n, n=n, exacto_siglo=ex * ARCSEC * n)
        log(f"{nom:9s} a={a/AU:.4f} UA e={e:.4f} T={T:8.2f} d  alpha={3*GM/(C**2*p):.3e}  "
            f"Dphi={d*ARCSEC:.5f}\"/orb  {d*ARCSEC*n:.3f}\"/siglo (exacto {ex*ARCSEC*n:.3f})")
    RES["planetas"] = out
    return out

# =============================================================================
# 3. VERIFICACIONES NUMÉRICAS DIVERSAS
# =============================================================================
def verif_frecuencia():
    log("\n=== 4. FRECUENCIA DE PEQUEÑAS OSCILACIONES ω=(1-4α)^{1/4} ===")
    for a_ in (0.01, 0.05, 0.1, 0.2):
        wm, _ = w_pm(a_)
        f = rhs(a_)
        ev = lambda t, y: y[1]; ev.direction = -1
        sol = solve_ivp(f, (0, 200), [wm + 1e-5, 0.0], method="DOP853", rtol=1e-13, atol=1e-16, events=ev)
        te = sol.t_events[0]
        Tr = np.mean(np.diff(te)) if len(te) > 2 else np.nan
        om_num, om_th = 2 * np.pi / Tr, (1 - 4 * a_) ** 0.25
        log(f"alpha={a_:5.2f}: omega_num={om_num:.9f}  omega_teor={om_th:.9f}  (1-alpha={1-a_:.4f})  dif={abs(om_num-om_th):.2e}")

def verif_pl():
    log("\n=== 5. SOLUCIÓN P-L vs NUMÉRICA ===")
    for a_ in (0.001, 0.01, 0.05):
        e = 0.3
        phi_max = 1.0 / a_
        sol, _ = integrar(a_, e, phi_max, perihelios=False)
        ph = np.linspace(0, phi_max, 40001)
        wn = sol.sol(ph)[0]
        errPL = np.max(np.abs(wn - w_PL(a_, e, ph)))
        errNA = np.max(np.abs(wn - w_naive(a_, e, ph)))
        log(f"alpha={a_:6.3f}, φ∈[0,1/α]: error máx P-L = {errPL:.3e} (≈{errPL/a_:.3f}·α) ; error máx desarrollo ingenuo = {errNA:.3e}")
    # orden de error del P-L en ventana fija
    al = np.array([0.002, 0.004, 0.008, 0.016, 0.032])
    errs = []
    for a_ in al:
        sol, _ = integrar(a_, 0.3, 10 * np.pi, perihelios=False)
        ph = np.linspace(0, 10 * np.pi, 20001)
        errs.append(np.max(np.abs(sol.sol(ph)[0] - w_PL(a_, 0.3, ph))))
    slope = np.polyfit(np.log(al), np.log(errs), 1)[0]
    log(f"Pendiente log-log del error P-L en φ∈[0,10π] frente a α: {slope:.3f}  (esperado 2)")

def verif_rk4():
    log("\n=== 6. CONVERGENCIA RK4 ===")
    a_, e, phi_end = 0.05, 0.3, 10 * np.pi
    sol, _ = integrar(a_, e, phi_end, rtol=1e-13, atol=1e-16, perihelios=False)
    ref = sol.sol(phi_end)
    ns = np.array([100, 200, 400, 800, 1600, 3200])
    errs = []
    for n in ns:
        w, v = rk4(a_, (1 + e, 0.0), phi_end, int(n))
        errs.append(max(abs(w - ref[0]), abs(v - ref[1])))
    hs = phi_end / ns
    ords = [np.log(errs[i] / errs[i + 1]) / np.log(2) for i in range(len(ns) - 1)]
    log("   n      h          error        orden observado")
    for i, n in enumerate(ns):
        log(f"  {n:5d}  {hs[i]:.5f}  {errs[i]:.3e}   " + (f"{ords[i]:.2f}" if i < len(ords) else "-"))
    RES["rk4"] = dict(h=hs.tolist(), err=errs, orden=ords)
    return hs, np.array(errs)

def verif_existencia():
    log("\n=== 7. EXISTENCIA/UNICIDAD ===")
    # Picard
    a_, e = 0.1, 0.5
    w0 = 1 + e
    box_a, b = 1.0, 0.5
    ws = np.linspace(w0 - b, w0 + b, 20001)
    M = max(b, np.max(np.abs(-ws + 1 + a_ * ws**2)))
    Lc = max(1.0, np.max(np.abs(-1 + 2 * a_ * ws)))
    h = min(box_a, b / M)
    log(f"Caja R: |φ|<=a={box_a}, ||y-y0||_inf<=b={b} (α={a_}, e={e}):  M={M:.5f}, L={Lc:.5f}, h=min(a,b/M)={h:.5f}")
    npts = 6001
    phi = np.linspace(0, h, npts)
    ref = solve_ivp(rhs(a_), (0, h), [w0, 0.0], t_eval=phi, rtol=1e-13, atol=1e-15, method="DOP853").y
    y0 = np.array([w0, 0.0])
    Y = np.tile(y0[:, None], (1, npts))
    errs, bounds = [], []
    nit = 12
    from math import factorial
    for n in range(nit + 1):
        errs.append(np.max(np.abs(Y - ref)))
        bounds.append(M / Lc * (Lc * h) ** (n + 1) / factorial(n + 1))
        F = np.vstack([Y[1], -Y[0] + 1 + a_ * Y[0] ** 2])
        Y = y0[:, None] + cumulative_simpson(F, x=phi, axis=1, initial=0)
    for n in range(0, nit + 1, 2):
        log(f"   iterado n={n:2d}: ||y_n - y||_inf = {errs[n]:.3e}   cota (M/L)(Lh)^(n+1)/(n+1)! = {bounds[n]:.3e}")
    RES["picard"] = dict(M=M, L=Lc, h=h, err=errs, bound=bounds)
    # Gronwall
    a_, e, d0 = 0.2, 0.3, 1e-6
    phi_max = 40.0
    ph = np.linspace(0, phi_max, 4001)
    s1 = solve_ivp(rhs(a_), (0, phi_max), [1 + e, 0], t_eval=ph, rtol=1e-13, atol=1e-15, method="DOP853").y
    s2 = solve_ivp(rhs(a_), (0, phi_max), [1 + e + d0, 0], t_eval=ph, rtol=1e-13, atol=1e-15, method="DOP853").y
    diff = np.max(np.abs(s1 - s2), axis=0)
    wmax = np.max(s1[0]) + d0
    Lg = max(1.0, abs(-1 + 2 * a_ * wmax), abs(-1 + 2 * a_ * np.min(s1[0])))
    gron = d0 * np.exp(Lg * ph)
    log(f"Gronwall: L={Lg:.4f}; max(diff/cota) en [0,{phi_max}] = {np.max(diff[1:]/gron[1:]):.3e} (<=1 verifica la cota)")
    RES["gronwall"] = dict(L=Lg)
    return errs, bounds, ph, diff, gron, d0

def region_global(alpha, e):
    """Criterio analítico de existencia global (órbita acotada) para condición inicial w=1+e, w'=0."""
    if alpha <= 0: return True
    if alpha >= 0.25: return False
    wm, wp = w_pm(alpha)
    wL = 3 / (2 * alpha) - 2 * wp
    return (wL < 1 + e < wp)

def verif_mapa():
    log("\n=== 8. VERIFICACIÓN NUMÉRICA DEL CRITERIO DE EXISTENCIA GLOBAL ===")
    als = np.linspace(0.02, 0.29, 28)
    es = np.linspace(0.0, 4.0, 33)
    good = bad = skipped = 0
    pts = []
    for a_ in als:
        for e in es:
            if a_ < 0.25:
                wm, wp = w_pm(a_); wL = 3 / (2 * a_) - 2 * wp
                wp0 = 1 + e
                if abs(wp0 - wp) / wp < 0.04 or abs(wp0 - wL) < 0.04:
                    skipped += 1; continue
            theo = region_global(a_, e)
            f = rhs(a_)
            ev = lambda t, y: y[0] - 1e3; ev.terminal = True; ev.direction = 1
            sol = solve_ivp(f, (0, 400), [1 + e, 0.0], method="DOP853", rtol=1e-9, atol=1e-12, events=ev)
            blow = len(sol.t_events[0]) > 0
            ok = (not blow) == theo
            good += ok; bad += (not ok)
            pts.append((a_, e, theo, blow))
    log(f"Puntos comparados: {good+bad}  (omitidos por estar a <4% de la frontera: {skipped}); coincidencias: {good}; discrepancias: {bad}")
    RES["mapa"] = dict(comparados=good + bad, coinciden=good, discrepan=bad)
    # alpha_* donde w_L = 1
    from scipy.optimize import brentq
    f_ = lambda a_: 3 / (2 * a_) - 2 * w_pm(a_)[1] - 1
    a_star = brentq(f_, 0.2, 0.2499)
    log(f"α* tal que w_L(α*)=1:  α* = {a_star:.5f}")
    RES["alpha_star"] = a_star
    return pts, a_star

# =============================================================================
# 4. FIGURAS
# =============================================================================
def polar(alpha, sol, phi):
    w = sol.sol(phi)[0]
    return np.cos(phi) / w, np.sin(phi) / w

def fig01_esquema():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.5))
    e = 0.55; p = 1.0
    th = np.linspace(0, 2 * np.pi, 800); r = p / (1 + e * np.cos(th))
    ax1.plot(r * np.cos(th), r * np.sin(th), color=NAVY, lw=1.8)
    ax1.plot(0, 0, "o", color=ORANGE, ms=11, zorder=5); ax1.text(0.04, -0.17, "Sol (foco)", fontsize=9)
    rp, ra = p / (1 + e), p / (1 - e); a = (rp + ra) / 2
    ax1.plot([rp, -ra], [0, 0], "o", color=RED, ms=5)
    ax1.annotate("perihelio", (rp, 0), (rp + 0.02, 0.28), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax1.annotate("afelio", (-ra, 0), (-ra + 0.1, 0.35), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax1.plot([0, 0], [0, p], "--", color=GREEN, lw=1.2); ax1.text(-0.04, 0.55, "$p=a(1-e^2)$", color=GREEN, fontsize=9, ha="right")
    ax1.plot(-a * e, 0, "x", color=GREY); ax1.text(-a * e - 0.08, -0.17, "centro", fontsize=8, color=GREY)
    ph0 = np.deg2rad(62); r0 = p / (1 + e * np.cos(ph0))
    ax1.plot([0, r0 * np.cos(ph0)], [0, r0 * np.sin(ph0)], color=PURPLE, lw=1.4); ax1.plot(r0 * np.cos(ph0), r0 * np.sin(ph0), "o", color=PURPLE)
    ax1.text(0.5 * r0 * np.cos(ph0) - 0.12, 0.5 * r0 * np.sin(ph0) + 0.03, "$r$", color=PURPLE)
    ar = np.linspace(0, ph0, 40); ax1.plot(0.3 * np.cos(ar), 0.3 * np.sin(ar), color=PURPLE); ax1.text(0.33, 0.1, r"$\varphi$", color=PURPLE)
    ax1.plot([-ra, rp], [-1.42, -1.42], color=GREY, lw=1, marker="|"); ax1.text(-0.8, -1.55, "$2a$", color=GREY)
    ax1.set_aspect("equal"); ax1.set_xlim(-2.5, 1.0); ax1.set_ylim(-1.7, 1.45)
    ax1.set_title(r"(a) Elipse: $r=p/(1+e\cos\varphi)$  ($e=0.55$, ilustrativo)")
    ax1.set_xlabel("$x/p$"); ax1.set_ylabel("$y/p$")
    # roseta exagerada
    al, e2 = 0.05, 0.55
    sol, peri = integrar(al, e2, 2 * np.pi * 6)
    phi = np.linspace(0, peri[4], 6000); x, y = polar(al, sol, phi)
    ax2.plot(x, y, color=NAVY, lw=0.9)
    ax2.plot(0, 0, "o", color=ORANGE, ms=10, zorder=5)
    tp = np.concatenate([[0], peri[:5]])
    for i, t in enumerate(tp[:5]):
        w = sol.sol(t)[0]; xp, yp = np.cos(t) / w, np.sin(t) / w
        ax2.plot([0, 1.05 * xp * 1.0], [0, 1.05 * yp], "--", color=RED, lw=0.9)
        ax2.plot(xp, yp, "o", color=RED, ms=4)
    t1 = peri[0]; ang = np.mod(t1, 2 * np.pi)
    arc = np.linspace(0, ang, 40); ax2.plot(0.45 * np.cos(arc), 0.45 * np.sin(arc), color=GREEN, lw=1.6)
    ax2.text(0.75, 0.07, r"$\Delta\varphi$", color=GREEN, fontsize=12, bbox=dict(fc="white", ec="none", pad=1.5))
    ax2.set_aspect("equal"); ax2.set_title(r"(b) Roseta: el perihelio avanza $\Delta\varphi$ en cada vuelta ($\varepsilon=0.05$, exagerado)")
    ax2.set_xlabel("$x/p$"); ax2.set_ylabel("$y/p$")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig01_esquema.png"); plt.close(fig)

def fig02_orbitas():
    casos = [(0.0, 0.20563, 12, "(a) Newton: $\\varepsilon=0$ (elipse cerrada)"),
             (0.02, 0.20563, 10, "(b) $\\varepsilon=0.02$, $e=0.206$"),
             (0.08, 0.5, 7, "(c) $\\varepsilon=0.08$, $e=0.5$")]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.3), constrained_layout=True)
    for ax, (al, e, norb, tit) in zip(axs, casos):
        sol, peri = integrar(al, e, 2 * np.pi * (norb + 2) / max(1e-9, (1 - al)))
        tmax = (peri[norb - 1] if len(peri) >= norb else 2 * np.pi * norb)
        phi = np.linspace(0, tmax, 12000); x, y = polar(al, sol, phi)
        sc = ax.scatter(x, y, c=phi / (2 * np.pi), s=0.7, cmap="viridis")
        ax.plot(0, 0, "o", color=ORANGE, ms=8, zorder=5)
        for t in np.concatenate([[0], peri[:norb - 1]]):
            w = sol.sol(t)[0]; ax.plot(np.cos(t) / w, np.sin(t) / w, ".", color=RED, ms=6, zorder=6)
        ax.set_aspect("equal"); ax.set_title(tit); ax.set_xlabel("$x/p$")
    axs[0].set_ylabel("$y/p$")
    cb = fig.colorbar(sc, ax=axs, shrink=0.8, pad=0.01); cb.set_label("número de vueltas $\\varphi/2\\pi$")
    axs[0].plot([], [], ".", color=RED, label="perihelios"); axs[0].legend(loc="lower left", fontsize=8)
    fig.savefig(f"{OUT}/fig02_orbitas.png"); plt.close(fig)

def fig03_perturbativa():
    al, e = 0.02, 0.3
    phi_max = 1 / al
    sol, _ = integrar(al, e, phi_max, perihelios=False)
    ph = np.linspace(0, phi_max, 40001); wn = sol.sol(ph)[0]
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.9))
    ax = axs[0]; m = ph < 14 * np.pi
    ax.plot(ph[m] / np.pi, wn[m], color=NAVY, lw=2, label="numérica (DOP853)")
    ax.plot(ph[m] / np.pi, w_PL(al, e, ph[m]), "--", color=GREEN, lw=1.6, label="Poincaré–Lindstedt")
    ax.plot(ph[m] / np.pi, w_naive(al, e, ph[m]), ":", color=RED, lw=1.8, label="desarrollo regular (secular)")
    ax.set_ylim(0.6, 1.85); ax.set_xlabel(r"$\varphi/\pi$"); ax.set_ylabel(r"$w=p/r$"); ax.set_title(r"(a) $\varepsilon=0.02$, $e=0.3$"); ax.legend(fontsize=8, loc="upper left")
    ax = axs[1]
    ax.semilogy(ph / np.pi, np.abs(wn - w_PL(al, e, ph)) + 1e-18, color=GREEN, label="P–L")
    ax.semilogy(ph / np.pi, np.abs(wn - w_naive(al, e, ph)) + 1e-18, color=RED, label="regular")
    ax.set_ylim(1e-8, 1); ax.set_xlabel(r"$\varphi/\pi$"); ax.set_ylabel("error absoluto"); ax.set_title(r"(b) Error en $0\leq\varphi\leq 1/\varepsilon$"); ax.legend(fontsize=8)
    ax = axs[2]
    alphas = np.logspace(-3.3, -1.3, 8); eP, eN = [], []
    for a_ in alphas:
        s, _ = integrar(a_, e, 1 / a_, perihelios=False); p_ = np.linspace(0, 1 / a_, 20001); w_ = s.sol(p_)[0]
        eP.append(np.max(np.abs(w_ - w_PL(a_, e, p_)))); eN.append(np.max(np.abs(w_ - w_naive(a_, e, p_))))
    ax.loglog(alphas, eP, "o-", color=GREEN, label="P–L"); ax.loglog(alphas, eN, "s-", color=RED, label="regular")
    ax.loglog(alphas, 1.2 * alphas, "k--", lw=0.8, label=r"$\propto\varepsilon$")
    ax.set_xlabel(r"$\varepsilon$"); ax.set_ylabel("error máximo"); ax.set_title(r"(c) Error máx. en $[0,1/\varepsilon]$"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig03_perturbativa.png"); plt.close(fig)

def fig04_fase():
    al = 0.1
    wm, wp = w_pm(al); V = lambda w: w**2 - 2 * w - (2 * al / 3) * w**3
    Vs = V(wp)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))
    w = np.linspace(-3.5, 12, 1500)
    ax1.plot(w, V(w), color=NAVY, lw=2)
    ax1.axhline(Vs, color=RED, ls="--", lw=1); ax1.text(-3.3, Vs + 0.7, r"$V(w_+)$: energía de la separatriz", color=RED, fontsize=8.5)
    for e_, c_ in ((0.2, GREEN), (1.0, ORANGE), (5.0, PURPLE)):
        ax1.plot([1 + e_], [V(1 + e_)], "o", color=c_, label=f"$w(0)=1+e$, $e={e_}$")
        ax1.axhline(V(1 + e_), color=c_, lw=0.7, ls=":")
    ax1.plot([wm], [V(wm)], "o", color="k"); ax1.text(wm - 0.1, V(wm) - 2.4, r"$w_-$ (centro)", fontsize=8.5)
    ax1.plot([wp], [Vs], "o", color=RED); ax1.text(wp + 0.3, Vs - 1.5, r"$w_+$ (silla)", color=RED, fontsize=8.5)
    ax1.set_ylim(-4, 24); ax1.set_xlim(-3.5, 12); ax1.legend(loc="upper center", fontsize=8)
    ax1.set_xlabel(r"$w=p/r$"); ax1.set_ylabel(r"$V(w)=w^2-2w-\frac{2\varepsilon}{3}w^3$")
    ax1.set_title(r"(a) Potencial efectivo ($\varepsilon=0.1$): pozo y barrera")
    # retrato de fase
    W, Vv = np.meshgrid(np.linspace(-3, 12, 700), np.linspace(-6, 6, 600))
    En = energia(al, W, Vv)
    lev = np.sort(np.concatenate([np.linspace(V(wm) + 0.4, Vs - 0.4, 7), [Vs], np.linspace(Vs + 4, Vs + 40, 4)]))
    ax2.contour(W, Vv, En, levels=lev[lev != Vs], colors=NAVY, linewidths=0.6)
    ax2.contour(W, Vv, En, levels=[Vs], colors=RED, linewidths=1.8)
    ax2.axvline(0, color=GREY, lw=1, ls="--"); ax2.fill_betweenx([-6, 6], -3, 0, color=GREY, alpha=0.18); ax2.text(-2.7, 4.8, "$w<0$\n(no físico)", fontsize=8)
    ax2.plot([wm], [0], "o", color="k"); ax2.plot([wp], [0], "o", color=RED)
    ax2.text(wm + 0.25, 0.55, "centro", fontsize=8.5); ax2.text(wp + 0.3, 0.7, "silla", color=RED, fontsize=8.5)
    ax2.text(3.6, -0.9, "región acotada:\nrosetas", fontsize=8.5, color=NAVY, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax2.text(5.4, 4.7, "órbitas que\ncaen (blow-up)", color=GREY, fontsize=8.5, ha="center")
    ax2.set_xlabel(r"$w$"); ax2.set_ylabel(r"$w'=dw/d\varphi$"); ax2.set_xlim(-3, 12); ax2.set_ylim(-6, 6)
    ax2.set_title(r"(b) Retrato de fase ($\varepsilon=0.1$); curva roja = separatriz")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig04_fase.png"); plt.close(fig)

def fig05_existencia(pts, a_star):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw=dict(width_ratios=[1.12, 1]))
    al_g = np.linspace(0.001, 0.33, 330); e_g = np.linspace(0, 4, 400)
    Z = np.array([[1 if region_global(a_, e) else 0 for a_ in al_g] for e in e_g])
    ax1.contourf(al_g, e_g, Z, levels=[-0.5, 0.5, 1.5], colors=["#f5c6c0", "#cfe8d5"])
    ax1.contour(al_g, e_g, Z, levels=[0.5], colors="k", linewidths=1.3)
    for a_, e, theo, blow in pts:
        ax1.plot(a_, e, "o" if (not blow) else "x", ms=3.2, color=GREEN if (not blow) else RED, alpha=0.9)
    ax1.axvline(0.25, color="k", ls=":", lw=1); ax1.text(0.2535, 3.45, r"$\varepsilon=\frac{1}{4}$" "\n(ISCO)", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax1.text(0.035, 2.0, "solución global\n(órbita acotada: roseta)", fontsize=9.5, color="#1c6b3a", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax1.text(0.262, 0.4, "caída\n(blow-up)", fontsize=9.5, color="#922b21", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax1.text(0.172, 3.0, "caída:\napoastro\ndemasiado\ncerca", fontsize=8.5, color="#922b21", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax1.annotate("", xy=(0.0, 0.2056), xytext=(0.03, 0.2056), arrowprops=dict(arrowstyle="->", color=NAVY))
    ax1.text(0.032, 0.28, "Mercurio ($\\varepsilon\\approx 8\\times10^{-8}$)", fontsize=8, color=NAVY, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax1.set_xlabel(r"$\varepsilon=3GM/(c^2p)$"); ax1.set_ylabel(r"$e$  (condición inicial $w(0)=1+e$, $w'(0)=0$)")
    ax1.set_ylim(0, 4); ax1.set_xlim(0, 0.33)
    ax1.set_title("(a) Mapa de existencia global; puntos = integración numérica")
    # ejemplos
    ax = ax2
    ejemplos = [(0.2, 0.3, 4, GREEN, r"$\varepsilon=0.20,\ e=0.3$: acotada", False),
                (0.24, 0.1, None, ORANGE, r"$\varepsilon=0.24,\ e=0.1$: cae", True),
                (0.30, 0.2, None, RED, r"$\varepsilon=0.30,\ e=0.2$: cae", True)]
    for al, e, norb, col, lab, plunge in ejemplos:
        if not plunge:
            sol, peri = integrar(al, e, 60)
            phi = np.linspace(0, peri[norb - 1], 8000)
        else:
            wh = 3 / (2 * al)
            f = rhs(al); ev = lambda t, y: y[0] - wh; ev.terminal = True; ev.direction = 1
            sol = solve_ivp(f, (0, 60), [1 + e, 0.0], events=ev, dense_output=True, rtol=1e-11, atol=1e-13, method="DOP853")
            phi = np.linspace(0, sol.t[-1], 4000)
        x, y = polar(al, sol, phi); ax.plot(x, y, color=col, lw=1.4, label=lab)
        ax.plot(x[0], y[0], "o", color=col, ms=4)
        if plunge:
            xx, yy = polar(al, sol, np.linspace(0, sol.t[-1], 2)); ax.plot(xx[-1], yy[-1], "*", color=col, ms=9)
    ax.plot(0, 0, "o", color="k", ms=4)
    ax.set_aspect("equal"); ax.legend(fontsize=8, loc="upper right"); ax.set_xlabel("$x/p$"); ax.set_ylabel("$y/p$")
    ax.set_title(r"(b) Tres destinos ($\star$ = llega a $r=r_s$)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig05_existencia.png"); plt.close(fig)

def fig06_acumulada(k, Phi):
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    ax.plot(k, Phi * ARCSEC, color=NAVY, lw=2.2, label="integración numérica (DOP853)")
    ax.plot(k, 2 * np.pi * ALPHA_M * k * ARCSEC, "--", color=ORANGE, lw=1.4, label=r"teoría: $k\,6\pi GM/(c^2p)$")
    ax.plot([415.20], [2 * np.pi * ALPHA_M * 415.20 * ARCSEC], "*", color=RED, ms=14, zorder=6)
    ax.annotate("≈ 42.98″ en 415.20 órbitas\n(1 siglo)", (415.2, 42.98), (215, 7), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.set_xlabel("órbitas completadas, $k$"); ax.set_ylabel("avance acumulado del perihelio [″]")
    ax.set_title("Mercurio: avance relativista acumulado del perihelio"); ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig06_acumulada.png"); plt.close(fig)

def fig07_dependencias(pl):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    es = np.linspace(0, 0.95, 200)
    T_s = 2 * np.pi * np.sqrt(A_M**3 / GM) / 86400; n_s = 36525 / T_s
    curva = 6 * np.pi * GM / (C**2 * A_M * (1 - es**2)) * ARCSEC * n_s
    ax1.plot(es, curva, color=NAVY, lw=2, label=r"$\propto 1/(1-e^2)$")
    ee = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9]
    ex = [delta_phi_exacto(3 * GM / (C**2 * A_M * (1 - e**2)), e) * ARCSEC * n_s for e in ee]
    ax1.plot(ee, ex, "o", color=RED, label="solución exacta (elíptica)")
    sn = []
    for e in (0.0, 0.4, 0.8):
        a_ = 3 * GM / (C**2 * A_M * (1 - e**2)); s, pe = integrar(a_, e, 2 * np.pi * 12, rtol=1e-13, atol=1e-16)
        sn.append((e, ((pe[9] - pe[0]) / 9 - 2 * np.pi) * ARCSEC * n_s))
    ax1.plot([s[0] for s in sn], [s[1] for s in sn], "s", mfc="none", color=GREEN, ms=9, label="integración numérica")
    ax1.axvline(E_M, color=GREY, ls=":"); ax1.text(E_M + 0.01, 150, "Mercurio\n($e=0.2056$)", fontsize=8.5, color=GREY)
    ax1.set_xlabel("excentricidad $e$"); ax1.set_ylabel("avance por siglo [″]  (a y T de Mercurio)"); ax1.legend(fontsize=8.5)
    ax1.set_title("(a) Dependencia de la excentricidad")
    a_ax = np.logspace(10.2, 11.7, 100)
    Ts = 2 * np.pi * np.sqrt(a_ax**3 / GM) / 86400
    ax2.loglog(a_ax / AU, 6 * np.pi * GM / (C**2 * a_ax) * ARCSEC * 36525 / Ts, color=NAVY, lw=2, label=r"$\propto a^{-5/2}$ (con $e\to$ factor $(1-e^2)$ eliminado)")
    for nom, d in pl.items():
        ax2.plot(d["a"] / AU, d["arcsec_siglo"] * (1 - d["e"]**2), "o", color=RED)
        off = {"Tierra": (-34, 6), "Ícaro": (8, -12)}.get(nom, (7, 5))
        ax2.annotate(nom, (d["a"] / AU, d["arcsec_siglo"] * (1 - d["e"]**2)), off, textcoords="offset points", fontsize=8.5)
    ax2.set_xlabel("semieje mayor $a$ [UA]"); ax2.set_ylabel(r"avance por siglo $\times(1-e^2)$ [″]")
    ax2.set_title("(b) Dependencia de $a$: planetas del sistema solar"); ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig07_dependencias.png"); plt.close(fig)

def fig08_verificacion(hs, errs):
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 3.9))
    ax = axs[0]
    alphas = np.logspace(-4, -1.3, 10)
    for e, col in ((0.0, GREEN), (0.2056, NAVY), (0.5, ORANGE)):
        ex = [delta_phi_exacto(a_, max(e, 1e-9)) for a_ in alphas]
        ax.loglog(alphas, np.array(ex) / (2 * np.pi * alphas) - 1 if False else np.abs(np.array(ex) / (2 * np.pi * alphas) - 1), "o-", color=col, label=f"$e={e}$ (exacto)")
    ax.loglog(alphas, alphas, "k--", lw=0.9, label=r"$\propto\varepsilon$")
    ax.set_xlabel(r"$\varepsilon$"); ax.set_ylabel(r"$|\Delta\varphi_{\mathrm{exacto}}/(2\pi\varepsilon)-1|$"); ax.legend(fontsize=8)
    ax.set_title("(a) Error relativo de la fórmula de primer orden")
    ax = axs[1]
    al_n = np.array([1e-4, 1e-3, 1e-2, 5e-2]); rel = []
    for a_ in al_n:
        s, pe = integrar(a_, 0.3, 2 * np.pi * 8 / (1 - a_), rtol=1e-13, atol=1e-16)
        n = 5; num = (pe[n - 1] - 2 * np.pi * n) / n
        rel.append(abs(num - delta_phi_exacto(a_, 0.3)) / delta_phi_exacto(a_, 0.3))
    ax.loglog(al_n, rel, "s-", color=PURPLE)
    ax.set_xlabel(r"$\varepsilon$"); ax.set_ylabel("|numérico − exacto| / exacto")
    ax.set_title("(b) Integración numérica vs. integral elíptica")
    ax = axs[2]
    ax.loglog(hs, errs, "o-", color=NAVY, label="RK4 (error medido)")
    ax.loglog(hs, errs[0] * (hs / hs[0]) ** 4, "k--", lw=0.9, label=r"$\propto h^4$")
    ax.set_xlabel("paso $h$ [rad]"); ax.set_ylabel("error en $\\varphi=10\\pi$"); ax.legend(fontsize=8)
    ax.set_title("(c) Orden de convergencia de RK4")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig08_verificacion.png"); plt.close(fig)

def fig09_picard(errs, bounds, ph, diff, gron, d0):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    n = np.arange(len(errs))
    ax1.semilogy(n, np.maximum(errs, 1e-16), "o-", color=NAVY, label=r"$\|y_n-y\|_\infty$ medido")
    ax1.semilogy(n, bounds, "s--", color=RED, label=r"cota $\frac{K}{\Lambda}\frac{(\Lambda h)^{n+1}}{(n+1)!}$")
    ax1.set_xlabel("iteración de Picard $n$"); ax1.set_ylabel("error en $[0,h]$"); ax1.legend(fontsize=9)
    ax1.set_title("(a) Convergencia de las iteraciones de Picard")
    ax2.semilogy(ph, np.maximum(diff, 1e-18), color=NAVY, label=r"$\|y_1(\varphi)-y_2(\varphi)\|_\infty$")
    ax2.semilogy(ph, gron, "--", color=RED, label=r"cota de Gronwall $\delta_0e^{\Lambda\varphi}$")
    ax2.set_xlabel(r"$\varphi$ [rad]"); ax2.set_ylabel("distancia entre soluciones"); ax2.legend(fontsize=9)
    ax2.set_title(r"(b) Dependencia continua ($\varepsilon=0.2$, $\delta_0=10^{-6}$)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig09_picard_gronwall.png"); plt.close(fig)

def fig11_maximos():
    al, e = 0.06, 0.4
    sol, peri = integrar(al, e, 2 * np.pi * 6)
    ph = np.linspace(0, 2 * np.pi * 5, 6000); w = sol.sol(ph)[0]
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    ax.plot(ph / np.pi, 1 + e * np.cos(ph), ":", color=GREY, lw=1.8, label=r"Newton: $w=1+e\cos\varphi$ (máximos en $2\pi k$)")
    ax.plot(ph / np.pi, w, color=NAVY, lw=2, label=r"relativista ($\varepsilon=0.06$)")
    for k in range(1, 6): ax.axvline(2 * k, color=GREY, ls="--", lw=0.7)
    tp = np.concatenate([[0], peri[:4]])
    ax.plot(tp / np.pi, sol.sol(tp)[0], "o", color=RED, ms=7, label="perihelios (máximos de $w$)", zorder=5)
    for k in (1, 2, 3):
        ax.annotate("", xy=(peri[k - 1] / np.pi, 1 + e + 0.05), xytext=(2 * k, 1 + e + 0.05), arrowprops=dict(arrowstyle="<->", color=GREEN))
        ax.text((peri[k - 1] / np.pi + 2 * k) / 2, 1 + e + 0.09, rf"$\Delta\varphi_{k}$", color=GREEN, ha="center", fontsize=9)
    ax.set_ylim(0.45, 1.75); ax.set_xlabel(r"$\varphi/\pi$   (las líneas discontinuas marcan $\varphi=2\pi k$)"); ax.set_ylabel(r"$w=p/r$")
    ax.set_title("Los máximos de $w$ (perihelios) se desplazan en cada ciclo angular de $2\\pi$"); ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig11_maximos.png"); plt.close(fig)

def fig10_contribuciones():
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    ax.bar([0], [532.3035], color=GREY, width=0.5, label="perturbaciones planetarias (Newton)")
    ax.bar([0], [42.9799], bottom=[532.3035], color=RED, width=0.5, label="Relatividad General (43.0″)")
    ax.bar([0], [0.0266], bottom=[532.3035 + 42.9799], color=GREEN, width=0.5)
    ax.bar([1], [574.10], color=NAVY, width=0.5, yerr=0.65, capsize=6, error_kw=dict(ecolor="k"))
    ax.text(0, 585, "575.31″", ha="center", fontsize=9); ax.text(1, 585, "574.10 ± 0.65″", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicción\n(modelo completo)", "Observación\n(Clemence)"])
    ax.set_ylim(0, 700); ax.set_ylabel("avance del perihelio [″/siglo]")
    ax.set_title("Avance de Mercurio respecto al marco inercial", fontsize=10); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, framealpha=1)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig10_contribuciones.png"); plt.close(fig)

# =============================================================================
if __name__ == "__main__":
    verificaciones_simbolicas()
    k, Phi = mercurio()
    pl = planetas()
    verif_frecuencia()
    verif_pl()
    hs, errs = verif_rk4()
    perr, pb, ph, diff, gron, d0 = verif_existencia()
    pts, a_star = verif_mapa()
    log("\n=== 9. CASOS (α, e) : Δφ exacto, 1er orden, lineal ===")
    casos = [(0.0, 0.20563), (ALPHA_M, 0.20563), (0.01, 0.20563), (0.05, 0.5), (0.1, 0.3), (0.2, 0.05)]
    tab = []
    for a_, e in casos:
        ex = delta_phi_exacto(a_, e) if a_ > 0 else 0.0
        d1 = 2 * np.pi * a_
        dl = 2 * np.pi * ((1 - 4 * a_) ** -0.25 - 1) if a_ < 0.25 else float("nan")
        tab.append(dict(alpha=a_, e=e, exacto=ex, primer=d1, lineal=dl))
        log(f"alpha={a_:.3e} e={e:.4f}:  exacto={ex:.6e} rad ({np.degrees(ex):.4f}°)  1er orden={d1:.6e}  lineal(e→0)={dl:.6e}")
    RES["casos"] = tab
    for f_, args in ((fig01_esquema, ()), (fig02_orbitas, ()), (fig03_perturbativa, ()), (fig04_fase, ()),
                     (fig05_existencia, (pts, a_star)), (fig06_acumulada, (k, Phi)), (fig07_dependencias, (pl,)),
                     (fig08_verificacion, (hs, errs)), (fig09_picard, (perr, pb, ph, diff, gron, d0)), (fig10_contribuciones, ()), (fig11_maximos, ())):
        f_(*args); log("figura generada:", f_.__name__)
    with open("resultados.json", "w", encoding="utf-8") as fh: json.dump(RES, fh, indent=2, default=float)
    with open("verificacion.txt", "w", encoding="utf-8") as fh: fh.write("\n".join(LOG))
