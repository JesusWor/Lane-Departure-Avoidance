"""Carril con CURVAS + extrapolacion + triple validacion (marcas / vehiculos de adelante / borde de calle).

No modifica perception.py ni clip_vision.py (solo reutiliza clean_mask y road_model).  Mismo protocolo hacia el
automata C++: el dict `lane` conserva sus campos y ahora `curvature_1pm` es REAL (antes siempre 0), asi que el
feedforward de curvatura del C++ (--ff) por fin tiene algo que alimentar.

Idea (equivalente a lo del notebook de Coursera, pero en el PISO y con curvas):
  notebook:  Canny -> HoughLinesP -> fusionar lineas por pendiente/intercepto -> extrapolar -> quedarse con las mas cercanas
  aqui:      centros de raya por fila -> RANSAC de parabolas y = c0 + c1 x + c2 x^2 en metros (x adelante, y IZQUIERDA +)
             -> par de lineas mas cercano al auto (find_closest_lines) -> ajuste conjunto con forma compartida
             -> la parabola se EXTRAPOLA sola hacia adelante (hasta X_FAR) y hacia atras (X_NEAR).

Tres fuentes independientes de la geometria del carril  theta = (a0, a1, a2, w):
    centro del carril  y_c(x) = a0 + a1 x + a2 x^2     ;  fronteras  y_c(x) +- w/2
    M  marcas viales (mascara de lineas)               -> a0, a1, a2, w
    V  rastro de los autos de adelante (ego-compensado) -> a0, a1, a2   (sirve sin pintura)
    R  forma de la calle (asfalto)                      -> a1, a2       (y a0 solo con --road-center-fallback)
Se fusionan con un filtro de Kalman en el que:
    - cada fuente pasa una compuerta de consistencia (Mahalanobis) antes de actualizar;
    - el estado se propaga con el movimiento del auto (velocidad + giro) => puentea rayas discontinuas y tapados;
    - un cambio de carril se detecta (salto de ~w en a0 o cruce de la frontera) y se RE-REFERENCIA el estado en vez de
      descartarlo como "salto imposible": no hay que esperar a que el filtro converja.

Convenciones del proyecto: e_y = y_auto - y_centro = -a0 (>0: el auto esta a la IZQUIERDA del centro);
e_psi = -atan(a1);  curvatura > 0 = curva a la izquierda.
"""
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from clip_vision import clean_mask, road_model

X_NEAR, X_FAR, X_REF = 3.0, 48.0, 8.0          # m: rango util / extrapolacion maxima / distancia de comparacion
W_MIN, W_MAX, W_PRIOR = 2.3, 4.8, 3.5          # m: ancho de carril creible
KB_TAU, KB_VMIN, KB_PSI, KB_VLAT, KB_MAX = 8.0, 3.0, math.radians(4.0), 0.5, 0.02   # de-sesgo de curvatura (ver LaneEstimator._curv_out)
PSI_INIT_MAX = math.radians(20.0)              # rad: un estado nuevo con el carril girado mas que esto es un ajuste malo
CHI2 = {1: 10.8, 2: 13.8, 3: 16.3, 4: 18.5}    # compuerta Mahalanobis (~99.9 %) por numero de variables
FLOOR_STD = np.array([0.10, 0.012, 0.0008, 0.12])   # ruido minimo del modelo: el carril real no es una parabola exacta


# ------------------------------------------------------------------ geometria ----
def to_ground(u, v, cam):
    """Pixel -> piso plano (x adelante, y IZQUIERDA +).  Igual que clip_vision._ground."""
    x = cam.f * cam.height_m / np.maximum(v - cam.cy, 1e-6)
    return x, -(u - cam.cx) * x / cam.f


def to_pixel(x, y, cam):
    x = np.maximum(x, 1e-3)
    return cam.cx - cam.f * y / x, cam.cy + cam.f * cam.height_m / x


def _sig_marks(x):
    """Desviacion (m) de un punto de marca a x metros: el pixel vale mas metros mientras mas lejos."""
    return 0.07 + 0.012 * np.asarray(x, float)


def _tukey(r, c=3.0):
    u = np.clip(np.abs(r) / c, 0.0, 1.0)
    return (1.0 - u * u) ** 2


def fit_lane(x, y, sig, sgn, w_fixed, fit_w, prior=(0.25, 0.006)):
    """Minimos cuadrados ponderados + Tukey:  y = a0 + a1 x + a2 x^2 + sgn * w   (sgn = +-0.5 por frontera; 0 = centro).
    Siempre se ajusta la parabola completa, pero con un prior DEBIL sobre a1 y a2 (N(0, prior^2)): si los datos cubren poco
    rango, a2 queda sin determinar y la covarianza de a0/a1 lo refleja (en vez de sesgarlas con a2 = 0 y varianza chica).
    Devuelve (theta4, idx, cov, rms_norm, inliers) o None.  idx = parametros medidos (a0, a1, a2 [, w])."""
    x, y, sig, sgn = (np.asarray(a, float) for a in (x, y, sig, sgn))
    cols = [np.ones_like(x), x, x * x]
    yy = y.copy()
    if fit_w:
        cols.append(sgn)
    else:
        yy = yy - sgn * w_fixed
    A = np.stack(cols, 1)
    p = A.shape[1]
    if len(x) < p + 3:
        return None
    Pr = np.zeros((2, p)); Pr[0, 1] = 1.0; Pr[1, 2] = 1.0           # filas del prior (a1 ~ 0, a2 ~ 0)
    Wp = np.array([1.0 / prior[0] ** 2, 1.0 / prior[1] ** 2])
    base, rob = 1.0 / sig ** 2, np.ones_like(x)
    try:
        for _ in range(5):
            W = base * rob
            coef = np.linalg.solve((A.T * W) @ A + (Pr.T * Wp) @ Pr + 1e-9 * np.eye(p), (A.T * W) @ yy)
            rob = _tukey((yy - A @ coef) / sig)
        inl = rob > 0.05
        n_eff = int(inl.sum())
        if n_eff < p + 3:
            return None
        W = base * rob
        cov = np.linalg.inv((A.T * W) @ A + (Pr.T * Wp) @ Pr + 1e-9 * np.eye(p))
    except np.linalg.LinAlgError:
        return None
    r = (yy - A @ coef) / sig
    chi2 = float((r[inl] ** 2).sum())
    cov = cov * max(chi2 / (n_eff - p), 1.0)
    th = np.array([coef[0], coef[1], coef[2], w_fixed], float)
    idx = [0, 1, 2]
    if fit_w:
        th[3] = coef[3]
        idx.append(3)
    return th, idx, cov, math.sqrt(chi2 / n_eff), inl


# ------------------------------------------------------- fuente M: marcas ----
@dataclass
class Curve:
    c: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    x_lo: float
    x_hi: float

    def at(self, x):
        return self.c[0] + self.c[1] * x + self.c[2] * x * x


def run_centers(mask, v_lo, v_hi, step=2):
    """Centro de cada tramo continuo de pixeles por fila (1 punto por raya y por fila, sin importar el grosor)."""
    us, vs = [], []
    for v in range(v_lo, v_hi, step):
        row = mask[v]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], (row > 0).astype(np.int8), [0])))
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        us.extend((s + e - 1) / 2.0)
        vs.extend([v] * len(s))
    return np.asarray(us, float), np.asarray(vs, float)


def find_curves(x, y, rng, max_curves=4, iters=100, min_pts=25, min_span=3.0, max_c1=0.7, max_c2=0.02):
    """RANSAC secuencial de parabolas (equivale a Hough + 'merge_lane_lines' del notebook, pero admite curvas y rayas
    discontinuas: todos los tramos de una misma linea votan por la misma parabola)."""
    if len(x) > 500:                                   # basta con ~500 puntos; mas solo cuesta tiempo
        k = rng.choice(len(x), 500, replace=False)
        x, y = x[k], y[k]
    curves, left = [], np.ones(len(x), bool)
    for _ in range(max_curves):
        ii = np.flatnonzero(left)
        if len(ii) < min_pts:
            break
        xs, ys = x[ii], y[ii]
        tol = 0.12 + 0.015 * xs
        best_n, best_in = 0, None
        for _ in range(iters):
            s = rng.choice(len(ii), 3, replace=False)
            xx = xs[s]
            if np.ptp(xx) < 4.0:
                continue
            try:
                c = np.linalg.solve(np.vander(xx, 3, increasing=True), ys[s])
            except np.linalg.LinAlgError:
                continue
            if abs(c[1]) > max_c1 or abs(c[2]) > max_c2:
                continue
            inl = np.abs(ys - (c[0] + c[1] * xs + c[2] * xs * xs)) < tol
            n = int(inl.sum())
            if n > best_n:
                best_n, best_in = n, inl
        if best_in is None or best_n < min_pts:
            break
        xi, yi = xs[best_in], ys[best_in]
        fit = fit_lane(xi, yi, _sig_marks(xi), np.zeros_like(xi), 0.0, False, prior=(1.0, 0.05))
        if fit is None:
            left[ii[best_in]] = False
            continue
        th, _, _, _, inl2 = fit
        xi, yi = xi[inl2], yi[inl2]
        left[ii[best_in]] = False
        if len(xi) < min_pts or np.ptp(xi) < min_span:
            continue
        curves.append(Curve(th[:3].copy(), xi, yi, float(xi.min()), float(xi.max())))
    return curves


def select_lane(curves, pred, w_bar):
    """Equivalente a find_closest_lines: de todas las lineas, el par consecutivo con ancho creible que contiene al auto;
    si no hay par, la linea mas cercana (frontera unica).  Devuelve (mode, L, R)."""
    if not curves:
        return None
    ys = np.array([cv.at(X_REF) for cv in curves])           # para el ancho (a X_REF todas las lineas se ven bien)
    y0 = np.array([cv.c[0] for cv in curves])                # para "contiene al auto" (en x = 0, donde esta el auto)
    order = np.argsort(-ys)
    cs, ys, y0 = [curves[i] for i in order], ys[order], y0[order]
    tol = 0.08       # histeresis: el auto "encima" de una linea cuenta para los dos pares; gana el que sigue a la prediccion
    pc = None if pred is None else pred[0]
    best, best_cost = None, 1e9
    for i in range(len(cs) - 1):
        gap = ys[i] - ys[i + 1]
        if W_MIN * 0.9 <= gap <= W_MAX * 1.1 and y0[i + 1] <= tol and y0[i] >= -tol:
            cost = abs((y0[i] + y0[i + 1]) / 2 - (pc if pc is not None else 0.0))
            if cost < best_cost:
                best, best_cost = ("both", cs[i], cs[i + 1]), cost
    if best is not None:
        return best
    cand = [(abs(y), cv, y) for cv, y in zip(cs, ys) if abs(y) <= 0.85 * W_MAX]    # una linea a 5 m no es de mi carril
    if not cand:
        return None
    _, cv, y = min(cand, key=lambda t: t[0])
    if abs(y) < 0.25 and pred is not None:               # encima de la linea: decide con la prediccion
        wl, wr = pred[0] + w_bar / 2, pred[0] - w_bar / 2
        return ("left", cv, None) if abs(y - wl) <= abs(y - wr) else ("right", None, cv)
    return ("left", cv, None) if y > 0 else ("right", None, cv)


def marking_measurement(m0, cam, rng, pred, w_bar):
    """Fuente M.  pred = theta predicho (4,) o None.  Devuelve dict(src, th, idx, R, ...) o None."""
    us, vs = run_centers(m0, int(cam.cy + 15), m0.shape[0] - 40, 2)
    if len(us) < 40:
        return None
    x, y = to_ground(us, vs, cam)
    ok = (x >= X_NEAR) & (x <= 80.0)
    x, y = x[ok], y[ok]
    curves = find_curves(x, y, rng)
    sel = select_lane(curves, pred, w_bar)
    if sel is None:
        return None
    mode, L, R = sel
    xs, ys, sg = [], [], []
    for cv, s in ((L, 0.5), (R, -0.5)):
        if cv is not None:
            xs.append(cv.xs); ys.append(cv.ys); sg.append(np.full(len(cv.xs), s))
    xs, ys, sg = np.concatenate(xs), np.concatenate(ys), np.concatenate(sg)
    fit = fit_lane(xs, ys, _sig_marks(xs), sg, w_bar, mode == "both")
    if fit is None:
        return None
    th, idx, cov, rms, _ = fit
    if mode == "both" and not (W_MIN - 0.2 <= th[3] <= W_MAX + 0.2):
        return None
    if mode != "both":                                    # el ancho supuesto tambien es incierto: ensancha a0
        cov = cov.copy()
        cov[0, 0] += (0.25 * 0.5) ** 2
    return dict(src="M", th=th, idx=idx, R=_floor(cov, idx), mode=mode,
                x_lo=float(xs.min()), x_hi=float(xs.max()), n=len(xs), rms=rms)


def _floor(cov, idx):
    return cov + np.diag(FLOOR_STD[idx] ** 2)


# -------------------------------------------- fuente V: autos de adelante ----
class LeadTrails:
    """Rastro de cada auto que va ADELANTE en el mismo sentido, llevado al marco actual con la odometria del auto.
    Los autos que vienen de frente y los estacionados se ignoran para la forma del carril.  Un auto en el carril contiguo
    aporta con un desplazamiento de +-w (se asigna con el centro predicho)."""

    def __init__(self, max_age_s=3.0, min_pts=6, min_speed=1.0, lead_wander=0.30):
        self.tr, self.max_age, self.min_pts = {}, max_age_s, min_pts
        self.min_speed, self.wander = min_speed, lead_wander
        self.n_used = 0

    def update(self, objs, t, pose):
        X, Y, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        for o in objs:
            if not o.get("valid", True) or not (4.0 <= o["x_m"] <= 70.0):
                continue
            x, y = o["x_m"], o["y_m"]
            self.tr.setdefault(o["id"], []).append((t, X + x * c - y * s, Y + x * s + y * c))
        for k in list(self.tr):
            L = [p for p in self.tr[k] if t - p[0] <= self.max_age]
            if not L or t - L[-1][0] > 1.0:
                del self.tr[k]
            else:
                self.tr[k] = L

    def measure(self, t, pose, pred, w_bar, v=0.0, kap_unc=0.0005, max_age=3.0):
        """kap_unc: incertidumbre de la curvatura con la que se hizo la odometria (1/m).  Con giroscopio ~0.0005; sin giroscopio
        y sin marcas recientes ~0.004, y entonces solo se usan rastros cortos (max_age)."""
        X, Y, psi = pose
        c, s = math.cos(psi), math.sin(psi)
        xs, ys, sg = [], [], []
        self.n_used = 0
        for k, L in self.tr.items():
            if len(L) < self.min_pts or L[-1][0] - L[0][0] < 0.8:
                continue
            a = np.asarray(L, float)
            tt = a[:, 0] - a[:, 0].mean()
            vX = float((tt * (a[:, 1] - a[:, 1].mean())).sum() / (tt ** 2).sum())
            vY = float((tt * (a[:, 2] - a[:, 2].mean())).sum() / (tt ** 2).sum())
            if vX * c + vY * s < self.min_speed:           # estacionado o en sentido contrario
                continue
            dx, dy = a[:, 1] - X, a[:, 2] - Y
            x, y = dx * c + dy * s, -dx * s + dy * c
            age = t - a[:, 0]
            keep = (x >= 1.0) & (age <= max_age)
            if keep.sum() < self.min_pts:
                continue
            x, y, age = x[keep], y[keep], age[keep]
            if pred is not None:
                yc = pred[0] + pred[1] * x + pred[2] * x * x
                kk = int(round(float(np.median(y - yc)) / w_bar))
            else:                       # sin prior, el carril del auto de adelante se decide con el extremo CERCANO de su rastro
                near = x < 8.0           # (en una curva el auto lejano ya esta desplazado, el extremo cercano no)
                if near.sum() < 3:
                    continue             # sin prior y sin extremo cercano no se puede saber de que carril es: mejor no adivinar
                y_near = float(np.median(y[near]))
                kk = int(round(y_near / w_bar))
            if abs(kk) > 1:
                continue
            odo = 0.5 * v * v * kap_unc * age ** 2          # error lateral de la odometria si la curvatura fuera kap_unc
            sig = np.sqrt(self.wander ** 2 + (0.15 + 0.01 * x + 0.04 * age) ** 2 + (0.25 if kk else 0.0) ** 2 + odo ** 2)
            xs.append(x); ys.append(y - kk * w_bar); sg.append(sig)
            self.n_used += 1
        if not xs:
            return None
        xs, ys, sg = np.concatenate(xs), np.concatenate(ys), np.concatenate(sg)
        if len(xs) < self.min_pts:
            return None
        fit = fit_lane(xs, ys, sg, np.zeros_like(xs), w_bar, False)
        if fit is None:
            return None
        th, idx, cov, rms, _ = fit
        if rms > 2.5:                                       # los rastros no se parecen entre si: no confiar
            return None
        return dict(src="V", th=th, idx=idx, R=_floor(cov, idx), n=len(xs), rms=rms,
                    x_lo=float(xs.min()), x_hi=float(xs.max()), tracks=self.n_used)


# ------------------------------------------------ fuente R: borde de calle ----
def road_measurement(road, cam, pred, w_bar, center_fallback=False):
    """Forma de la calle (asfalto) alrededor del auto.  Da heading y curvatura con poca confianza; el desplazamiento
    solo si se pide (calle angosta sin pintura: el centro de la calle como carril)."""
    if road is None:
        return None
    H, W = road.shape
    xs, ym, wr = [], [], []
    for v in range(int(cam.cy + 30), H - 40, 8):
        row = road[v]
        x = cam.f * cam.height_m / (v - cam.cy)
        yc = 0.0 if pred is None else pred[0] + pred[1] * x + pred[2] * x * x
        u0 = int(np.clip(cam.cx - cam.f * yc / x, 0, W - 1))
        if not row[u0]:
            near = np.flatnonzero(row[max(0, u0 - 60):u0 + 61])
            if near.size == 0:
                continue
            u0 = max(0, u0 - 60) + int(near[np.argmin(np.abs(near + max(0, u0 - 60) - u0))])
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        k = int(np.searchsorted(s, u0, side="right")) - 1
        if k < 0:
            continue
        uL, uR = float(s[k]), float(e[k] - 1)
        yl, yr = -(uL - cam.cx) * x / cam.f, -(uR - cam.cx) * x / cam.f
        if not (3.0 <= yl - yr <= 25.0):
            continue
        xs.append(x); ym.append(0.5 * (yl + yr)); wr.append(yl - yr)
    if len(xs) < 8 or np.ptp(xs) < 12.0:
        return None
    xs, ym = np.asarray(xs), np.asarray(ym)
    sig = np.full_like(xs, 0.5)
    fit = fit_lane(xs, ym, sig, np.zeros_like(xs), w_bar, False)
    if fit is None:
        return None
    th, idx, cov, rms, _ = fit
    wmed = float(np.median(wr))
    keep = [i for i in idx if i >= 1]                         # forma sola: a1 (y a2)
    use_center = center_fallback and wmed <= 2.0 * W_MAX
    if use_center:
        keep = idx
        th = th.copy(); th[3] = min(w_bar, max(W_MIN, wmed - 0.6))
    if not keep:
        return None
    R = np.diag([(0.08 if i == 1 else 0.004 if i == 2 else 0.6) ** 2 for i in keep]) + cov[np.ix_([idx.index(i) for i in keep],
                                                                                                    [idx.index(i) for i in keep])]
    return dict(src="R", th=th, idx=keep, R=R, width=wmed, rms=rms, x_lo=float(xs.min()), x_hi=float(xs.max()),
                n=len(xs))


# ------------------------------------------------------------------ estimador ----
class LaneEstimator:
    """Estado theta = (a0, a1, a2, w) con Kalman.  update() devuelve (mascara_usada, lane_dict) como LaneTracker.update."""

    def __init__(self, hood=None, use_lead=True, use_road=True, hold_s=0.8, w_prior=W_PRIOR, road_center_fallback=False,
                 min_area=25, shape_filter=True, seed=0, debias=True):
        self.debias, self.kbias, self.kb_t = debias, 0.0, None     # el sesgo aprendido NO se borra en reset()
        self.hood, self.use_lead, self.use_road = hood, use_lead, use_road
        self.hold_s, self.w_prior, self.road_center = hold_s, w_prior, road_center_fallback
        self.min_area, self.shape_filter = min_area, shape_filter
        self.rng = np.random.default_rng(seed)
        self.trails = LeadTrails()
        self.reset()

    # ---- estado ----
    def reset(self):
        self.x, self.P = None, None
        self.pose = [0.0, 0.0, 0.0]
        self.t_last = None
        self.t_acc = -1e9
        self.speed = None
        self.rej = dict(M=0, V=0, R=0)
        self.timing = {}
        self.odo = "none"
        self.kap_ref, self.t_kap = 0.0, -1e9     # curvatura para la odometria (solo de las MARCAS, nunca de los autos)
        self.lane_idx = 0
        self.cool = 0
        self.mov_n = 0
        self.changed = None                      # (direccion, t)
        self.info = dict(src="-", event="NONE")
        self.obs_rng = None
        self.trails.tr.clear()

    @property
    def theta(self):
        return None if self.x is None else self.x.copy()

    def curvature(self):
        return 0.0 if self.x is None else 2.0 * self.x[2] / (1.0 + self.x[1] ** 2) ** 1.5

    def _curv_out(self, yaw_rate, v, e_psi, vlat, used, t):
        """Curvatura de salida SIN SESGO. Un auto que sigue su carril gira a w = v*k, asi que k_lane ~ w/v. La diferencia
        (k_estimada - w/v), promediada ~8 s solo cuando el auto va a >3 m/s, paralelo al carril y sin cambiar de carril, es un
        sesgo SISTEMATICO de las marcas/calle (el mismo para curvas a izquierda y derecha) y se resta. Curvas reales: se conservan
        (w/v tambien las trae). Sin giro del auto (yaw_rate None) no hace nada."""
        k = self.curvature()
        if (self.debias and yaw_rate is not None and v >= KB_VMIN and used and abs(e_psi) <= KB_PSI
                and abs(vlat) <= KB_VLAT and self.cool == 0):
            dt = 0.1 if self.kb_t is None else float(np.clip(t - self.kb_t, 0.01, 0.5))
            innov = float(np.clip(k - yaw_rate / v, -KB_MAX, KB_MAX))
            self.kbias += min(1.0, dt / KB_TAU) * (innov - self.kbias)
            self.kb_t = t
        return float(np.clip(k - self.kbias, -0.5, 0.5))

    def _predict(self, d, dpsi, dt, boost):
        F = np.array([[1, d, d * d, 0], [0, 1, 2 * d, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.x = F @ self.x
        self.x[1] -= dpsi                          # el auto gira a la izquierda: el carril se ve mas a la derecha
        q = (np.array([0.04, 0.008, 0.0004, 0.015]) ** 2) * (dt / 0.1)
        q[:2] *= boost
        self.P = F @ self.P @ F.T + np.diag(q)

    def _init_from(self, m):
        idx, th = m["idx"], m["th"].copy()
        P = np.diag(np.array([0.5, 0.10, 0.010, 0.40]) ** 2)       # lo que la fuente no mide arranca muy incierto
        P[np.ix_(idx, idx)] = m["R"]
        if 3 not in idx:
            th[3] = self.w_prior
        self.x, self.P = th, P

    def _ego_plausible(self, m):
        """Un estado NUEVO (arranque o re-enganche) solo se acepta si el auto queda DENTRO de su carril y casi paralelo a el.
        Una medicion que pone el centro del carril a ~1 carril de distancia, o lo gira mas de 20 grados, es un mal ajuste
        o el carril vecino; adoptarla fabrica un 'cruce de frontera' falso (visto en el rosbag: a0 de -0.1 a -3.7 m en un cuadro)."""
        th, idx = m["th"], m["idx"]
        w = float(th[3]) if 3 in idx else self.w_prior
        return abs(float(th[0])) <= 0.5 * w + 0.25 and abs(math.atan(float(th[1]))) <= PSI_INIT_MAX

    def _gate(self, m):
        idx, z, R = m["idx"], m["th"][m["idx"]], m["R"]
        H = np.zeros((len(idx), 4)); H[range(len(idx)), idx] = 1.0
        S = H @ self.P @ H.T + R
        nu = z - H @ self.x
        d2 = float(nu @ np.linalg.solve(S, nu))
        return H, S, nu, d2

    def _apply(self, H, S, nu):
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        self.P = (np.eye(4) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.x[3] = float(np.clip(self.x[3], W_MIN, W_MAX))

    def _shift(self, s, name, t):
        self.x[0] += s * self.x[3]
        self.P[0, 0] += 0.15 ** 2
        self.lane_idx += s
        self.changed = (name, t)
        self.cool = 5

    # ---- un cuadro ----
    def update(self, frame, mask, objs, cam, t, speed=None, yaw_rate=None, road=None):
        H_img, W_img = mask.shape
        T = {}
        _t = time.perf_counter()
        def lap(k):
            nonlocal _t
            n = time.perf_counter(); T[k] = (n - _t) * 1e3; _t = n
        dt = 0.1 if self.t_last is None else float(np.clip(t - self.t_last, 0.01, 0.5))
        if self.t_last is not None and t - self.t_last > 1.5:
            self.reset(); dt = 0.1
        self.t_last = t
        if speed is not None:
            self.speed = speed
        v = self.speed or 0.0
        pre_pred = None
        if self.x is not None:
            w_bar = float(self.x[3])
            if t - self.t_kap > 2.0:                       # sin marcas por >2 s: no se sigue 'adivinando' la curvatura
                self.kap_ref = 0.0
            omega = yaw_rate if yaw_rate is not None else v * self.kap_ref   # sin giroscopio: el auto sigue el carril
            moving = self.mov_n >= 2
            self._predict(v * dt, omega * dt, dt, 4.0 if moving else 1.0)
            pre_pred = self.x.copy()
        else:
            w_bar, omega = self.w_prior, (0.0 if yaw_rate is None else yaw_rate)
        p = self.pose
        p[0] += v * dt * math.cos(p[2] + 0.5 * omega * dt)
        p[1] += v * dt * math.sin(p[2] + 0.5 * omega * dt)
        p[2] += omega * dt
        if self.cool > 0:
            self.cool -= 1

        lap("predict")
        if road is None:
            road = road_model(frame, cam)
        lap("road_model")
        m0 = clean_mask(mask, cam, self.hood, self.min_area, self.shape_filter, road)
        lap("clean_mask")
        meas = []
        mM = marking_measurement(m0, cam, self.rng, pre_pred, w_bar)
        if mM is not None:
            meas.append(mM)
        lap("marcas")
        if self.use_lead:
            self.trails.update([o for o in (objs or []) if o.get("source") != "camera-memory"], t, p)
            self.odo = "gyro" if yaw_rate is not None else "marks" if (t - self.t_kap) <= 2.0 else "none"
            mV = (self.trails.measure(t, p, pre_pred, w_bar, v, 0.0005, 3.0) if self.odo != "none"
                  else self.trails.measure(t, p, pre_pred, w_bar, v, 0.004, 0.8))
            if mV is not None:
                meas.append(mV)
        lap("autos")
        used = set()
        if self.use_road:
            mR = road_measurement(road, cam, pre_pred, w_bar, self.road_center)
            if mR is not None:
                meas.append(mR)

        lap("calle")
        # ---- fusion ----
        changed_now = None
        stale = self.x is not None and (t - self.t_acc) > self.hold_s
        if self.x is None or stale:                      # arranque, o estado viejo: se re-engancha con M (mejor) o V
            first = next((m for m in sorted(meas, key=lambda q: q["src"]) if m["src"] in ("M", "V") and self._ego_plausible(m)), None)
            if first is not None:
                self._init_from(first)
                used.add(first["src"]); self.t_acc = t; self.rej = dict(M=0, V=0, R=0)
                meas = [m for m in meas if m is not first]
        if self.x is not None:
            for m in meas:
                src = m["src"]
                H, S, nu, d2 = self._gate(m)
                if src == "M" and self.cool == 0:
                    s = self._lane_change_dir(m, nu)
                    if s:
                        changed_now = "LEFT" if s > 0 else "RIGHT"
                        self._shift(s, changed_now, t)
                        H, S, nu, d2 = self._gate(m)
                if d2 <= CHI2[len(m["idx"])]:
                    self._apply(H, S, nu)
                    used.add(src); self.rej[src] = 0
                    if src in ("M", "V"):
                        self.t_acc = t
                    if src == "M":
                        self.kap_ref, self.t_kap = self.curvature(), t
                else:
                    self.rej[src] += 1
                    if src in ("M", "V") and self.rej[src] >= 3 and not (used & {"M", "V"}) and self._ego_plausible(m):
                        self._init_from(m)            # persiste: la geometria cambio de verdad (o el estado era malo)
                        used.add(src); self.t_acc = t; self.rej[src] = 0
            # cruce de la frontera sin que lo veamos en la pintura (p. ej. solo con autos): re-referencia por estado
            if changed_now is None and self.cool == 0 and abs(self.x[0]) > 0.5 * self.x[3] + 0.25:
                s = 1 if self.x[0] < 0 else -1
                changed_now = "LEFT" if s > 0 else "RIGHT"
                self._shift(s, changed_now, t)

        lap("fusion")
        out = self._finish(m0, meas, used, cam, t, v, changed_now, yaw_rate)
        lap("salida")
        self.timing = T
        return out

    def _lane_change_dir(self, m, nu):
        """+1 = el auto paso al carril de la izquierda, -1 = derecha, 0 = no hay cambio.  El salto de a0 debe ser ~ +-w,
        la forma (a1, a2) debe coincidir y el auto debia estar ya cerca de esa frontera (|a0| ~ w/2)."""
        idx = m["idx"]
        w = float(self.x[3])
        j0 = idx.index(0)
        if abs(nu[j0]) < 0.5 * w:
            return 0
        s = 1 if nu[j0] > 0 else -1
        if abs(nu[j0] - s * w) > 0.4 * w or self.x[0] * s > -0.3 * w:
            return 0
        for i, tol in ((1, 0.08), (2, 0.004)):
            if i in idx and abs(nu[idx.index(i)]) > tol:
                return 0
        return s

    def _finish(self, m0, meas, used, cam, t, v, changed_now, yaw_rate=None):
        invalid = dict(valid=False, lateral_error_m=0.0, heading_error_rad=0.0, curvature_1pm=0.0, lane_width_m=self.w_prior,
                       confidence=0.0, lane_source="-", lane_event="NONE", lane_idx=self.lane_idx)
        self.obs_rng = None
        for m in meas:
            if m["src"] == "M":
                self.obs_rng = (m["x_lo"], m["x_hi"]) if "M" in used else None
        age = t - self.t_acc
        if self.x is None or age > self.hold_s or self.P[0, 0] > 0.8 ** 2:
            if self.x is not None and age > 3.0:
                self.reset()
            return np.zeros_like(m0), invalid
        a0, a1, a2, w = (float(q) for q in self.x)
        e_y, e_psi = -a0, -math.atan(a1)
        # intencion de cambio: velocidad lateral respecto al carril = v sin(e_psi)
        vlat = v * math.sin(e_psi)
        moving = abs(vlat) > 0.35 and abs(e_y) > 0.25 and e_y * vlat > 0
        self.mov_n = self.mov_n + 1 if moving else 0
        event = "NONE"
        if self.changed is not None and t - self.changed[1] <= 1.0:
            event = "CHANGED_" + self.changed[0]
        elif self.mov_n >= 2:
            event = "MOVING_" + ("LEFT" if vlat > 0 else "RIGHT")
        conf = min(1.0, 0.5 * ("M" in used) + (0.3 if self.odo != "none" else 0.15) * ("V" in used) + 0.2 * ("R" in used))
        conf *= math.exp(-max(0.0, age) / self.hold_s) if not used else 1.0
        src = "+".join(s for s in ("M", "V", "R") if s in used) or "HOLD"
        self.info = dict(src=src, event=event, n_src=len(used), age=age, vlat=vlat, odo=self.odo,
                         mode=next((m.get("mode") for m in meas if m["src"] == "M"), None))
        lane = dict(valid=True, lateral_error_m=e_y, heading_error_rad=e_psi, curvature_1pm=self._curv_out(yaw_rate, v, e_psi, vlat, used, t),
                    lane_width_m=w, confidence=float(conf), lane_source=src, lane_event=event, lane_idx=self.lane_idx)
        return self._used_mask(m0, cam), lane

    def _used_mask(self, m0, cam):
        """Pixeles de la mascara limpia que caen sobre las dos fronteras estimadas (para el overlay)."""
        out = np.zeros_like(m0, np.uint8)
        vs, us = np.nonzero(m0)
        if len(vs) == 0:
            return out
        x, y = to_ground(us.astype(float), vs.astype(float), cam)
        a0, a1, a2, w = self.x
        yc = a0 + a1 * x + a2 * x * x
        ok = (np.abs(y - (yc + w / 2)) < 0.5) | (np.abs(y - (yc - w / 2)) < 0.5)
        out[vs[ok], us[ok]] = 1
        return out


# ------------------------------------------------------------------ dibujo ----
def lane_polylines(est, cam, n=48):
    """Para draw_overlay(polys=...):  [(lado, virtual, [(u, v), ...])].  Lo observado va continuo y lo EXTRAPOLADO
    (cerca y lejos de lo que se vio) va punteado; sin marcas esta vista es toda extrapolada."""
    if est.x is None or est.info.get("src") in (None, "-"):
        return []
    a0, a1, a2, w = est.x
    lo, hi = est.obs_rng if est.obs_rng else (X_NEAR, X_NEAR)
    out = []
    for side, off in (("L", w / 2), ("R", -w / 2), ("C", 0.0)):
        for virtual, x0, x1 in ((True, X_NEAR, lo), (False, lo, hi), (True, hi, min(X_FAR, hi + 15.0))):
            if x1 - x0 < 0.5:
                continue
            xs = np.linspace(x0, x1, max(3, int(n * (x1 - x0) / (X_FAR - X_NEAR)) + 3))
            u, v = to_pixel(xs, a0 + a1 * xs + a2 * xs * xs + off, cam)
            out.append((side, virtual or side == "C", list(zip(u, v))))
    return out