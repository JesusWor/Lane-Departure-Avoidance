"""Filtros y utilidades alrededor de la percepcion original (perception.py NO se modifica).

  - Mascara del COFRE del auto: los grabados/logos blancos y dorados del cofre se confundian con lineas de carril.
  - Mascara 'classic' mejorada (top-hat + filtro por forma) y limpieza de manchas para cualquier modo.
  - Suavizado temporal del carril (EMA + descarte de saltos imposibles).
  - Anti-parpadeo del estado mostrado y 'lado hacia el que esta cargado' el auto.

Convenciones del proyecto: e_y > 0  =>  el auto esta a la IZQUIERDA del centro del carril.
"""
import math

import cv2
import numpy as np

from perception import lane_from_mask

# Contorno del cofre del Fantastico en el cuadro de 1280x720 (fracciones x/W, y/H), medido sobre una captura de c01
# (ZED montada fija: es igual en todos los clips). Incluye el pequeno sensor del centro del cofre.
HOOD_POLY_FRAC = [
    (0.086, 1.000), (0.148, 0.972), (0.195, 0.924), (0.234, 0.885),
    (0.312, 0.840), (0.391, 0.824), (0.469, 0.815), (0.488, 0.793),
    (0.516, 0.793), (0.531, 0.815), (0.609, 0.824), (0.688, 0.838),
    (0.750, 0.863), (0.812, 0.910), (0.859, 0.965), (0.898, 1.000),
]
_hood_cache = {}


def hood_mask(h, w, poly_frac=None):
    """Imagen uint8 (h, w): 255 dentro del cofre, 0 fuera."""
    poly = HOOD_POLY_FRAC if poly_frac is None else poly_frac
    key = (h, w, tuple(poly))
    if key not in _hood_cache:
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in poly], np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 255)
        _hood_cache[key] = m
    return _hood_cache[key]


def filter_boxes(boxes, hood):
    """Quita detecciones de vehiculos cuyo punto inferior-central cae en el cofre (falsos positivos del propio auto)."""
    if hood is None:
        return boxes
    H, W = hood.shape
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        cx, cy = int(np.clip((x1 + x2) / 2, 0, W - 1)), int(np.clip(y2 - 2, 0, H - 1))
        if hood[cy, cx] == 0:
            out.append(b)
    return out


# ------------------------------------------------------------------ mascara ----
def exposure_scale(L, cam):
    """Escala de exposicion s en [0.25, 1]: brillo mediano del asfalto (zona central, de 40 a ~200 filas bajo el horizonte,
    antes del cofre) / 110.  s = 1 en cuadros bien expuestos (se comporta igual que antes); s < 1 al atardecer,
    en tuneles, bajo sombra: los umbrales de brillo y saturacion se bajan en proporcion en vez de ser fijos."""
    H, W = L.shape
    v0, v1 = int(cam.cy + 40), min(H, int(cam.cy + 200))
    roi = L[v0:v1, int(0.25 * W):int(0.75 * W)]
    med = float(np.median(roi)) if roi.size else 110.0
    return float(np.clip(med / 110.0, 0.25, 1.0)), med


def ridge_response(L, cam, w_m=0.14):
    """Filtro de CRESTA con el ancho que debe tener una marca vial a cada fila (w = 0.14 m en el piso, por perspectiva):
    (media dentro de la marca) - max(media a la izquierda, media a la derecha). Integra el ruido a lo ancho de la marca,
    asi que con poca luz separa una raya tenue del ruido mucho mejor que el top-hat (p. ej. 9.6 vs 2.8 de ruido)."""
    L = L.astype(np.float32)
    H = L.shape[0]
    out = np.zeros_like(L)
    ws = np.maximum(2, np.round(w_m * (np.arange(H) - cam.cy) / cam.height_m)).astype(int)
    ws[:int(cam.cy + 25)] = 0
    for w in np.unique(ws[ws > 0]):
        rows = np.nonzero(ws == w)[0]
        band = L[rows[0]:rows[-1] + 1]
        w = int(w)
        inner = cv2.blur(band, (w, 1), borderType=cv2.BORDER_REPLICATE)
        gap = int(np.ceil(w + 1))
        out[rows[0]:rows[-1] + 1] = inner - np.maximum(np.roll(inner, gap, axis=1), np.roll(inner, -gap, axis=1))
    return out


def classic_lane_mask(bgr, cam):
    """Fallback SIN red neuronal.
      - blanco = brillante Y que destaca de su entorno (top-hat): marca delgada sobre asfalto, no cielo ni reflejos anchos;
      - amarillo en HSV con saturacion alta; nada por encima del horizonte;
      - ADAPTATIVO A LA LUZ: los umbrales (top-hat 28, L 150, S 90, V 110) se escalan con la exposicion del asfalto
        (exposure_scale). Con poca luz el asfalto mide L~45 y una marca ~55-65: con umbrales fijos nunca se detecta;
      - ROI ancho (las lineas laterales de una avenida se ven muy inclinadas, no se recortan).
    La eliminacion del cofre y de manchas se hace despues, en clean_mask().  NO detecta vehiculos (objetos = [])."""
    H, W = bgr.shape[:2]
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)[:, :, 1]
    s, med = exposure_scale(L, cam)
    if s < 0.7:
        L = cv2.GaussianBlur(L, (3, 3), 0)                          # con poca luz el ruido del sensor es grande
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))      # mayor que el ancho de una marca (~5-25 px)
    top = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, k)
    top_thr = max(8.0, 28.0 * s)
    l_thr = max(1.25 * med, 150.0 * s)                               # s=1 y med>=120: 150 como antes
    white = ((top > top_thr) & (L > l_thr)).astype(np.uint8) * 255
    if s < 0.85:                                                     # poca luz: ademas, rayas tenues por filtro de cresta
        R = ridge_response(L, cam)
        white |= ((R > max(4.0, 0.09 * med)) & (L > 1.08 * med)).astype(np.uint8) * 255
    s_min, v_min = int(max(50, 90 * s)), int(max(30, 110 * s))
    yellow = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (15, s_min, v_min), (35, 255, 255))
    m = cv2.bitwise_or(white, yellow)
    horizon = int(cam.cy + 25)
    roi = np.zeros_like(m)
    cv2.fillPoly(roi, [np.array([[(int(-0.6 * W), H), (int(0.30 * W), horizon),
                                  (int(0.70 * W), horizon), (int(1.6 * W), H)]], np.int32)], 255)
    m = cv2.bitwise_and(m, roi)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return (m > 0).astype(np.uint8), []


def remove_wide_runs(m, cam, max_width_m=0.6):
    """Por fila, quita los tramos mas anchos de lo que puede medir una marca vial a esa distancia (0.6 m en el piso):
    vehiculos, reflejos y manchas grandes. Asi un auto que toca una linea no la 'funde' con el."""
    out = m.copy()
    H = m.shape[0]
    for v in range(int(cam.cy + 25), H):
        row = m[v]
        if not row.any():
            continue
        maxrun = max(6, int(max_width_m * (v - cam.cy) / cam.height_m))
        d = np.diff(np.concatenate(([0], row, [0])).astype(np.int8))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s0, e0 in zip(starts[(ends - starts) > maxrun], ends[(ends - starts) > maxrun]):
            out[v, s0:e0] = 0
    return out


def vehicle_zone(before, after, min_area=300, grow=11):
    """Los tramos anchos que remove_wide_runs quito (carrocerias, reflejos grandes) delatan un vehiculo. Devuelve una zona
    (uint8) alrededor de las manchas grandes: sus bordes, llantas y sombras NO son marcas viales aunque parezcan rayas."""
    removed = ((before > 0) & (after == 0)).astype(np.uint8)
    if not removed.any():
        return removed
    near = cv2.dilate(removed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    big = np.isin(lab, [i for i in range(1, n) if int(removed[lab == i].sum()) >= min_area]) if n > 1 else None
    if big is None or not big.any():
        return np.zeros_like(removed)
    return cv2.dilate(big.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))


def clean_mask(mask, cam, hood=None, min_area=25, shape_filter=False, road=None, ring_min=0.25, veh_suppress=True):
    """Limpieza comun a los dos modos: sin cofre, sin nada sobre el horizonte, sin manchas diminutas y
    (shape_filter) sin componentes alargados y casi horizontales (barras de paso peatonal, adornos del cofre) y
    (road) sin marcas que NO estan rodeadas de asfalto (maleza, ladera, manchas del acotamiento)."""
    m = (mask > 0).astype(np.uint8)
    m[:int(cam.cy + 25)] = 0
    if hood is not None:
        m[hood > 0] = 0
    m_pre = m
    m = remove_wide_runs(m, cam)
    if veh_suppress:
        m[vehicle_zone(m_pre, m) > 0] = 0           # un auto que pasa tapa/ensucia la marca: no se fia de lo que queda pegado a el
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        if shape_filter:
            mo = cv2.moments((lab[y:y + h, x:x + w] == i).astype(np.uint8), binaryImage=True)
            mu20, mu02, mu11 = mo["mu20"], mo["mu02"], mo["mu11"]
            ang = 0.5 * math.degrees(math.atan2(2 * mu11, mu20 - mu02))       # 0 = horizontal
            d = math.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)
            l1, l2 = (mu20 + mu02 + d) / 2, max((mu20 + mu02 - d) / 2, 1e-9)
            elong = math.sqrt(l1 / l2)
            if elong > 2.0 and abs(ang) < 10.0:      # barra casi horizontal (paso peatonal, adorno)
                continue
            if a < 120 and elong < 1.6:              # mancha chica y redonda (pasto, reflejos): una raya es alargada
                continue
        if road is not None and a >= 30 and _ring_road_ratio(lab, i, st[i], m, hood, road) < ring_min:
            continue
        keep[i] = True
    return keep[lab].astype(np.uint8)


_K_OUT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
_K_IN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _ring_road_ratio(lab, i, stat, m, hood, road):
    """Fraccion de asfalto en el anillo (4-12 px) alrededor del componente i. -1 si no hay anillo suficiente."""
    x, y, w, h = stat[:4]
    H, W = m.shape
    x0, y0, x1, y1 = max(0, x - 14), max(0, y - 14), min(W, x + w + 14), min(H, y + h + 14)
    comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
    ring = (cv2.dilate(comp, _K_OUT) > 0) & (cv2.dilate(comp, _K_IN) == 0) & (m[y0:y1, x0:x1] == 0)
    if hood is not None:
        ring &= hood[y0:y1, x0:x1] == 0
    if ring.sum() < 20:
        return 1.0                                  # sin anillo valido: no se descarta
    return float(road[y0:y1, x0:x1][ring].mean())


def road_model(frame, cam):
    """Mascara booleana de 'asfalto', aprendida del propio cuadro: se toma como muestra el piso 7-14 m delante del auto
    (mediana, robusta a una raya o un auto) y se acepta lo de croma parecido y luminosidad cercana.
    Se calcula a media resolucion (es una mascara gruesa) y se devuelve a tamano completo."""
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
    pts = []
    for x, ys in ((7.0, (-0.7, 0.7)), (14.0, (0.7, -0.7))):
        for y in ys:
            pts.append((int((cam.cx - y * cam.f / x) / 2), int((cam.cy + cam.f * cam.height_m / x) / 2)))
    patch = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(patch, [np.array(pts, np.int32)], 255)
    px = lab[patch > 0]
    if len(px) < 50:
        return None
    med = np.median(px, axis=0)
    mad = np.median(np.abs(px - med), axis=0) * 1.4826
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    road = (np.abs(a - med[1]) < max(7, 3 * mad[1])) & (np.abs(b - med[2]) < max(7, 3 * mad[2])) & (np.abs(L - med[0]) < 45)
    road = cv2.medianBlur(road.astype(np.uint8) * 255, 3)
    return cv2.resize(road, (W, H), interpolation=cv2.INTER_NEAREST) > 0


# ------------------------------------------------- fronteras del carril propio ----
def _ground(us, vs, cam):
    x = cam.f * cam.height_m / np.maximum(vs - cam.cy, 1e-6)
    y = -(us - cam.cx) * x / cam.f
    return x, y


def self_boundaries(mask, cam, x_eval=8.0, y_max=4.5, max_rms=0.25, max_slope=0.35):
    """Elige, SOLO con la geometria de este cuadro, la frontera izquierda y la derecha del carril propio:
    ajusta una recta en el piso (y = c + m x) a cada componente grande y toma la mas cercana a cada lado.
    Devuelve (izq, der), cada una (c, m) o None."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    left, right = None, None
    vs_all, us_all = np.nonzero(lab)
    ids = lab[vs_all, us_all]
    order = np.argsort(ids, kind="stable")
    vs_all, us_all, ids = vs_all[order], us_all[order], ids[order]
    cuts = np.searchsorted(ids, np.arange(1, n + 1))
    for i in range(1, n):
        if st[i][4] < 80 or st[i][3] < 15:
            continue
        vs, us = vs_all[cuts[i - 1]:cuts[i]], us_all[cuts[i - 1]:cuts[i]]
        x, y = _ground(us.astype(float), vs.astype(float), cam)
        if x.max() - x.min() < 1.5:
            continue
        m, c = np.polyfit(x, y, 1)
        if abs(m) > max_slope or float(np.sqrt(np.mean((y - (m * x + c)) ** 2))) > max_rms:
            continue
        ye = c + m * x_eval
        if 0.2 < ye < y_max and (left is None or ye < left[0] + left[1] * x_eval):
            left = (float(c), float(m))
        elif -y_max < ye < -0.2 and (right is None or ye > right[0] + right[1] * x_eval):
            right = (float(c), float(m))
    return left, right


def gate_mask(mask, cam, lines, tol=0.6):
    """Deja solo los pixeles cuya posicion en el piso esta a menos de `tol` m de alguna de las fronteras."""
    out = np.zeros_like(mask, np.uint8)
    vs, us = np.nonzero(mask)
    if len(vs) == 0 or not any(lines):
        return out
    x, y = _ground(us.astype(float), vs.astype(float), cam)
    ok = np.zeros(len(vs), bool)
    for ln in lines:
        if ln is not None:
            ok |= np.abs(y - (ln[0] + ln[1] * x)) < tol
    out[vs[ok], us[ok]] = 1
    return out


# ------------------------------------------- unir rayas discontinuas en UNA linea ----
def _fit_line(x, y):
    m, c = np.polyfit(x, y, 1)
    return float(c), float(m), float(np.sqrt(np.mean((y - (m * x + c)) ** 2)))


def draw_ground_line(out, cam, c, m, x_lo, x_hi, mark_width_m=0.14):
    """Dibuja en `out` la recta del piso y = c + m x entre x_lo y x_hi (m) con el ancho de una marca vial a cada distancia."""
    H, W = out.shape
    xs = np.linspace(x_lo, x_hi, 400)
    ys = c + m * xs
    vs = np.round(cam.cy + cam.f * cam.height_m / xs).astype(int)
    us = cam.cx - ys * cam.f / xs
    hw = np.maximum(1.5, 0.5 * mark_width_m * cam.f / xs)
    v_top = int(cam.cy + 25)
    for v, u, w in zip(vs, us, hw):
        a, b = int(round(u - w)), int(round(u + w)) + 1
        if v_top <= v < H and b > 0 and a < W:              # solo lo que cae dentro de la imagen
            out[v, max(0, a):min(W, b)] = 1


def merge_dashes(mask, cam, hood=None, max_rms=0.12, max_slope=0.18, min_extent_m=0.5, extend_m=6.0,
                 x_min=3.0, x_max=30.0, mark_width_m=0.14, parallel_fix=True, width_range=(2.3, 4.8)):
    """Las marcas discontinuas llegan como rayas sueltas (con huecos). Aqui se agrupan las que caen sobre la MISMA recta
    en el piso (ajuste y = c + m x con error pequeno) y cada grupo se vuelve UNA linea continua: se dibuja la recta
    ajustada entre rayas (puenteando los huecos) y se prolonga `extend_m` m hacia cada lado.
      - una raya sola y corta tiene una pendiente poco confiable: si hay otra linea bien soportada con ancho de carril
        plausible, se le da la pendiente de esa (las lineas de un carril son paralelas) y solo se ajusta su posicion;
      - no inventa lineas donde no hay ninguna raya: toda recta sale de pixeles detectados.
    Devuelve (mascara 0/1 con las rayas originales + las lineas continuas, lista de lineas [(c, m, x_lo, x_hi)])."""
    m0 = (mask > 0).astype(np.uint8)
    H, W = m0.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(m0, connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i][4] < 40 or st[i][3] < 10:        # manchas chicas (maleza, ruido) no forman lineas
            continue
        vs, us = np.nonzero(lab[st[i][1]:st[i][1] + st[i][3], st[i][0]:st[i][0] + st[i][2]] == i)
        vs, us = vs + st[i][1], us + st[i][0]
        if len(vs) > 150:
            sel = np.linspace(0, len(vs) - 1, 150).astype(int)
            vs, us = vs[sel], us[sel]
        x, y = _ground(us.astype(float), vs.astype(float), cam)
        comps.append((x, y, i))
    comps.sort(key=lambda c: float(np.median(c[0])))          # de la mas cercana a la mas lejana
    groups = []                                                # cada grupo: [(x, y), (c, m, rms), [etiquetas]]
    for x, y, lb in comps:
        best, best_rms = None, max_rms
        for g in groups:
            xs = np.concatenate([g[0][0], x]); ys = np.concatenate([g[0][1], y])
            if xs.max() - xs.min() < 1.0:
                continue
            c, m, rms = _fit_line(xs, ys)
            if rms < best_rms and abs(m) <= max_slope:
                best, best_rms = (g, xs, ys), rms
        if best is not None:
            g, xs, ys = best
            g[0] = (xs, ys); g[1] = _fit_line(xs, ys); g[2].append(lb)
        else:
            g = [(x, y), _fit_line(x, y) if x.max() - x.min() >= 1.0 else None, [lb]]
            groups.append(g)
    lines = []
    for gi, (pts, fit, labs) in enumerate(groups):
        x, y = pts
        span = float(x.max() - x.min())
        if span < min_extent_m:
            continue
        # dos rayas chicas SIEMPRE se ajustan a una recta: una pendiente fuera de lo que puede tener un carril es de otra cosa
        if fit is None or abs(fit[1]) > max_slope:
            fit = None
            lines.append(dict(c=float(np.mean(y)), m=None, lo=float(x.min()), hi=float(x.max()), span=span, pts=pts, labs=labs))
        else:
            lines.append(dict(c=fit[0], m=fit[1], lo=float(x.min()), hi=float(x.max()), span=span, pts=pts, labs=labs))
    # PASO PEATONAL: barras cortas, paralelas, a menos de 1.6 m unas de otras y al mismo tramo (las rayas de dos lineas
    # de carril distintas estan a >= 3 m). No son lineas: se descartan y no se prolongan.
    weak = [l for l in lines if l["span"] < 4.0]
    xw = set()
    for i, a_ in enumerate(weak):
        for b_ in weak[i + 1:]:
            ov = min(a_["hi"], b_["hi"]) - max(a_["lo"], b_["lo"])
            ya = a_["c"] + (a_["m"] or 0.0) * 0.5 * (a_["lo"] + a_["hi"])
            yb = b_["c"] + (b_["m"] or 0.0) * 0.5 * (b_["lo"] + b_["hi"])
            if ov >= 0.5 * min(a_["span"], b_["span"]) and abs(ya - yb) < 1.6:
                xw.add(id(a_)); xw.add(id(b_))
    xw_labs = [lb for l in lines if id(l) in xw for lb in l["labs"]]
    lines = [l for l in lines if id(l) not in xw]
    strong = [l for l in lines if l["m"] is not None and l["span"] >= 4.0]
    kept = []
    for l in lines:
        if l["span"] >= 4.0 and l["m"] is not None:
            kept.append(l); continue
        # raya CORTA: solo se prolonga si es paralela a una linea bien soportada a un ancho de carril plausible.
        # (las barras de un paso peatonal quedan a < 1 m unas de otras: no cumplen y no se vuelven 'lineas')
        if parallel_fix and strong:
            for s_ in strong:
                sep = abs((l["c"] + (l["m"] or 0.0) * 8.0) - (s_["c"] + s_["m"] * 8.0))
                if width_range[0] <= sep <= width_range[1]:
                    x, y = l["pts"]
                    l["m"] = s_["m"]; l["c"] = float(np.mean(y - s_["m"] * x))      # solo se ajusta la posicion
                    kept.append(l); break
        elif l["m"] is not None and l["span"] >= 1.5:                  # sin ninguna linea fiable de referencia
            kept.append(l)
    lines = kept
    out = m0.copy()
    if xw_labs:
        out[np.isin(lab, xw_labs)] = 0                       # las barras del paso peatonal se borran de la mascara
    drawn = []
    for l in lines:
        lo = max(x_min, l["lo"] - extend_m); hi = min(x_max, l["hi"] + extend_m)
        if hi <= lo:
            continue
        draw_ground_line(out, cam, l["c"], l["m"], lo, hi, mark_width_m)
        drawn.append((l["c"], l["m"], lo, hi))
    if hood is not None:
        out[hood > 0] = 0
    return out, drawn


def lines_from_lane(lane):
    """Fronteras esperadas (c, m) del carril dado (e_y, e_psi, ancho)."""
    m = -math.tan(lane["heading_error_rad"])
    c_c = -lane["lateral_error_m"]
    hw = lane["lane_width_m"] / 2.0
    return (c_c + hw, m), (c_c - hw, m)


class LaneTracker:
    """Envuelve lane_from_mask con: limpieza (cofre, formas, asfalto, zona de vehiculos) -> union de rayas discontinuas ->
    guia del carril -> solo lo que esta sobre las fronteras -> validaciones -> suavizado.

    Contra los dos problemas de la ruta (un auto que pasa tapa la linea; la deteccion se 'va' a cosas que no son):
      * MEMORIA: el ultimo carril bueno sigue sirviendo de guia `guide_frames` cuadros (la tolerancia crece con el tiempo
        perdido). Al reaparecer la linea se re-engancha a ella y no a lo primero que se parezca.  Ademas, hasta
        `hold_frames` cuadros se REPORTA ese carril (confianza a la mitad, via='hold'); pasado eso, carril invalido.
      * RECHAZO de lo que no es carril: ancho distinto al ancho tipico reciente (+-`width_tol` m), cambio brusco de rumbo,
        poco soporte de pixeles reales (no solo linea dibujada por la union) a cada lado.
      * Sin guia, un carril nuevo solo se acepta si sale igual en 2 cuadros seguidos (confirmacion).
    gate=False => lane_from_mask directo sobre la mascara limpia."""

    def __init__(self, hood=None, smooth=0.5, gate=True, road_check=True, shape_filter=True, min_area=25,
                 tol_prev=0.6, tol_self=0.6, width_range=(2.3, 4.8), merge=True, extend_m=6.0,
                 hold_frames=3, guide_frames=25, width_tol=0.6, max_psi_jump_deg=6.0, min_support=25,
                 veh_suppress=True, line_memory=8):
        self.width_range = width_range
        self.line_memory, self.mem, self.remembered = line_memory, [], []
        self.hood, self.gate, self.road_check = hood, gate, road_check
        self.shape_filter, self.min_area, self.tol_prev, self.tol_self = shape_filter, min_area, tol_prev, tol_self
        self.merge, self.extend_m, self.veh_suppress = merge, extend_m, veh_suppress
        self.hold_frames, self.guide_frames, self.width_tol = hold_frames, guide_frames, width_tol
        self.max_psi_jump, self.min_support = math.radians(max_psi_jump_deg), min_support
        self.smoother = LaneSmoother(smooth)
        self.prev = None            # ultimo carril bueno (sin suavizar): guia
        self.miss = 0               # cuadros seguidos sin carril aceptado
        self.width_ref, self.n_good = None, 0
        self.pending = None         # candidato sin guia esperando confirmacion
        self.last_out = None        # ultimo carril suavizado reportado
        self._da = None
        self.how = "-"              # prev | self | hold | none | ancho | rumbo | soporte | area | confirma | off

    # ---- memoria de LINEAS (puentea los huecos de las discontinuas entre cuadros) ----
    def _update_memory(self, lines):
        """Una linea del piso (y = c + m x) NO cambia cuando el auto avanza: si hace 3 cuadros se vio una raya, la linea
        sigue ahi aunque en este cuadro estemos en el hueco. Se guardan las lineas vistas y se re-dibujan hasta `line_memory` cuadros."""
        seen = set()
        for c, m, lo, hi in lines:
            best = None
            for j, e in enumerate(self.mem):
                if abs((c + m * 8.0) - (e["c"] + e["m"] * 8.0)) < 0.35 and abs(m - e["m"]) < 0.08 and j not in seen:
                    best = j; break
            if best is None:
                self.mem.append(dict(c=c, m=m, hits=1, age=0)); seen.add(len(self.mem) - 1)
            else:
                e = self.mem[best]
                e["c"], e["m"], e["hits"], e["age"] = 0.5 * e["c"] + 0.5 * c, 0.5 * e["m"] + 0.5 * m, e["hits"] + 1, 0
                seen.add(best)
        for j, e in enumerate(self.mem):
            if j not in seen:
                e["age"] += 1
        self.mem = [e for e in self.mem if e["age"] <= self.line_memory][:12]

    def _is_remembered(self, line):
        c, m = line
        return any(abs((c + m * 8.0) - (e["c"] + e["m"] * 8.0)) < 0.4 for e in self.remembered)

    # ---- validaciones ----
    def _support_ok(self, lane, used, m_clean, cam):
        vs, us = np.nonzero((used > 0) & (m_clean > 0))
        if len(vs) < self.min_support:
            return False
        x, y = _ground(us.astype(float), vs.astype(float), cam)
        lft, rgt = lines_from_lane(lane)
        dl, dr = np.abs(y - (lft[0] + lft[1] * x)), np.abs(y - (rgt[0] + rgt[1] * x))
        okl = int((dl < 0.4).sum()) >= self.min_support or self._is_remembered(lft)
        okr = int((dr < 0.4).sum()) >= self.min_support or self._is_remembered(rgt)
        return okl and okr and int(((dl < 0.4) | (dr < 0.4)).sum()) >= self.min_support

    def _interior_ok(self, lane, cam, da, min_frac=0.7):
        """El centro del carril, 5-20 m adelante, debe caer en el AREA TRANSITABLE (YOLOPv2). Si no, las 'lineas' son otra cosa."""
        if da is None or int(da.sum()) < 5000:          # sin area (o la red fallo en este cuadro): no se opina
            return True
        x = np.linspace(5.0, 20.0, 12)
        y = -lane["lateral_error_m"] - math.tan(lane["heading_error_rad"]) * x
        u = np.round(cam.cx - y * cam.f / x).astype(int)
        v = np.round(cam.cy + cam.f * cam.height_m / x).astype(int)
        ok = (u >= 0) & (u < da.shape[1]) & (v >= 0) & (v < da.shape[0])
        if not ok.any():
            return True
        return float((da[v[ok], u[ok]] > 0).mean()) >= min_frac

    def _reject(self, lane, used, m_clean, cam):
        if not (self.width_range[0] <= lane["lane_width_m"] <= self.width_range[1]):
            return "ancho"
        if self.n_good >= 8 and self.width_ref is not None and abs(lane["lane_width_m"] - self.width_ref) > self.width_tol:
            return "ancho"                      # el carril no cambia de ancho de un cuadro a otro: es otra cosa
        if self.prev is not None and self.miss <= self.guide_frames and \
                abs(lane["heading_error_rad"] - self.prev["heading_error_rad"]) > self.max_psi_jump:
            return "rumbo"
        if self.gate and not self._support_ok(lane, used, m_clean, cam):
            return "soporte"
        if not self._interior_ok(lane, cam, self._da):
            return "area"
        return None

    def update(self, frame, mask, cam, drivable=None):
        """drivable: area transitable (HxW, 1 = transitable) de YOLOPv2, o None. Con ella 'asfalto' ya no se adivina por
        color: es la de la red, y ademas el carril debe quedar dentro de ella."""
        if drivable is not None and int(drivable.sum()) < 5000:
            drivable = None                              # la red no dio area en este cuadro: se usa el modelo por color
        self._da = drivable
        if drivable is not None:
            road = drivable > 0
        else:
            road = road_model(frame, cam) if self.road_check else None
        m_clean = clean_mask(mask, cam, self.hood, self.min_area, self.shape_filter, road, veh_suppress=self.veh_suppress)
        m0 = m_clean
        self.remembered = []
        if self.merge:
            m0, seen_lines = merge_dashes(m_clean, cam, self.hood, extend_m=self.extend_m)   # rayas discontinuas -> una linea
            if self.line_memory > 0:
                self._update_memory(seen_lines)
                for e in self.mem:                                       # lineas vistas >=3 veces que hoy no se ven: se re-dibujan
                    if e["age"] > 0 and e["hits"] >= 3:
                        draw_ground_line(m0, cam, e["c"], e["m"], 4.0, 18.0)
                        self.remembered.append(e)
                if self.hood is not None:
                    m0[self.hood > 0] = 0
        lane, used, how = None, m0, "none"
        guided = self.prev is not None and self.miss <= self.guide_frames
        if not self.gate:
            lane, how = lane_from_mask(m0, cam), "off"
        else:
            if guided:
                tol = min(self.tol_prev + 0.05 * self.miss, 1.0)        # mas tiempo perdido => mas holgura
                m1 = gate_mask(m0, cam, lines_from_lane(self.prev), tol)
                l1 = lane_from_mask(m1, cam)
                if l1["valid"]:
                    lane, used, how = l1, m1, "prev"
            if lane is None:
                left, right = self_boundaries(m0, cam)
                m2 = gate_mask(m0, cam, (left, right), self.tol_self)
                l2 = lane_from_mask(m2, cam)
                if l2["valid"]:
                    lane, used, how = l2, m2, "self"
                    if guided and abs(l2["lateral_error_m"] - self.prev["lateral_error_m"]) > 0.8:
                        lane, how = None, "rumbo"                       # salto lateral imposible respecto a la guia
        if lane is not None and lane["valid"]:
            why = self._reject(lane, used, m_clean, cam) if self.gate else None
            if why is None and how == "self" and not guided:
                pn = self.pending                                         # sin guia: confirmar en 2 cuadros seguidos
                self.pending = dict(lane)
                if not (pn is not None and abs(pn["lateral_error_m"] - lane["lateral_error_m"]) < 0.5
                        and abs(pn["lane_width_m"] - lane["lane_width_m"]) < 0.5):
                    why = "confirma"
            if why is not None:
                lane, how = None, why
        else:
            lane = None
        if lane is not None:                                              # aceptado
            self.miss, self.pending = 0, (self.pending if how == "self" else None)
            self.prev = dict(lane)
            self.width_ref = lane["lane_width_m"] if self.width_ref is None else 0.9 * self.width_ref + 0.1 * lane["lane_width_m"]
            self.n_good += 1
            self.how = how
            self.last_out = self.smoother.update(lane)
            return used, self.last_out
        self.miss += 1                                                    # perdido en este cuadro
        if self.miss > self.guide_frames:
            self.prev, self.width_ref, self.n_good, self.pending = None, None, 0, None
        if self.last_out is not None and self.miss <= self.hold_frames:   # retener el ultimo carril bueno un instante
            self.how = "hold"
            held = dict(self.last_out); held["confidence"] = held.get("confidence", 1.0) * 0.5
            return np.zeros_like(m0), held
        self.how = how if how not in ("prev", "self") else "none"
        self.smoother.update(dict(valid=False))
        self.last_out = None
        return used, dict(valid=False, lateral_error_m=0.0, heading_error_rad=0.0, curvature_1pm=0.0,
                          lane_width_m=3.5, confidence=0.0)


# --------------------------------------------------------------- suavizado ----
class LaneSmoother:
    """EMA sobre e_y, e_psi, ancho y curvatura + descarte de saltos imposibles entre cuadros.
    alpha = peso de la medicion nueva (0 = sin suavizado). Al perder el carril se reinicia (no inventa nada)."""

    KEYS = ("lateral_error_m", "heading_error_rad", "lane_width_m", "curvature_1pm")

    def __init__(self, alpha=0.5, max_jump_m=1.0, max_rejects=3):
        self.alpha, self.max_jump, self.max_rejects = alpha, max_jump_m, max_rejects
        self.prev, self.rej = None, 0

    def update(self, lane):
        if self.alpha <= 0 or not lane["valid"]:
            self.prev, self.rej = None, 0
            return lane
        if self.prev is None:
            self.prev = dict(lane)
            return lane
        if abs(lane["lateral_error_m"] - self.prev["lateral_error_m"]) > self.max_jump and self.rej < self.max_rejects:
            self.rej += 1                  # salto imposible a 10 Hz: se ignora esta medicion
            return dict(self.prev)
        self.rej = 0
        out = dict(lane)
        for k in self.KEYS:
            out[k] = self.alpha * lane[k] + (1 - self.alpha) * self.prev[k]
        self.prev = out
        return out


# ------------------------------------------------------------ presentacion ----
class StateDebouncer:
    """El estado MOSTRADO solo cambia cuando el nuevo estado se mantiene `min_frames` cuadros seguidos."""

    def __init__(self, min_frames=3):
        self.min_frames, self.shown, self.cand, self.n = max(1, min_frames), None, None, 0

    def update(self, raw):
        """Devuelve True si el estado mostrado cambio en este cuadro."""
        if self.shown is None:
            self.shown = raw
            return False
        if raw == self.shown:
            self.cand, self.n = None, 0
            return False
        self.n = self.n + 1 if raw == self.cand else 1
        self.cand = raw
        if self.n >= self.min_frames:
            self.shown, self.cand, self.n = raw, None, 0
            return True
        return False


def lean_side(e_y, prev=None, deadband=0.10):
    """Lado del carril hacia el que esta cargado el auto, con histeresis para que no parpadee en el centro."""
    if prev in ("IZQUIERDA", "DERECHA"):
        if abs(e_y) < deadband * 0.6:
            return "CENTRADO"
        return "IZQUIERDA" if e_y > 0 else "DERECHA"
    if e_y > deadband:
        return "IZQUIERDA"
    if e_y < -deadband:
        return "DERECHA"
    return "CENTRADO"


def lean_text(side, e_y):
    if side is None:
        return "carril no detectado"
    if side == "CENTRADO":
        return f"centrado ({abs(e_y):.2f} m)"
    return f"cargado a la {side} {abs(e_y):.2f} m"


def steer_text(steer_rad):
    """Convencion del proyecto: steer > 0 = a la izquierda."""
    d = math.degrees(steer_rad)
    if abs(d) < 0.5:
        return "sin correccion"
    return f"corrige a la {'IZQUIERDA' if d > 0 else 'DERECHA'} {abs(d):.1f}°"