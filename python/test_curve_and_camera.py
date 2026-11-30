"""Pruebas de (1) memoria del punto ciego del SimpleTracker y (2) curvatura sin sesgo y simetrica (izq/der).
Parte 1 es rapida; parte 2 corre el estimador completo (tarda ~1-2 min)."""
import math
import sys
import numpy as np
from perception import SimpleTracker, boxes_to_positions, CameraModel

ok_all = True
def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")

# ------------------------------------------------------------------ 1) memoria del punto ciego ----
def pass_by(memory_s, n=140, x0=30.0, vx=-4.0, blind=6.0, dt=0.1):
    """Un auto del carril izquierdo que el ego rebasa: la camara lo ve mientras x >= blind; despues va al costado/atras."""
    trk, rows = SimpleTracker(memory_s=memory_s), []
    for k in range(n):
        t = k * dt
        x = x0 + vx * t
        dets = [dict(x_m=x, y_m=3.5, conf=0.9)] if x >= blind else []
        objs = trk.update(dets, t)
        rows.append((t, x, objs))
    return rows

rows = pass_by(4.0)
t_lost = next(t for t, x, o in rows if x < 6.0)
beside = [(t, x, o) for t, x, o in rows if 6.0 > x >= -10.0 and t - t_lost <= 3.9]
check("memoria: el auto rebasado sigue en la lista mientras esta al costado/atras", all(len(o) == 1 for _, _, o in beside), f"({len(beside)} cuadros)")
check("memoria: su posicion extrapolada sigue a la real (< 1 m)", all(abs(o[0]["x_m"] - x) < 1.0 for _, x, o in beside if o))
check("memoria: marcado como 'camera-memory', valido y con y correcta", all(o[0]["source"] == "camera-memory" and o[0]["valid"] and abs(o[0]["y_m"] - 3.5) < 1e-9 for _, _, o in beside if o))
last_t = max(t for t, x, o in rows if o)
check("memoria: se olvida despues de memory_s (4 s)", 3.5 <= last_t - t_lost <= 4.3, f"({last_t - t_lost:.1f} s)")
rows0 = pass_by(0.0)
check("sin memoria (0) el auto desaparece al salir de la vista (comportamiento original)", all(len(o) == 0 for t, x, o in rows0 if x < 6.0 and t - t_lost > 0.6))

# parpadeo en zona visible: sin salida durante el hueco, mismo id al volver
trk, ids = SimpleTracker(memory_s=4.0), []
for k in range(40):
    t = k * 0.1
    dets = [] if 20 <= k < 23 else [dict(x_m=30.0 - 1.0 * t, y_m=3.5, conf=0.9)]
    o = trk.update(dets, t)
    if o: ids.append(o[0]["id"])
    if 20 <= k < 23:
        check("parpadeo en zona visible (hueco de 0.3 s): no se inventa un objeto", len(o) == 0) if k == 21 else None
check("parpadeo: el track conserva el mismo id al volver", len(set(ids)) == 1)

# un track sin confirmar no se recuerda
trk = SimpleTracker(memory_s=4.0)
for k in range(2):
    trk.update([dict(x_m=5.0, y_m=3.5, conf=0.9)], k * 0.1)
check("track sin confirmar (2 observaciones) no entra a la memoria", len(trk.update([], 0.3)) == 0 and len([1 for _ in range(6) if trk.update([], 0.4 + _ * 0.1)]) == 0)

# tras un hueco en la zona ciega, la deteccion se asocia a la posicion PREDICHA (la ultima vista queda a 4 m = justo la compuerta)
trk = SimpleTracker(memory_s=4.0)
for k in range(10):
    o = trk.update([dict(x_m=12.5 - 4.0 * k * 0.1, y_m=3.5, conf=0.9)], k * 0.1)
tid = o[0]["id"]                                           # ultima vista: x = 12.5 - 3.6 = 8.9 m, vx = -4 m/s
for k in range(10, 20):
    trk.update([], k * 0.1)                                # 1 s sin verlo (zona ciega desde x_pred <= 8 m)
o = trk.update([dict(x_m=8.9 - 4.0 * 1.1, y_m=3.5, conf=0.9)], 2.0)      # reaparece donde se predijo (4.5 m): a 4.4 m de la ultima vista
check("tras un hueco, la deteccion se asocia a la posicion predicha (mismo id)", len(o) == 1 and o[0]["id"] == tid and o[0]["source"] == "camera")

# posiciones: centro del auto y offsets de la camara
cam = CameraModel(1280, 720, 90.0, 1.4)
u, vb = cam.cx - cam.f * 0.5 / 20.0, cam.cy + cam.f * cam.height_m / 20.0            # auto a 20 m (trasera), 0.5 m a la IZQUIERDA del eje
p0 = boxes_to_positions([(u - 30, vb - 60, u + 30, vb, 0.9)], cam)[0]
p1 = boxes_to_positions([(u - 30, vb - 60, u + 30, vb, 0.9)], cam, cam_x=0.3, cam_y=0.19, obj_len=4.5)[0]
check("boxes_to_positions: sin argumentos = comportamiento original", abs(p0["x_m"] - 20.0) < 0.05 and abs(p0["y_m"] - 0.5) < 0.05)
check("boxes_to_positions: centro del auto (+L/2) y offsets de la camara", abs(p1["x_m"] - (20.0 + 2.25 + 0.3)) < 0.05 and abs(p1["y_m"] - (0.5 + 0.19)) < 0.05)

if "--solo-camara" in sys.argv:
    print("\nTODO OK" if ok_all else "\nHAY FALLAS"); sys.exit(0 if ok_all else 1)

# ------------------------------------------------------------------ 2) curvatura sin sesgo y simetrica ----
import lane_model
from synth_world import World, CAM
from lane_model import LaneEstimator

def run_bias(kappa, bias, debias, n=250):
    """Mundo con curvatura real `kappa` y un SESGO sistematico `bias` (1/m) inyectado en las marcas (como el visto en el rosbag)."""
    orig = lane_model.marking_measurement
    def biased(*a, **k):
        m = orig(*a, **k)
        if m is not None:
            m = dict(m); m["th"] = m["th"].copy(); m["th"][2] += bias / 2.0          # k = 2*a2
        return m
    est, world, ks = LaneEstimator(debias=debias), (World(curv=((0.0, kappa),)) if kappa else World()), []
    lane_model.marking_measurement = biased
    try:
        for i in range(n):
            frame, mask, boxes = world.render()
            _, lane = est.update(frame, mask, [], CAM, world.t, world.v, world.yaw_rate())
            if i >= n - 100 and lane["valid"]:
                ks.append(lane["curvature_1pm"])
            world.step()
    finally:
        lane_model.marking_measurement = orig
    return float(np.mean(ks)) if ks else float("nan")

B = 0.008
cases = {}
for name, kap, bias, deb in (("recta, sesgo a la derecha, SIN de-sesgo", 0.0, -B, False), ("recta, sesgo a la derecha", 0.0, -B, True),
                              ("recta, sesgo a la izquierda", 0.0, +B, True), ("curva izq real + sesgo derecha", 1 / 150, -B, True),
                              ("curva der real + sesgo izquierda", -1 / 150, +B, True)):
    cases[name] = run_bias(kap, bias, deb)
    print(f"   {name:<42s} k medida = {cases[name]:+.5f}")
check("el sesgo inyectado SI rompe el estimador sin de-sesgo (reproduce el problema)", abs(cases["recta, sesgo a la derecha, SIN de-sesgo"] + B) < 0.002)
check("recta con sesgo a la derecha -> k ~ 0", abs(cases["recta, sesgo a la derecha"]) < 0.0025)
check("recta con sesgo a la izquierda -> k ~ 0", abs(cases["recta, sesgo a la izquierda"]) < 0.0025)
check("curva izquierda real se conserva (k ~ +1/150)", abs(cases["curva izq real + sesgo derecha"] - 1 / 150) < 0.0025)
check("curva derecha real se conserva (k ~ -1/150)", abs(cases["curva der real + sesgo izquierda"] + 1 / 150) < 0.0025)
check("SIMETRIA: curva izq y curva der dan la misma magnitud (|dif| < 0.001)",
      abs(cases["curva izq real + sesgo derecha"] + cases["curva der real + sesgo izquierda"]) < 0.001)

print("\nTODO OK" if ok_all else "\nHAY FALLAS")
sys.exit(0 if ok_all else 1)
