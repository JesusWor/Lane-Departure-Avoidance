"""Pruebas de lane_model.py contra un mundo sintetico con verdad conocida (synth_world.py). No necesita clips, CARLA ni zmq.
Cada escenario compara e_y, e_psi, curvatura y el cambio de carril contra la verdad."""
import numpy as np
from collections import Counter
from synth_world import World, CAM
from lane_model import LaneEstimator
from perception import SimpleTracker, boxes_to_positions
from clip_vision import LaneTracker

ok_all = True
def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")

def run(world, n, gyro=True, legacy=False, **kw):
    est, trk, leg = LaneEstimator(**kw), SimpleTracker(), LaneTracker(None)
    rows = []
    for _ in range(n):
        frame, mask, boxes = world.render()
        objs = trk.update(boxes_to_positions(boxes, CAM), world.t)
        _, lane = est.update(frame, mask, objs, CAM, world.t, world.v, world.yaw_rate() if gyro else None)
        ll = leg.update(frame, mask, CAM)[1] if legacy else None
        rows.append((world.t, lane, ll, world.true_lane()))
        world.step()
    return rows

def err(rows, skip, key=0, lane_i=1, name="lateral_error_m"):
    e = [r[lane_i][name] - r[3][key] for r in rows[skip:] if r[lane_i]["valid"]]
    return float(np.sqrt(np.mean(np.square(e)))) if e else float("inf"), sum(1 for r in rows[skip:] if not r[lane_i]["valid"])

rms_ey = lambda rows, skip: err(rows, skip)[0]
rms_k = lambda rows, skip: err(rows, skip, 2, 1, "curvature_1pm")[0]

# ---- marcas: recta y curvas (el modelo anterior asume recta: error grande en curva) ----
r = run(World(), 60, legacy=True)
check("recta: e_y < 3 cm", rms_ey(r, 15) < 0.03, f"({rms_ey(r, 15):.3f} m)")
for R, sg in ((150, 1), (80, -1)):
    r = run(World(curv=((0, sg / R),)), 60, legacy=True)
    leg = err(r, 15, 0, 2)[0]
    check(f"curva R={R}: e_y < 5 cm (anterior: {leg:.2f} m)", rms_ey(r, 15) < 0.05 and rms_ey(r, 15) < leg / 4, f"({rms_ey(r, 15):.3f} m)")
    check(f"curva R={R}: curvatura medida con error < 0.002 1/m (real {sg / R:+.4f})", rms_k(r, 15) < 0.002, f"({rms_k(r, 15):.4f})")
r = run(World(curv=((0, 1 / 150),)), 60, gyro=False)
check("curva sin giroscopio (con marcas): igual de bien", rms_ey(r, 15) < 0.05)

# ---- rayas discontinuas con huecos, una sola linea, ruido (guardarrail/camellon) ----
r = run(World(curv=((0, 1 / 150),), mark_drop=0.4), 60); check("rayas con 40% de huecos: e_y < 5 cm, siempre valido", rms_ey(r, 15) < 0.05 and err(r, 15)[1] == 0)
w = World(curv=((0, 1 / 150),)); w.lines = [l for l in w.lines if l[0] > 0]
r = run(w, 60); check("solo linea IZQUIERDA visible (curva): e_y < 10 cm", rms_ey(r, 15) < 0.10 and err(r, 15)[1] == 0)
w = World(curv=((0, -1 / 150),)); w.lines = [l for l in w.lines if l[0] < 0]
r = run(w, 60); check("solo linea DERECHA visible (curva): e_y < 10 cm", rms_ey(r, 15) < 0.10 and err(r, 15)[1] == 0)
w = World(curv=((0, 1 / 120),)); w.lines += [(6.0, "solid"), (-5.5, "solid")]
r = run(w, 60); check("guardarrail/camellon extra: no se confunden (e_y < 5 cm)", rms_ey(r, 15) < 0.05)

# ---- triple validacion ----
r = run(World(curv=((0, 1 / 150),), cars=((25, 0, 0.0), (45, 3.5, 0.0))), 100)
c = Counter(x[1]["lane_source"] for x in r[25:])
check("triple: M+V+R activos en la mayoria de los cuadros", c["M+V+R"] > 0.6 * sum(c.values()), str(dict(c)))
check("triple: confianza alta (>0.9) con 3 fuentes", np.median([x[1]["confidence"] for x in r[25:]]) > 0.9)

# ---- sin pintura: solo autos de adelante (+ forma de calle) ----
for name, kw, lim in (("recta", {}, 0.05), ("curva R=150 con giroscopio", dict(curv=((0, 1 / 150),)), 0.08)):
    r = run(World(no_marks=True, cars=((14, 0, 0.0), (30, 0, 0.0), (48, 3.5, 0.0)), **kw), 100)
    check(f"sin pintura, {name}: e_y < {lim} m y valido", rms_ey(r, 30) < lim and err(r, 30)[1] == 0, f"({rms_ey(r, 30):.3f} m)")
r = run(World(no_marks=True, cars=((14, 0, 0.0), (30, 0, 0.0)), curv=((0, 1 / 500),)), 100, gyro=False)
check("sin pintura, curva suave R=500 y SIN giroscopio: e_y < 0.2 m", rms_ey(r, 30) < 0.2, f"({rms_ey(r, 30):.3f} m)")
r = run(World(no_marks=True, cars=((14, 0, 0.0), (70, 3.5, -25.0), (30, -3.0, -12.0)), curv=((0, 1 / 150),)), 100)
check("trafico en contra y autos estacionados NO contaminan el carril (e_y < 0.1 m)", rms_ey(r, 30) < 0.10, f"({rms_ey(r, 30):.3f} m)")
r = run(World(no_marks=True, cars=((14, 0, 0.0), (30, 0, 0.0)), curv=((0, 1 / 150),)), 100, gyro=False)
check("sin pintura + curva cerrada + sin giroscopio: confianza BAJA (no finge certeza)",
      np.median([x[1]["confidence"] for x in r[30:] if x[1]["valid"]] or [0]) <= 0.45)

# ---- cambio de carril ----
for name, kw in (("recta", {}), ("curva R=200", dict(curv=((0, 1 / 200),)))):
    w = World(lane_change=(90, 60, +1), cars=((30, 0, 0.0),), **kw); r = run(w, 140)
    t_true = next(r[i][0] for i in range(1, len(r)) if r[i][3][4] != r[i - 1][3][4])
    t_mov = next((x[0] for x in r if x[1]["lane_event"].startswith("MOVING_LEFT")), None)
    t_det = next((x[0] for x in r if x[1]["lane_event"] == "CHANGED_LEFT"), None)
    check(f"cambio a la izquierda ({name}): aviso MOVING antes del cruce", t_mov is not None and t_mov < t_true - 0.8, f"(MOVING {t_mov:.1f} s, cruce {t_true:.1f} s)")
    check(f"cambio a la izquierda ({name}): CAMBIO detectado a <= 0.2 s del cruce", t_det is not None and abs(t_det - t_true) <= 0.2 + 1e-6, f"(detectado {t_det}, cruce {t_true:.1f} s)")
    bad = sum(1 for x in r[15:] if x[1]["valid"] and abs(x[1]["lateral_error_m"] - x[3][0]) > 0.5)
    check(f"cambio de carril ({name}): a lo mas 2 cuadros con error > 0.5 m (el cruce mismo)", bad <= 2, f"({bad})")
    check(f"cambio de carril ({name}): sin falsos CHANGED", sum(1 for x in r if x[1]["lane_event"] == "CHANGED_LEFT" and x[0] > t_det + 1.2) == 0)
w = World(lane_change=(90, 60, -1), cars=((30, 0, 0.0),)); w.lines = [(-1.5 * w.w, "solid"), (-w.w / 2, "dashed"), (w.w / 2, "dashed"), (1.5 * w.w, "solid")]
r = run(w, 140)
t_true = next(r[i][0] for i in range(1, len(r)) if r[i][3][4] != r[i - 1][3][4])
t_det = next((x[0] for x in r if x[1]["lane_event"] == "CHANGED_RIGHT"), None)
check("cambio a la derecha: CAMBIO detectado a <= 0.2 s del cruce", t_det is not None and abs(t_det - t_true) <= 0.2 + 1e-6, f"({t_det}, cruce {t_true:.1f} s)")
r = run(World(curv=((0, 1 / 150),)), 100)
check("sin maniobra: ningun evento de cambio de carril", all(x[1]["lane_event"] == "NONE" for x in r))

# ---- regresion del rosbag: 3+ mediciones M basura seguidas NO deben re-enganchar el filtro ni fabricar un cambio de carril ----
import lane_model
def run_inject(world, n, k0, k1):
    est, trk = LaneEstimator(), SimpleTracker()
    orig, rows = lane_model.marking_measurement, []
    junk = dict(src="M", th=np.array([-3.7, 0.579, 0.0, 3.5]), idx=[0, 1, 2, 3], R=np.diag(np.array([0.05, 0.02, 0.002, 0.1]) ** 2), mode="both", x_lo=6.0, x_hi=40.0, n=200, rms=0.05)
    try:
        for i in range(n):
            lane_model.marking_measurement = (lambda *a, **k: dict(junk, th=junk["th"].copy())) if k0 <= i < k1 else orig
            frame, mask, boxes = world.render()
            objs = trk.update(boxes_to_positions(boxes, CAM), world.t)
            _, lane = est.update(frame, mask, objs, CAM, world.t, world.v, world.yaw_rate())
            rows.append((world.t, lane, None, world.true_lane()))
            world.step()
    finally:
        lane_model.marking_measurement = orig
    return rows
rj = run_inject(World(), 80, 40, 48)
check("mediciones M basura x8: ningun CHANGED falso", all(not x[1]["lane_event"].startswith("CHANGED") for x in rj))
bad = [x for x in rj[20:] if x[1]["valid"] and abs(x[1]["lateral_error_m"] - x[3][0]) > 0.5]
check("mediciones M basura x8: e_y nunca se desvia > 0.5 m de la verdad mientras el carril es valido", len(bad) == 0, f"({len(bad)} cuadros)")
check("tras la basura el estimador se recupera (e_y < 0.1 m en los ultimos 20 cuadros)", err(rj, 60)[0] < 0.10, f"({err(rj, 60)[0]:.3f} m)")

# ---- salida compatible con el protocolo del C++ ----
lane = r[-1][1]
check("el dict lane conserva los campos del protocolo", all(k in lane for k in ("valid", "lateral_error_m", "heading_error_rad", "curvature_1pm", "lane_width_m", "confidence")))
check("signo de curvatura: curva a la izquierda => > 0", lane["curvature_1pm"] > 0.004)

print("\nTODO OK" if ok_all else "\nHAY FALLAS")
raise SystemExit(0 if ok_all else 1)
