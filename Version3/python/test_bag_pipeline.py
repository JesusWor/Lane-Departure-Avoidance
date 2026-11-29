"""Prueba de INTEGRACION sin el carro: bag sintetico (camara con carril dibujado + velocidad + tracks) ->
run_clips.py --objects bag -> automata C++ -> TRUE/FALSE del cambio de carril.

Necesita: automaton compilado (automaton/build/lda_automaton), opencv, mcap-ros2-support.
Es un bag SINTETICO con campos de Autoware reconstruidos: valida la tuberia de punta a punta, no tu bag real.

    python test_bag_pipeline.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    from mcap_ros2.writer import Writer
except Exception:
    print("[SKIP] mcap_ros2.writer no disponible")
    sys.exit(0)

HERE = Path(__file__).resolve().parent
if not any((HERE.parent / "automaton" / "build" / n).exists() for n in ("lda_automaton", "lda_automaton.exe")):
    print("[SKIP] compila primero el automata (cmake -S automaton -B automaton/build && cmake --build automaton/build)")
    sys.exit(0)

QUAL = ("TrackedObject", "UUID", "ObjectClassification", "Kinematics", "PoseWithCov", "Pose", "Vec3", "Quat", "TwistWithCov", "Twist", "Shape")
HDR = """std_msgs/Header header
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
IMG_DEFS = "std_msgs/Header header\nstring format\nuint8[] data\n" + HDR.split("\n", 1)[1]
TRACK_DEFS = """std_msgs/Header header
TrackedObject[] objects
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: TrackedObject
UUID object_id
float32 existence_probability
ObjectClassification[] classification
Kinematics kinematics
Shape shape
================================================================================
MSG: UUID
uint8[16] uuid
================================================================================
MSG: ObjectClassification
uint8 label
float32 probability
================================================================================
MSG: Kinematics
PoseWithCov pose_with_covariance
TwistWithCov twist_with_covariance
================================================================================
MSG: PoseWithCov
Pose pose
================================================================================
MSG: Pose
Vec3 position
Quat orientation
================================================================================
MSG: Vec3
float64 x
float64 y
float64 z
================================================================================
MSG: Quat
float64 x
float64 y
float64 z
float64 w
================================================================================
MSG: TwistWithCov
Twist twist
================================================================================
MSG: Twist
Vec3 linear
================================================================================
MSG: Shape
Vec3 dimensions
"""
for n in QUAL:
    TRACK_DEFS = re.sub(rf"(?m)^(MSG: )?{n}(\[\]| |$)", rf"\1tst/{n}\2", TRACK_DEFS)

EGO_V = 15.0          # m/s
W, H, F, CX, CY, CAMH = 1280, 800, 640.0, 640.0, 400.0, 1.4   # lienzo 1280x800 = 1920x1200 reducido (como el ZED X real)


def road_image():
    img = np.full((H, W, 3), 70, np.uint8)
    img[:int(CY), :] = (200, 180, 160)                                  # cielo
    proj = lambda x, y: (int(CX - y * F / x), int(CY + F * CAMH / x))
    for y in (-1.75, 1.75):                                             # lineas del carril propio (ancho 3.5 m)
        pts = np.array([proj(x, y) for x in np.linspace(5.5, 60, 60)], np.int32)
        cv2.polylines(img, [pts], False, (255, 255, 255), 6)
    img = cv2.resize(img, (1920, 1200), interpolation=cv2.INTER_LINEAR)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def track(uid, x, y, vx):
    return dict(object_id=dict(uuid=[uid] * 16), existence_probability=0.9, classification=[dict(label=1, probability=0.9)],
                kinematics=dict(pose_with_covariance=dict(pose=dict(position=dict(x=x, y=y, z=0.0), orientation=dict(x=0.0, y=0.0, z=0.0, w=1.0))),
                                twist_with_covariance=dict(twist=dict(linear=dict(x=vx, y=0.0, z=0.0)))),
                shape=dict(dimensions=dict(x=4.5, y=1.9, z=1.6)))


def make_bag(d: Path, cars, track_shift_s=0.0, n=60):
    """cars: lista de (id, x0, y, v_abs). Posicion relativa: x(t) = x0 + (v_abs - EGO_V) * t."""
    d.mkdir(parents=True, exist_ok=True)
    jpg = road_image()
    t0 = 1_700_000_000_000_000_000
    with open(d / "synthetic.mcap", "wb") as fh:
        w = Writer(fh)
        s_img = w.register_msgdef("sensor_msgs/msg/CompressedImage", IMG_DEFS)
        s_spd = w.register_msgdef("std_msgs/msg/Float32", "float32 data\n")
        s_trk = w.register_msgdef("autoware_perception_msgs/msg/TrackedObjects", TRACK_DEFS)
        for k in range(n):
            ns = t0 + k * 100_000_000
            hdr = dict(stamp=dict(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="cam")
            w.write_message("/zed_x_front/left/image_color/compressed", s_img, dict(header=hdr, format="jpeg", data=list(jpg)), log_time=ns, publish_time=ns)
            w.write_message("/spdg/vehicle_speed", s_spd, dict(data=EGO_V * 3.6), log_time=ns, publish_time=ns)
            if cars is not None:
                tn = ns + int(track_shift_s * 1e9)
                objs = [track(i, x0 + (v - EGO_V) * k * 0.1, y, v) for i, x0, y, v in cars]
                w.write_message("/tracking/fastpoly_smart/tracks", s_trk,
                                dict(header=dict(stamp=dict(sec=tn // 10**9, nanosec=tn % 10**9), frame_id="base_footprint"), objects=objs),
                                log_time=ns + 20_000_000, publish_time=ns + 20_000_000)
        w.finish()


def run(d: Path, *extra):
    cmd = [sys.executable, str(HERE / "run_clips.py"), str(d), "--request", "LEFT", "--request-at", "2.0", "--no-color",
           "--lc-confirm", "3", "--timeout", "3.0"] + list(extra)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    txt = out.stdout + out.stderr
    m = re.search(r"cambio de carril: TRUE en (\d+) de (\d+)", txt)
    lv = re.search(r"carril valido (\d+)%", txt)
    ob = re.search(r"sin fuente valida en (\d+) de (\d+)", txt)
    return txt, (int(m.group(1)), int(m.group(2))) if m else None, int(lv.group(1)) if lv else None, (int(ob.group(1)), int(ob.group(2))) if ob else None


ok_all = True


def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")


tmp = Path(tempfile.mkdtemp())
base = ("--mode", "classic", "--objects", "bag")

make_bag(tmp / "libre", cars=[(5, 60.0, -3.5, 15.0)])                   # solo un auto en el carril DERECHO
txt, lc, lv, ob = run(tmp / "libre", *base)
check("sintetico: el carril sintetico se detecta valido (>=60% de cuadros)", lv is not None and lv >= 60, f"({lv}%)")
check("carril izquierdo libre -> TRUE en la mayoria de cuadros con solicitud", lc and lc[1] > 0 and lc[0] >= 0.6 * lc[1], f"({lc})")

make_bag(tmp / "bloqueado", cars=[(5, 60.0, -3.5, 15.0), (6, 12.0, 3.5, 15.0)])   # auto en el carril izquierdo a 12 m, misma velocidad
txt, lc, lv, ob = run(tmp / "bloqueado", *base)
check("auto a 12 m en el carril izquierdo -> FALSE siempre", lc is not None and lc[0] == 0 and lc[1] > 0, f"({lc})")

make_bag(tmp / "cercandose", cars=[(6, -45.0, 3.5, 25.0)])              # viene por atras a +10 m/s: TTC 2 s al pedir el cambio (t=2 s)
txt, lc, lv, ob = run(tmp / "cercandose", *base)
check("auto trasero que se acerca rapido por el carril izquierdo -> FALSE", lc is not None and lc[1] > 0 and lc[0] == 0, f"({lc})")

make_bag(tmp / "desfasado", cars=[], track_shift_s=20.0)                # tracks con 20 s de desfase: fuera de tolerancia en todo el bag
txt, lc, lv, ob = run(tmp / "desfasado", *base)
check("tracks desfasados 20 s (sin fuente valida) -> FALSE y se reporta", lc is not None and lc[0] == 0 and ob and ob[0] == ob[1], f"({lc}, {ob})")

make_bag(tmp / "camara", cars=None)
txt, lc, lv, ob = run(tmp / "camara", "--mode", "classic")             # classic + camara: no hay detector
check("classic sin lista de objetos -> FALSE (antes daba TRUE por 'carril vacio')", lc is not None and lc[0] == 0 and lc[1] > 0, f"({lc})")

print("\n" + ("TODO OK" if ok_all else "HAY FALLOS"))
if not ok_all:
    print("\n--- ultima salida de run_clips (para depurar) ---\n" + txt[-3000:])
sys.exit(0 if ok_all else 1)
