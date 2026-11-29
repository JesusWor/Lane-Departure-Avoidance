"""Pruebas de fantastico_objects.py SIN el bag real: objetos falsos + un .mcap sintetico con mensajes ROS 2.

OJO: el .mcap sintetico usa un subconjunto de los campos de autoware_perception_msgs/TrackedObjects (los que lee el
parser). Prueba la tuberia (parseo, hits, sincronizacion, conversion), NO que tu bag real tenga esos mismos campos:
para eso corre `python fantastico_objects.py inspect <split>.mcap` con tus datos.
"""
import math
import os
import tempfile
from types import SimpleNamespace as NS

from fantastico_objects import BagTracks, FeedConfig, match_objects, parse_track, quat_yaw, to_lda

ok_all = True


def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")


def fake(uuid=b"\x01\x02\x03\x04" + b"\x00" * 12, x=20.0, y=3.5, yaw=0.0, lx=10.0, ly=0.0, dx=4.5, dy=1.9, prob=0.9, label=1):
    q = NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    return NS(object_id=NS(uuid=list(uuid)), existence_probability=prob,
              classification=[NS(label=0, probability=0.1), NS(label=label, probability=0.8)],
              kinematics=NS(pose_with_covariance=NS(pose=NS(position=NS(x=x, y=y, z=0.0), orientation=q)),
                            twist_with_covariance=NS(twist=NS(linear=NS(x=lx, y=ly, z=0.0)))),
              shape=NS(dimensions=NS(x=dx, y=dy, z=1.6)))


cfg = FeedConfig()
r = parse_track(fake())
check("parse: id, x, y, clase de mayor probabilidad", r and r["x"] == 20.0 and r["y"] == 3.5 and r["label"] == 1 and r["id"] == 0x04030201)
check("parse: objeto incompleto -> None", parse_track(NS(nada=1)) is None)
check("quat_yaw 90 grados", abs(quat_yaw(NS(x=0, y=0, z=math.sin(math.pi / 4), w=math.cos(math.pi / 4))) - math.pi / 2) < 1e-9)

r["hits"] = 5
o = to_lda(r, ego_speed=12.0, cfg=cfg)
check("absoluta: vx_rel = 10 - 12 = -2", abs(o["vx_rel_mps"] + 2.0) < 1e-9)
check("valido con prob 0.9 y 5 cuadros", o["valid"])
check("largo/ancho sin rotar = dim_x/dim_y", abs(o["length_m"] - 4.5) < 1e-9 and abs(o["width_m"] - 1.9) < 1e-9)
check("sin velocidad del ego -> invalido (no se adivina)", not to_lda(r, None, cfg)["valid"])
check("relativa: vx_rel = twist", abs(to_lda(r, 12.0, FeedConfig(vel_mode="relative"))["vx_rel_mps"] - 10.0) < 1e-9)

rr = parse_track(fake(yaw=math.pi / 2, dx=4.5, dy=1.9)); rr["hits"] = 5
oo = to_lda(rr, 0.0, cfg)
check("auto cruzado (yaw 90): largo ~1.9 y ancho ~4.5", abs(oo["length_m"] - 1.9) < 1e-6 and abs(oo["width_m"] - 4.5) < 1e-6)
rv = parse_track(fake(yaw=math.pi / 2, lx=5.0, ly=0.0)); rv["hits"] = 5
check("twist en marco del objeto rotado 90: vx(ego)=0 -> vx_rel=-ego", abs(to_lda(rv, 3.0, cfg)["vx_rel_mps"] + 3.0) < 1e-9)
check("twist en marco 'ego': se usa tal cual", abs(to_lda(rv, 3.0, FeedConfig(twist_frame="ego"))["vx_rel_mps"] - 2.0) < 1e-9)

young = dict(r, hits=1)
check("track de 1 cuadro -> invalido (como SimpleTracker)", not to_lda(young, 12.0, cfg)["valid"])
check("probabilidad baja -> invalido", not to_lda(dict(r, prob=0.1), 12.0, cfg)["valid"])
check("NaN -> invalido", not to_lda(dict(r, x=float("nan")), 12.0, cfg)["valid"])
check("ego-center-x se resta de x", abs(to_lda(r, 12.0, FeedConfig(ego_center_x=1.45))["x_m"] - (20.0 - 1.45)) < 1e-9)

m = match_objects([dict(x_m=21.0, y_m=3.4, vx_rel_mps=-1.0)], [dict(x_m=20.0, y_m=3.5, vx_rel_mps=-2.0), dict(x_m=50.0, y_m=0.0, vx_rel_mps=0.0)])
check("match: error camara-ref (dx=+1, dy=-0.1, dvx=+1)", len(m) == 1 and abs(m[0][0] - 1.0) < 1e-9 and abs(m[0][1] + 0.1) < 1e-9 and abs(m[0][2] - 1.0) < 1e-9)
check("match: fuera del gate -> sin pares", match_objects([dict(x_m=90.0, y_m=0.0, vx_rel_mps=0.0)], [dict(x_m=20.0, y_m=3.5, vx_rel_mps=0.0)]) == [])

# ---------------------------------------------------------- .mcap sintetico ----
try:
    from mcap_ros2.writer import Writer as RosWriter
except Exception:
    RosWriter = None

if RosWriter is None:
    print("[SKIP] mcap_ros2.writer no disponible: pruebas con .mcap sintetico omitidas")
else:
    DEFS = """std_msgs/Header header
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
    import re
    for _n in ("TrackedObject", "UUID", "ObjectClassification", "Kinematics", "PoseWithCov", "Pose", "Vec3", "Quat",
               "TwistWithCov", "Twist", "Shape"):          # mcap_ros2 exige tipos con paquete: pkg/Tipo
        DEFS = re.sub(rf"(?m)^(MSG: )?{_n}(\[\]| |$)", rf"\1tst/{_n}\2", DEFS)
    TOPIC = "/tracking/fastpoly_smart/tracks"

    def obj_dict(uid, x, y, vx, prob=0.9):
        return dict(object_id=dict(uuid=[uid] * 16), existence_probability=prob,
                    classification=[dict(label=1, probability=0.9)],
                    kinematics=dict(pose_with_covariance=dict(pose=dict(position=dict(x=x, y=y, z=0.0), orientation=dict(x=0.0, y=0.0, z=0.0, w=1.0))),
                                    twist_with_covariance=dict(twist=dict(linear=dict(x=vx, y=0.0, z=0.0)))),
                    shape=dict(dimensions=dict(x=4.5, y=1.9, z=1.6)))

    path = os.path.join(tempfile.mkdtemp(), "tracks.mcap")
    t0 = 1_700_000_000_000_000_000
    with open(path, "wb") as fh:
        w = RosWriter(fh)
        schema = w.register_msgdef("autoware_perception_msgs/msg/TrackedObjects", DEFS)
        for k in range(8):                                          # 10 Hz; el track 7 solo aparece desde k=4 (hits)
            ns = t0 + k * 100_000_000
            objs = [obj_dict(1, 20.0 - 0.2 * k, 3.5, 10.0)]
            if k >= 4:
                objs.append(obj_dict(7, 40.0, -3.5, 12.0))
            w.write_message(TOPIC, schema, dict(header=dict(stamp=dict(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="base_footprint"), objects=objs),
                            log_time=ns + 30_000_000, publish_time=ns + 30_000_000)   # log_time = stamp + 30 ms de retardo
        w.finish()

    feed = BagTracks(path, FeedConfig())
    check("mcap: 8 mensajes de tracks precargados, frame base_footprint", len(feed) == 8 and feed.frame_id == "base_footprint")
    objs, ok, age = feed.at(t0 + 7 * 100_000_000 + 20_000_000, ego_speed=12.0)    # cuadro de camara 20 ms despues del stamp
    check("at(): 2 objetos, fuente valida, edad ~20 ms", ok and len(objs) == 2 and abs(age - 0.020) < 1e-6)
    by = {o["id"]: o for o in objs}
    check("at(): track viejo valido (8 cuadros) y track nuevo valido (4 cuadros >= 3)", by[0x01010101]["valid"] and by[0x07070707]["valid"])
    objs3, _, _ = feed.at(t0 + 4 * 100_000_000, 12.0)
    new = [o for o in objs3 if o["id"] == 0x07070707][0]
    check("at(): track de 1 cuadro (k=4) -> invalido", not new["valid"])
    check("at(): vx_rel = 10 - 12 = -2", abs(by[0x01010101]["vx_rel_mps"] + 2.0) < 1e-9)
    _, ok2, age2 = feed.at(t0 + 5_000_000_000, 12.0)
    check("at(): cuadro sin tracks cercanos (5 s) -> objects_valid=False", not ok2 and age2 > 1.0)
    empty = BagTracks(path, FeedConfig(topic="/no/existe"))
    check("topic inexistente: 0 mensajes y objects_valid=False", len(empty) == 0 and empty.at(t0, 1.0)[1] is False)

print("\n" + ("TODO OK" if ok_all else "HAY FALLOS"))
raise SystemExit(0 if ok_all else 1)
