import math
import os
import sys
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

if len(sys.argv) < 2:
    print("uso: python show_calib.py ..\\bags\\split0\\light_000.mcap")
    sys.exit(1)

path = sys.argv[1]
att_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "attachments")

for name in ["SN46762420.conf", "ground_calib.yaml", "zedx_cameras.yaml",
             "T_lidar_camera_zed_x_front_right.json"]:
    p = os.path.join(att_dir, name)
    print(f"\n===== {name} =====")
    print(open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else "(no existe)")

TOP = ["/spdg/vehicle_speed", "/spdg/yaw_rate", "/sbg/ekf_nav", "/lio/odometry"]
T = {k: ([], []) for k in TOP}
tf_msgs = []
with open(path, "rb") as f:
    rd = make_reader(f, decoder_factories=[DecoderFactory()])
    for _, ch, msg, dec in rd.iter_decoded_messages(topics=TOP + ["/tf_static"]):
        t = msg.log_time * 1e-9
        try:
            if ch.topic == "/tf_static":
                tf_msgs.append(dec)
                continue
            if ch.topic in ("/spdg/vehicle_speed", "/spdg/yaw_rate"):
                val = float(dec.data)
            elif ch.topic == "/sbg/ekf_nav":
                vel = getattr(dec, "velocity", None)
                if vel is not None and hasattr(vel, "x"):
                    val = math.hypot(vel.x, vel.y)
                else:
                    val = math.hypot(dec.velocity_n, dec.velocity_e)
            else:
                val = float(dec.twist.twist.angular.z)
        except Exception:
            continue
        T[ch.topic][0].append(t)
        T[ch.topic][1].append(val)


def arr(k):
    return np.array(T[k][0]), np.array(T[k][1])


print("\n===== SANIDAD DE UNIDADES =====")
ts, vs = arr("/spdg/vehicle_speed")
tg, vg = arr("/sbg/ekf_nav")
if len(ts) and len(tg):
    g = np.interp(ts, tg, vg)
    m = g > 1.0
    if m.sum() > 100:
        k = float(np.dot(g[m], vs[m]) / np.dot(g[m], g[m]))
        print(f"vehicle_speed = {k:.3f} x velocidad GNSS (m/s)   [3.6 = km/h, 1.0 = m/s]  (n={int(m.sum())})")
    else:
        print("velocidad: casi no hay tramos con GNSS > 1 m/s para comparar")

ty, wy = arr("/spdg/yaw_rate")
tl, wl = arr("/lio/odometry")
if len(ty) and len(tl):
    y = np.interp(tl, ty, wy)
    m = (np.abs(wl) < 1.0) & (np.abs(y) < 5.0)
    curv = int((np.abs(wl[m]) > 0.05).sum())
    print(f"yaw_rate: muestras con |giro odometria| > 0.05 rad/s: {curv} de {int(m.sum())}")
    print(f"yaw_rate: picos con |valor| > 3: {int((np.abs(wy) > 3).sum())} de {len(wy)}")
    if curv > 20:
        k = float(np.dot(wl[m], y[m]) / np.dot(wl[m], wl[m]))
        c = float(np.corrcoef(wl[m], y[m])[0, 1])
        print(f"yaw_rate = {k:.3f} x giro de /lio/odometry (rad/s) | correlacion {c:.3f}   "
              f"[1.0 = rad/s, 57.3 = grados/s, signo negativo = invertido]")
    else:
        print("yaw_rate: no hay curvas suficientes para estimar la escala")

print("\n===== POSICION DE CADA FRAME RESPECTO A base_footprint (/tf_static) =====")


def qmat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


edges = {}
for m in tf_msgs:
    for tr in m.transforms:
        Tm = np.eye(4)
        Tm[:3, :3] = qmat(tr.transform.rotation)
        Tm[:3, 3] = [tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z]
        edges.setdefault(tr.header.frame_id, []).append((tr.child_frame_id, Tm))
poses = {"base_footprint": np.eye(4)}
stack = ["base_footprint"]
while stack:
    p = stack.pop()
    for c, Tm in edges.get(p, []):
        if c not in poses:
            poses[c] = poses[p] @ Tm
            stack.append(c)
for name, P in sorted(poses.items()):
    print(f"{name:40s} x={P[0,3]:+.3f}  y={P[1,3]:+.3f}  z={P[2,3]:+.3f}")