"""Lista de objetos del carro (rosbag "Fantastico", MCAP) -> `objects` del protocolo LDA.

Lee /tracking/fastpoly_smart/tracks (autoware_perception_msgs/TrackedObjects, marco base_footprint,
ROS: x adelante, y izquierda = la misma convencion del automata) SIN ROS, solo `mcap` + `mcap-ros2-support`.

Uso desde run_clips.py:   --objects bag [--tracks-topic ...] [--ego-center-x ...] [--twist-frame ...] [--vel-mode ...]

Antes de confiar en los numeros, verifica los supuestos con TUS datos (no con lo que dice el README):

    python fantastico_objects.py inspect   <bag_light>/<split>.mcap
    python fantastico_objects.py check-vel <bag_light>/<split>.mcap

`inspect` lista los topics y vuelca el primer track; `check-vel` decide con los datos si la velocidad del track
es absoluta o relativa y si esta en el marco del objeto o del ego (compara contra d(x)/dt de cada track).
"""
import argparse
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_TOPIC = "/tracking/fastpoly_smart/tracks"
DEF_LENGTH, DEF_WIDTH = 4.5, 1.9


@dataclass
class FeedConfig:
    topic: str = DEFAULT_TOPIC
    ego_center_x: float = 0.0     # m: x del CENTRO del ego en base_footprint (se resta a x; ver /tf_static)
    twist_frame: str = "object"   # "object": twist en el marco del objeto (convencion Autoware) | "ego"
    vel_mode: str = "absolute"    # "absolute": velocidad respecto al suelo (se resta la del ego) | "relative"
    min_prob: float = 0.3         # existence_probability minima para `valid`
    min_hits: int = 3             # cuadros seguidos con el mismo id para `valid`
    max_dt_s: float = 0.06        # tolerancia entre el stamp del cuadro de camara y el de los tracks
    x_range: Tuple[float, float] = (-80.0, 150.0)
    max_abs_y: float = 12.0


# ------------------------------------------------------------------ parseo ----
def stamp_ns(header, fallback_ns: int = 0) -> int:
    try:
        ns = int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)
        return ns if ns > 0 else fallback_ns
    except Exception:
        return fallback_ns


def quat_yaw(q) -> float:
    x, y, z, w = (float(getattr(q, k, 0.0)) for k in "xyzw")
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _track_id(o) -> int:
    oid = getattr(o, "object_id", None)
    u = getattr(oid, "uuid", oid)
    try:
        return int.from_bytes(bytes(u)[:4], "little")      # los 4 primeros bytes del UUID: suficiente en una escena
    except Exception:
        try:
            return int(oid)
        except Exception:
            return hash(str(oid)) & 0x7FFFFFFF


def parse_track(o) -> Optional[dict]:
    """TrackedObject (duck typing) -> dict plano. None si falta lo esencial."""
    try:
        kin = o.kinematics
        pos = kin.pose_with_covariance.pose.position
        tw = kin.twist_with_covariance.twist.linear
        dims = o.shape.dimensions
        cls = list(getattr(o, "classification", []) or [])
        best = max(cls, key=lambda c: float(c.probability)) if cls else None
        return dict(id=_track_id(o), x=float(pos.x), y=float(pos.y),
                    yaw=quat_yaw(kin.pose_with_covariance.pose.orientation),
                    lx=float(tw.x), ly=float(tw.y), dim_x=float(dims.x), dim_y=float(dims.y),
                    prob=float(getattr(o, "existence_probability", 1.0)),
                    label=int(best.label) if best is not None else 0, hits=1)
    except Exception:
        return None


def to_lda(raw: dict, ego_speed: Optional[float], cfg: FeedConfig) -> dict:
    """dict plano -> objeto del protocolo (x adelante, y izquierda +; vx_rel = v_obj - v_ego a lo largo del carril)."""
    c, s = math.cos(raw["yaw"]), math.sin(raw["yaw"])
    dx, dy = abs(raw["dim_x"]), abs(raw["dim_y"])
    length = abs(dx * c) + abs(dy * s) if dx > 0.3 and dy > 0.3 else DEF_LENGTH     # extension a lo largo del carril
    width = abs(dx * s) + abs(dy * c) if dx > 0.3 and dy > 0.3 else DEF_WIDTH       # extension lateral
    vx_ego_frame = raw["lx"] * c - raw["ly"] * s if cfg.twist_frame == "object" else raw["lx"]
    vel_ok = True
    if cfg.vel_mode == "absolute":
        if ego_speed is None:
            vel_ok, vx_rel = False, 0.0           # sin velocidad del ego no hay velocidad relativa confiable
        else:
            vx_rel = vx_ego_frame - ego_speed
    else:
        vx_rel = vx_ego_frame
    vals = (raw["x"], raw["y"], vx_rel, length, width)
    valid = (vel_ok and all(math.isfinite(v) for v in vals) and raw["prob"] >= cfg.min_prob
             and raw["hits"] >= cfg.min_hits)
    return dict(id=raw["id"], x_m=raw["x"] - cfg.ego_center_x, y_m=raw["y"], vx_rel_mps=vx_rel,
                length_m=length, width_m=width, valid=bool(valid), conf=raw["prob"], source="lidar_track")


# ------------------------------------------------------------------- feed ----
def _open(mcap_path):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    f = open(mcap_path, "rb")
    return f, make_reader(f, decoder_factories=[DecoderFactory()])


class BagTracks:
    """Precarga los tracks de un .mcap y entrega, para el stamp de un cuadro de camara, la lista de objetos."""

    def __init__(self, mcap_path, cfg: FeedConfig):
        self.cfg = cfg
        self.stamps: List[int] = []
        self.log_ns: List[int] = []
        self.frames: List[List[dict]] = []
        self.frame_id = ""
        f, rd = _open(mcap_path)
        try:
            prev: Dict[int, int] = {}
            for _, ch, msg, dec in rd.iter_decoded_messages(topics=[cfg.topic]):
                raws = [r for r in (parse_track(o) for o in getattr(dec, "objects", [])) if r is not None]
                hits = {}
                for r in raws:                                    # cuadros seguidos con el mismo id
                    r["hits"] = prev.get(r["id"], 0) + 1
                    hits[r["id"]] = r["hits"]
                prev = hits
                self.stamps.append(stamp_ns(dec.header, msg.log_time))
                self.log_ns.append(int(msg.log_time))
                self.frames.append(raws)
                self.frame_id = getattr(dec.header, "frame_id", self.frame_id)
        finally:
            f.close()
        order = np.argsort(self.stamps) if self.stamps else []
        self.stamps = [self.stamps[i] for i in order]
        self.log_ns = [self.log_ns[i] for i in order]
        self.frames = [self.frames[i] for i in order]
        self._st = np.asarray(self.stamps, dtype=np.int64)

    def __len__(self):
        return len(self.frames)

    def at(self, stamp_ns_: int, ego_speed: Optional[float]):
        """(objects, objects_valid, age_s). objects_valid=False si no hay tracks a menos de max_dt_s del cuadro."""
        if len(self._st) == 0:
            return [], False, None
        i = int(np.clip(np.searchsorted(self._st, stamp_ns_), 1, len(self._st) - 1)) if len(self._st) > 1 else 0
        if len(self._st) > 1 and abs(self._st[i - 1] - stamp_ns_) <= abs(self._st[i] - stamp_ns_):
            i -= 1
        age = abs(int(self._st[i]) - int(stamp_ns_)) * 1e-9
        if age > self.cfg.max_dt_s:
            return [], False, age
        lo, hi = self.cfg.x_range
        objs = [to_lda(r, ego_speed, self.cfg) for r in self.frames[i]
                if lo <= r["x"] - self.cfg.ego_center_x <= hi and abs(r["y"]) <= self.cfg.max_abs_y]
        return objs, True, age


def match_objects(cam_objs: List[dict], ref_objs: List[dict], gate_m: float = 4.0):
    """Asocia objetos de camara con los de referencia (LiDAR) por vecino mas cercano.
    Devuelve [(dx, dy, dvx, x_ref)] con error = camara - referencia."""
    out, used = [], set()
    for c in cam_objs:
        best, bd = None, gate_m
        for j, r in enumerate(ref_objs):
            if j in used:
                continue
            d = math.hypot(c["x_m"] - r["x_m"], c["y_m"] - r["y_m"])
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            r = ref_objs[best]
            out.append((c["x_m"] - r["x_m"], c["y_m"] - r["y_m"], c["vx_rel_mps"] - r["vx_rel_mps"], r["x_m"]))
    return out


# -------------------------------------------------------------------- CLI ----
def _summary_counts(mcap_path):
    f, rd = _open(mcap_path)
    try:
        s = rd.get_summary()
        rows = []
        for cid, ch in s.channels.items():
            sch = s.schemas.get(ch.schema_id)
            rows.append((ch.topic, sch.name if sch else "?", s.statistics.channel_message_counts.get(cid, 0)))
        return sorted(rows)
    finally:
        f.close()


def cmd_inspect(a):
    rows = _summary_counts(a.mcap)
    keys = ("/tracking", "/detection", "/sbg", "/spdg", "/vehicle", "/lio", "/zed_x_front", "/tf")
    print(f"{len(rows)} topics en el archivo. Relevantes para el validador:")
    for t, sch, n in rows:
        if t.startswith(keys):
            print(f"  {t:<58}{sch:<52}{n:>7}")
    f, rd = _open(a.mcap)
    try:
        for _, ch, msg, dec in rd.iter_decoded_messages(topics=[a.topic]):
            objs = list(getattr(dec, "objects", []))
            if not objs:
                continue
            print(f"\nPrimer mensaje no vacio de {a.topic}: frame_id={getattr(dec.header, 'frame_id', '?')!r}, {len(objs)} objetos")
            r = parse_track(objs[0])
            o = objs[0]
            print("  campos del primer objeto:", [k for k in dir(o) if not k.startswith('_')])
            print("  parseado:", r)
            print("  shape.type =", getattr(o.shape, "type", "?"), "| orientation_availability =",
                  getattr(o.kinematics, "orientation_availability", "?"))
            break
        else:
            print(f"\n{a.topic}: sin objetos (¿topic correcto? usa --topic con alguno de la lista).")
    finally:
        f.close()


def cmd_check_vel(a):
    from run_clips import first_log_time, preload_speed, speed_at
    t_base = first_log_time(a.mcap)
    sp_t, sp_v, src = preload_speed(a.mcap, t_base)
    if len(sp_t) == 0:
        sys.exit("No hay velocidad del ego (/spdg/vehicle_speed ni /sbg/ekf_nav).")
    feed = BagTracks(a.mcap, FeedConfig(topic=a.topic))
    print(f"{len(feed)} mensajes de tracks | velocidad del ego: {src}")
    errs = {(fr, vm): [] for fr in ("object", "ego") for vm in ("absolute", "relative")}
    for k in range(1, len(feed)):
        dt = (feed.stamps[k] - feed.stamps[k - 1]) * 1e-9
        if not 0.05 <= dt <= 0.25:
            continue
        v = speed_at(sp_t, sp_v, (feed.log_ns[k] - t_base) * 1e-9)
        if v is None or v < 2.0:
            continue                                                # parado: no discrimina
        prev = {r["id"]: r for r in feed.frames[k - 1]}
        for r in feed.frames[k]:
            p = prev.get(r["id"])
            if p is None or r["hits"] < 3 or not 3.0 < r["x"] < 60.0 or abs(r["y"]) > 8.0:
                continue
            rel_pos = (r["x"] - p["x"]) / dt                        # velocidad relativa medida por posiciones
            for fr in ("object", "ego"):
                vx = r["lx"] * math.cos(r["yaw"]) - r["ly"] * math.sin(r["yaw"]) if fr == "object" else r["lx"]
                errs[(fr, "relative")].append(abs(vx - rel_pos))
                errs[(fr, "absolute")].append(abs(vx - v - rel_pos))
    if not any(errs.values()):
        sys.exit("Muy pocos pares utiles (auto parado o tracks cortos). Prueba con otro split.")
    print("\nError mediano |v_track - d(x)/dt| (m/s); gana la combinacion MAS CHICA:")
    for (fr, vm), e in sorted(errs.items(), key=lambda kv: np.median(kv[1]) if kv[1] else 1e9):
        print(f"  --twist-frame {fr:<7} --vel-mode {vm:<9} -> {np.median(e):6.2f}   (n={len(e)})")
    print("\nSi la mejor sigue siendo > ~1.5 m/s, no confies en la velocidad del track: usa d(x)/dt (SimpleTracker) o revisa el topic.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["inspect", "check-vel"])
    ap.add_argument("mcap")
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    a = ap.parse_args()
    {"inspect": cmd_inspect, "check-vel": cmd_check_vel}[a.cmd](a)


if __name__ == "__main__":
    main()
