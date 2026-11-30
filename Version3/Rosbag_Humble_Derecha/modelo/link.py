"""Enlace ZeroMQ con el automata C++.

  Python --PUB 5555--> automata (SUB)      percepcion
  Python <--SUB 5556-- automata (PUB)      decision / comando

Ambos lados usan CONFLATE: solo importa el ultimo mensaje.
"""
import json
import time
import zmq


class Link:
    def __init__(self, pub_ep="tcp://127.0.0.1:5555", sub_ep="tcp://127.0.0.1:5556"):
        self.ctx = zmq.Context.instance()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.CONFLATE, 1)
        self.pub.bind(pub_ep)
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.CONFLATE, 1)
        self.sub.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sub.connect(sub_ep)
        self.last_cmd = None
        time.sleep(1.0)  # "slow joiner" de PUB/SUB

    def publish(self, msg: dict):
        self.pub.send_string(json.dumps(msg))

    def poll_cmd(self):
        """No bloqueante: devuelve el ultimo comando recibido (o el anterior)."""
        try:
            self.last_cmd = json.loads(self.sub.recv_string(zmq.NOBLOCK))
        except zmq.Again:
            pass
        return self.last_cmd

    def wait_cmd(self, frame_id, timeout_s=0.2):
        """Lockstep: espera la decision correspondiente a `frame_id` (o mas nueva)."""
        t_end = time.monotonic() + timeout_s
        while time.monotonic() < t_end:
            if self.sub.poll(10):
                self.last_cmd = json.loads(self.sub.recv_string())
                if self.last_cmd.get("frame_id", -1) >= frame_id:
                    return self.last_cmd
        return None  # timeout: el automata no respondio


def make_msg(frame_id, lane, objects, request="NONE", ego_speed=None, lane_obs=None, t_s=None,
             objects_valid=None, objects_age_s=None):
    """lane: dict(valid, lateral_error_m, heading_error_rad, curvature_1pm, lane_width_m, confidence)
    objects: lista de dict(id, x_m, y_m, vx_rel_mps, length_m, [width_m], valid, conf, source)
    objects_valid: False = NO hay fuente de objetos (p. ej. modo classic o detector caido). El automata responde
        cambio de carril = FALSE: una lista vacia sin fuente NO significa "carril libre". None = no se envia (= True).
    objects_age_s: edad (s) de los objetos respecto al cuadro; el automata rechaza si supera --max-obj-age-ms.
    Convencion: x adelante, y IZQUIERDA +, angulos CCW +.
    """
    msg = {
        "ts_ns": time.time_ns(),
        "frame_id": frame_id,
        "request": request,
        "ego": {"speed": ego_speed or 0.0, "speed_valid": ego_speed is not None},
        "lane": lane,
        "objects": objects,
    }
    # Opcionales (activan la fusion de carril en el automata C++):
    #   lane_obs = {"left": {c, m, n, rms} | None, "right": ...}  observaciones por linea (ver lane_obs.py)
    #   t_s      = tiempo del sensor/simulacion en segundos (el 'hold' del carril se mide con este reloj)
    if objects_valid is not None:
        msg["objects_valid"] = bool(objects_valid)
    if objects_age_s is not None:
        msg["objects_age_s"] = float(objects_age_s)
    if lane_obs is not None:
        msg["lane_obs"] = lane_obs
    if t_s is not None:
        msg["t_s"] = float(t_s)
    return msg
