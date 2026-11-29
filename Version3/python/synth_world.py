"""Mundo sintetico con VERDAD CONOCIDA para probar lane_model.py (no necesita clips ni CARLA).

Calle de 2 carriles (ancho w) con curvatura por tramos; el auto sigue el centro de su carril (o hace un cambio de carril
suave); autos que van adelante; renderiza la imagen (asfalto/pasto/rayas), la mascara de rayas y las cajas de vehiculos
con la misma camara que usa el proyecto.  Convencion: x adelante, y IZQUIERDA +.
"""
import math

import cv2
import numpy as np

from perception import CameraModel

CAM = CameraModel(1280, 720, 90.0, 1.4)


class World:
    def __init__(self, curv=((0.0, 0.0),), w=3.5, dashed_center=True, solid_right=True, lane_change=None,
                 cars=(), v=12.0, seed=0, no_marks=False, mark_drop=0.0):
        """curv: [(s_inicio, kappa)] curvatura de la linea de referencia (centro del carril 0).
        lane_change: (s0, largo, +-1) cambia de carril a la izq/der entre s0 y s0+largo.
        cars: [(s_rel0, d_lateral, v_rel)] autos (posicion inicial adelante del auto, desplazamiento lateral, v relativa)."""
        self.w, self.v, self.rng = w, v, np.random.default_rng(seed)
        self.lc, self.cars0, self.no_marks, self.drop = lane_change, list(cars), no_marks, mark_drop
        ds = 0.25
        s = np.arange(-30.0, 600.0, ds)
        kap = np.zeros_like(s)
        for s0, k in curv:
            kap[s >= s0] = k
        th = np.cumsum(kap) * ds
        self.s, self.th = s, th
        self.P = np.stack([np.cumsum(np.cos(th)) * ds, np.cumsum(np.sin(th)) * ds], 1)
        self.kap = kap
        self.lines = []                                    # (offset_lateral, estilo)
        self.lines.append((-w / 2, "solid" if solid_right else "dashed"))
        self.lines.append((+w / 2, "dashed" if dashed_center else "solid"))
        self.lines.append((+1.5 * w, "solid"))
        self.t = 0.0
        self.se = 0.0                                       # arco recorrido por el auto
        self.state()

    # ---- referencia ----
    def _ref(self, s):
        i = np.clip(np.searchsorted(self.s, s), 0, len(self.s) - 1)
        return self.P[i], self.th[i], self.kap[i]

    def _d(self, s):
        """desplazamiento lateral del auto respecto al centro del carril 0"""
        if self.lc is None:
            return 0.0
        s0, L, sg = self.lc
        u = np.clip((s - s0) / L, 0.0, 1.0)
        return sg * self.w * (3 * u * u - 2 * u ** 3)

    def state(self):
        p, th, _ = self._ref(self.se)
        n = np.array([-math.sin(th), math.cos(th)])
        d = self._d(self.se)
        eps = 0.5
        dd = (self._d(self.se + eps) - self._d(self.se - eps)) / (2 * eps)
        self.ego = (p + d * n, th + math.atan(dd))          # posicion mundo, yaw
        return self.ego

    def step(self, dt=0.1):
        self.t += dt
        self.se += self.v * dt
        self.state()

    def true_lane(self):
        """verdad (e_y, e_psi, curvatura, ancho, indice de carril) del carril donde esta el CENTRO del auto"""
        p, th, k = self._ref(self.se)
        d = self._d(self.se)
        idx = int(round(d / self.w))
        e_y = d - idx * self.w
        dd = (self._d(self.se + 0.5) - self._d(self.se - 0.5)) / 1.0
        e_psi = math.atan(dd)
        return e_y, e_psi, float(k), self.w, idx

    def yaw_rate(self, dt=0.1):
        _, y0 = self.ego
        keep = (self.se, self.t)
        self.se += self.v * dt
        _, y1 = self.state()
        self.se, self.t = keep
        self.state()
        return (y1 - y0) / dt

    # ---- transformaciones ----
    def to_ego(self, pts):
        (X, Y), psi = self.ego
        d = pts - np.array([X, Y])
        c, s = math.cos(psi), math.sin(psi)
        return np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], 1)

    def offset_curve(self, off):
        n = np.stack([-np.sin(self.th), np.cos(self.th)], 1)
        return self.P + off * n

    # ---- render ----
    def render(self, with_frame=True):
        W, H = CAM.width, CAM.height
        frame = np.zeros((H, W, 3), np.uint8)
        frame[:int(CAM.cy)] = (200, 160, 110)               # cielo
        frame[int(CAM.cy):] = (70, 120, 70)                 # pasto
        mask = np.zeros((H, W), np.uint8)

        win = np.flatnonzero((self.s > self.se - 5.0) & (self.s < self.se + 140.0))     # solo el tramo de adelante

        def proj(off, x_lo=2.5, x_hi=90.0):
            e = self.to_ego(self.offset_curve(off)[win])
            ok = (e[:, 0] > x_lo) & (e[:, 0] < x_hi)
            if ok.sum() < 2:
                return None, None, None
            e, idx = e[ok], win[ok]
            u = CAM.cx - CAM.f * e[:, 1] / e[:, 0]
            v = CAM.cy + CAM.f * CAM.height_m / e[:, 0]
            return np.stack([u, v], 1), e, idx
        # asfalto entre el borde derecho y el izquierdo
        pl, _, _ = proj(1.5 * self.w + 0.6)
        pr, _, _ = proj(-self.w / 2 - 0.6)
        if pl is not None and pr is not None:
            poly = np.concatenate([pr, pl[::-1]]).astype(np.int32)
            cv2.fillPoly(frame, [poly], (105, 105, 108))
        for off, style in self.lines:
            pts, e, idx = proj(off)
            if pts is None:
                continue
            for j in range(len(idx) - 1):
                if idx[j + 1] != idx[j] + 1:
                    continue
                if style == "dashed" and (self.s[idx[j]] % 12.0) > 4.0:
                    continue
                p0, p1 = pts[j], pts[j + 1]
                th = int(max(1, round(0.15 * CAM.f / e[j, 0])))
                cv2.line(frame, tuple(int(q) for q in p0), tuple(int(q) for q in p1), (235, 235, 235), th)
                if self.no_marks or (self.drop and self.rng.random() < self.drop):
                    continue
                cv2.line(mask, tuple(int(q) for q in p0), tuple(int(q) for q in p1), 1, th)
        # autos
        boxes = []
        for s_rel, d_lat, v_rel in self.cars0:
            sc = self.se + s_rel + v_rel * self.t
            p, th, _ = self._ref(sc)
            n = np.array([-math.sin(th), math.cos(th)])
            q = self.to_ego(np.array([p + d_lat * n]))[0]
            if not (4.0 < q[0] < 90.0):
                continue
            u = CAM.cx - CAM.f * q[1] / q[0]
            vb = CAM.cy + CAM.f * CAM.height_m / q[0]
            bw, bh = 1.8 * CAM.f / q[0], 1.5 * CAM.f / q[0]
            u += self.rng.normal(0, 1.0); vb += self.rng.normal(0, 1.0)
            x1, y1, x2, y2 = u - bw / 2, vb - bh, u + bw / 2, vb
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 160), -1)
            boxes.append((x1, y1, x2, y2, 0.9))
        frame = np.clip(frame.astype(np.int16) + self.rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        return frame, mask, boxes
