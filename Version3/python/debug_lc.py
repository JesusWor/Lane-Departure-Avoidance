"""Lanza run_clips.py igual que siempre, pero imprime POR QUE el estimador declaro un cambio de carril
(v2: ademas muestra [INIT] y [APPLY] para saber de donde sale el salto de a0).

No modifica ningun archivo de tu proyecto: solo envuelve en memoria tres metodos de LaneEstimator.
Uso (desde Version3\\python), con los mismos argumentos que run_clips.py:

    python debug_lc.py ..\\bags\\split0 --objects bag --twist-frame object --vel-mode absolute ^
        --cam-height 1.667 --start 0 --end 15 --quiet
"""
import math
import sys

import numpy as np

from lane_model import LaneEstimator

_hist = []
_post = [0]


def _fmt(x):
    return "None" if x is None else np.round(np.asarray(x, float), 3).tolist()


def install():
    orig_update = LaneEstimator.update
    orig_dir = LaneEstimator._lane_change_dir
    orig_shift = LaneEstimator._shift
    orig_init = LaneEstimator._init_from
    orig_apply = LaneEstimator._apply

    def dbg_init(self, m):
        before = None if self.x is None else self.x.copy()
        r = orig_init(self, m)
        print(f"[INIT  ] t={self.t_last:.2f} fuente={m['src']} idx={m['idx']} antes={_fmt(before)} "
              f"despues={_fmt(self.x)} rechazos={getattr(self, 'rej', None)}")
        return r

    def dbg_apply(self, H, S, nu):
        a0 = float(self.x[0])
        r = orig_apply(self, H, S, nu)
        if abs(float(self.x[0]) - a0) > 0.8:
            print(f"[APPLY ] t={self.t_last:.2f} salto de a0: {a0:.3f} -> {float(self.x[0]):.3f} | "
                  f"e_psi despues={-math.degrees(math.atan(float(self.x[1]))):.1f} | innovacion={_fmt(nu)}")
        return r

    def dbg_dir(self, m, nu):
        s = orig_dir(self, m, nu)
        if s:
            print(f"\n[LC-DIR] t={self.t_last:.2f} decide {'LEFT' if s > 0 else 'RIGHT'} | "
                  f"estado antes (a0,a1,a2,ancho)={_fmt(self.x)} | estados medidos idx={m['idx']} | "
                  f"innovacion={_fmt(nu)} | modo={m.get('mode')}")
            for h in _hist[-3:]:
                print("   antes  :", h)
            _post[0] = 8
        return s

    def dbg_shift(self, s, name, t):
        print(f"[SHIFT ] t={t:.2f} {name} (a0 antes={float(self.x[0]):.3f}, ancho={float(self.x[3]):.3f})")
        return orig_shift(self, s, name, t)

    def dbg_update(self, *a, **k):
        out = orig_update(self, *a, **k)
        info = getattr(self, "info", None)
        line = f"t={self.t_last:.2f} x={_fmt(self.x)} fuentes={None if not info else info.get('src')}"
        _hist.append(line)
        del _hist[:-6]
        if _post[0] > 0:
            print("   despues:", line)
            _post[0] -= 1
        return out

    LaneEstimator.update = dbg_update
    LaneEstimator._lane_change_dir = dbg_dir
    LaneEstimator._shift = dbg_shift
    LaneEstimator._init_from = dbg_init
    LaneEstimator._apply = dbg_apply


if __name__ == "__main__":
    install()
    import run_clips
    sys.argv = ["run_clips.py"] + sys.argv[1:]
    run_clips.main()