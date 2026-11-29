// Port de la seccion 18 del notebook (casos de la seccion 26 del documento).
#include <cstdio>
#include "fsm.hpp"
using namespace lda;
static int fails = 0;
static void check(const char* n, bool c) { std::printf("[%s] %s\n", c ? "PASS" : "FAIL", n); fails += !c; }

static LaneObs lane(double ey = 0, double epsi = 0) {
    LaneObs l; l.valid = true; l.lateral_error = ey; l.heading_error = epsi; return l;
}
static ObjectObs obj(int id, double x, double y, double vx = 0, bool valid = true, double width = 1.9) {
    ObjectObs o; o.id = id; o.x = x; o.y = y; o.vx_rel = vx; o.valid = valid; o.width = width; return o;
}

int main() {
    Params p; p.ff_gain = 0.0;
    LaneKeepingController c(p);
    check("centrado -> steering 0", c.compute_steering(0, 0) == 0.0);
    check("izquierda -> corrige a la derecha (delta<0)", c.compute_steering(1.5, 0) < 0);
    check("derecha -> corrige a la izquierda (delta>0)", c.compute_steering(-1.5, 0) > 0);
    check("saturacion a +-30 deg", std::fabs(c.compute_steering(50, 0)) <= p.max_steering + 1e-12);
    check("muy desviado -> riesgo de salida", LaneGeometry::is_departing(2.0, 3.5, p));
    check("centrado -> sin riesgo", !LaneGeometry::is_departing(0.0, 3.5, p));

    LaneChangeValidator v(p);
    auto L = lane();
    check("carril objetivo vacio -> TRUE", v.can_change_lane(Request::LEFT, L, {}).ok);
    check("lejano delante, mas lento (vx=-1) -> TRUE", v.can_change_lane(Request::LEFT, L, {obj(1, 60, 3.5, -1)}).ok);
    check("cercano delante -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, 12, 3.5, 0)}).ok);
    check("TTC corto delante -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, 25, 3.5, -10)}).ok);
    check("detras acercandose rapido -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, -25, 3.5, +10)}).ok);
    check("detras lejano y mas lento -> TRUE", v.can_change_lane(Request::LEFT, L, {obj(1, -40, 3.5, -2)}).ok);
    check("blind spot (x~0) -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, 0.5, 3.5, 0)}).ok);
    check("dos objetos, uno inseguro -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, 60, 3.5), obj(2, 5, 3.5)}).ok);
    check("dato invalido -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, 60, 3.5, 0, false)}).ok);
    check("objeto en el OTRO carril no afecta", v.can_change_lane(Request::LEFT, L, {obj(1, 5, -3.5)}).ok);
    check("carril invalido -> FALSE", !v.can_change_lane(Request::LEFT, LaneObs{}, {}).ok);
    check("RIGHT usa y negativo", !v.can_change_lane(Request::RIGHT, L, {obj(1, 5, -3.5)}).ok);

    Automaton a(p);
    Perception in; in.frame_id = 1; in.ts_ns = 1'000'000'000; in.lane = lane(0.2);
    auto d = a.step(in, in.ts_ns + 10'000'000);
    check("FSM: dato fresco -> LANE_KEEPING", d.state == State::LANE_KEEPING && d.fresh);
    d = a.step(in, in.ts_ns + 2'000'000'000);
    check("FSM: dato viejo -> DEGRADED, steer 0", d.state == State::DEGRADED && d.steer_rad == 0 && !d.lane_change_ok);
    in.lane = lane(1.2); d = a.step(in, in.ts_ns + 1'000'000);
    check("FSM: desviado -> CORRECTING", d.state == State::CORRECTING && d.departing);
    in.lane = lane(0.4); d = a.step(in, in.ts_ns + 1'000'000);
    check("FSM: histeresis, sigue CORRECTING a 0.4 m", d.state == State::CORRECTING);
    in.lane = lane(0.05); d = a.step(in, in.ts_ns + 1'000'000);
    check("FSM: centrado -> LANE_KEEPING", d.state == State::LANE_KEEPING);

    // ---- Validacion de cambio de carril: casos nuevos (geometria, ancho, velocidad, datos malos) ----
    check("objeto del propio carril (y=0) no cuenta para LEFT", v.can_change_lane(Request::LEFT, L, {obj(1, 12, 0.0)}).ok);
    check("auto del propio carril invadiendo la raya (y=1.0) -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, 5, 1.0)}).ok);
    check("ancho: y=1.0 con w=1.0 no invade (TRUE)", v.can_change_lane(Request::LEFT, L, {obj(1, 5, 1.0, 0, true, 1.0)}).ok);
    check("ancho: y=1.0 con w=2.0 si invade (FALSE)", !v.can_change_lane(Request::LEFT, L, {obj(1, 5, 1.0, 0, true, 2.0)}).ok);
    check("NaN en un objeto -> FALSE", !v.can_change_lane(Request::LEFT, L, {obj(1, std::nan(""), 3.5)}).ok);
    check("lista con objeto invalido FUERA del carril objetivo no bloquea", v.can_change_lane(Request::LEFT, L, {obj(1, 30, -3.5, 0, false)}).ok);
    {   // distancia segura segun velocidad del ego
        auto o = obj(1, 30, 3.5, 0);   // hueco ~25.3 m, misma velocidad
        check("v_ego desconocida: 25 m > 10 m -> TRUE", v.can_change_lane(Request::LEFT, L, {o}, 30.0, false).ok);
        check("v_ego=30 m/s exige 30 m -> FALSE", !v.can_change_lane(Request::LEFT, L, {o}, 30.0, true).ok);
        check("v_ego=20 m/s exige 20 m -> TRUE", v.can_change_lane(Request::LEFT, L, {o}, 20.0, true).ok);
    }
    {   // geometria del carril: curva a la izquierda (R=100 m)
        LaneObs C = lane(); C.curvature = 0.01;
        check("curva izq: el carril objetivo se aleja -> objeto en y=11.5, x=40 SI es del carril objetivo (FALSE)",
              !v.can_change_lane(Request::LEFT, C, {obj(1, 40, 11.5, -20)}).ok);
        check("curva izq: auto del propio carril (y=3.5, x=40) NO es del carril objetivo (TRUE)",
              v.can_change_lane(Request::LEFT, C, {obj(1, 40, 3.5, -20)}).ok);
        Params pr = p; pr.use_lane_geometry = false; LaneChangeValidator vr(pr);
        check("sin geometria (recta): el mismo objeto en y=11.5 se ignora (TRUE)", vr.can_change_lane(Request::LEFT, C, {obj(1, 40, 11.5, -20)}).ok);
        LaneObs D = lane(0.8);   // ego 0.8 m a la izquierda del centro -> el carril izquierdo queda en y=2.7
        check("e_y=+0.8: objeto en y=2.7 (centro del carril objetivo) se detecta (FALSE)", !v.can_change_lane(Request::LEFT, D, {obj(1, 12, 2.7)}).ok);
    }

    // ---- FSM: fuente de objetos, edad y confirmacion ----
    {
        Params q = p; Automaton b(q);
        Perception pin; pin.frame_id = 1; pin.ts_ns = 1'000'000'000; pin.lane = lane(0.0); pin.request = Request::LEFT;
        auto now = [&] { return pin.ts_ns + 1'000'000; };
        auto r0 = b.step(pin, now());
        check("FSM: lista vacia con fuente valida -> TRUE", r0.lane_change_asked && r0.lane_change_ok);
        pin.objects_valid = false; pin.frame_id = 2;
        r0 = b.step(pin, now());
        check("FSM: sin fuente de objetos -> FALSE (no 'carril libre')", !r0.lane_change_ok);
        pin.objects_valid = true; pin.objects_age_s = 0.8; pin.frame_id = 3;
        check("FSM: objetos viejos (0.8 s) -> FALSE", !b.step(pin, now()).lane_change_ok);
        pin.objects_age_s = 0.1; pin.frame_id = 4;
        check("FSM: objetos frescos (0.1 s) -> TRUE", b.step(pin, now()).lane_change_ok);
        pin.request = Request::NONE; pin.frame_id = 5;
        check("FSM: sin solicitud -> lane_change_asked=false", !b.step(pin, now()).lane_change_asked);
    }
    {
        Params q = p; q.lc_confirm_frames = 3; Automaton b(q);
        Perception pin; pin.ts_ns = 1'000'000'000; pin.lane = lane(0.0); pin.request = Request::LEFT;
        auto step = [&](int fid) { pin.frame_id = fid; return b.step(pin, pin.ts_ns + 1'000'000); };
        bool f1 = step(1).lane_change_ok, f2 = step(2).lane_change_ok, f3 = step(3).lane_change_ok;
        check("confirmacion: cuadros 1 y 2 FALSE, cuadro 3 TRUE", !f1 && !f2 && f3);
        check("confirmacion: repetir el mismo cuadro (watchdog) no suma", step(3).lane_change_ok);
        pin.objects = {obj(1, 5, 3.5)};
        bool bad = step(4).lane_change_ok;
        pin.objects.clear();
        check("confirmacion: un objeto inseguro baja a FALSE de inmediato", !bad);
        check("confirmacion: tras FALSE hay que reconfirmar (cuadro 5 FALSE)", !step(5).lane_change_ok);
        step(6);
        check("confirmacion: 3 cuadros seguidos otra vez -> TRUE", step(7).lane_change_ok);
    }

    // ---- Plausibilidad: caso visto en el rosbag (e_psi = -30 deg a 10 km/h en recta) ----
    {
        Params q = p; Automaton b(q);
        Perception pin; pin.frame_id = 1; pin.ts_ns = 1'000'000'000; pin.lane = lane(0.1, 0.0);
        auto now = [&] { return pin.ts_ns + 1'000'000; };
        check("plausibilidad: e_psi=0 -> LANE_KEEPING", b.step(pin, now()).state == State::LANE_KEEPING);
        pin.lane = lane(0.1, -30.0 * kPi / 180.0); pin.frame_id = 2; pin.request = Request::LEFT;
        auto dd = b.step(pin, now());
        check("plausibilidad: |e_psi|=30 deg -> DEGRADED, steer 0, sin TRUE", dd.state == State::DEGRADED && dd.steer_rad == 0.0 && !dd.lane_change_ok);
        pin.request = Request::NONE;
        pin.lane = lane(0.1, 10.0 * kPi / 180.0); pin.frame_id = 3;
        check("plausibilidad: e_psi=10 deg es normal -> LANE_KEEPING", b.step(pin, now()).state == State::LANE_KEEPING);
        Params off = p; off.max_heading_error = 0.0; Automaton b2(off);
        pin.lane = lane(0.1, -30.0 * kPi / 180.0); pin.frame_id = 4;
        check("plausibilidad desactivada (0): el e_psi de 30 deg pasa", b2.step(pin, now()).state != State::DEGRADED);
    }
    // ---- recover_ey configurable (por defecto 0.15 m; el comportamiento original no cambia) ----
    {
        Perception pin; pin.frame_id = 1; pin.ts_ns = 1'000'000'000; pin.lane = lane(1.2);
        auto now = [&] { return pin.ts_ns + 1'000'000; };
        Params d0 = p; Automaton b0(d0);
        b0.step(pin, now());
        pin.lane = lane(0.25); pin.frame_id = 2;
        check("recover_ey=0.15 (defecto): a 0.25 m sigue CORRECTING", b0.step(pin, now()).state == State::CORRECTING);
        Params d1 = p; d1.recover_ey = 0.30; Automaton b1(d1);
        pin.lane = lane(1.2); pin.frame_id = 1; b1.step(pin, now());
        pin.lane = lane(0.25); pin.frame_id = 2;
        check("recover_ey=0.30: a 0.25 m vuelve a LANE_KEEPING", b1.step(pin, now()).state == State::LANE_KEEPING);
    }

    // ---- Percepcion lateral y maniobrabilidad (nuevo) ----
    {
        Params q = p; LaneChangeValidator w(q); auto Ln = lane();
        auto r1 = w.can_change_lane(Request::LEFT, Ln, {obj(7, 0.0, 3.5)}, 10.0, true);
        check("al costado (x=0) -> FALSE con motivo 'costado'", !r1.ok && r1.reason.find("costado") != std::string::npos);
        auto r2 = w.can_change_lane(Request::LEFT, Ln, {obj(7, -5.0, 3.5)}, 10.0, true);
        check("punto ciego atras (x=-5) -> FALSE 'costado'", !r2.ok && r2.reason.find("costado") != std::string::npos);
        auto r3 = w.can_change_lane(Request::LEFT, Ln, {obj(7, 4.0, 3.5)}, 10.0, true);
        check("junto a la defensa delantera (x=+4) -> FALSE 'costado'", !r3.ok && r3.reason.find("costado") != std::string::npos);
        check("YA PASADO (x=-30, mismo ritmo) -> TRUE", w.can_change_lane(Request::LEFT, Ln, {obj(7, -30.0, 3.5, 0.0)}, 10.0, true).ok);
        check("al costado pero en el OTRO carril -> TRUE", w.can_change_lane(Request::LEFT, Ln, {obj(7, 0.0, -3.5)}, 10.0, true).ok);
        check("auto nuevo (dato invalido) al costado -> FALSE 'costado'", w.can_change_lane(Request::LEFT, Ln, {obj(7, 0.0, 3.5, 0.0, false)}, 10.0, true).reason.find("costado") != std::string::npos);
        // contraflujo
        auto r4 = w.can_change_lane(Request::LEFT, Ln, {obj(8, 40.0, 3.5, -20.0)}, 8.0, true);
        check("contraflujo en el carril destino -> FALSE", !r4.ok && r4.reason.find("contraflujo") != std::string::npos);
        check("auto delante mas lento pero MISMO sentido no es contraflujo", w.can_change_lane(Request::LEFT, Ln, {obj(8, 60.0, 3.5, -5.0)}, 8.0, true).ok);
        // factibilidad del giro
        auto r5 = w.can_change_lane(Request::LEFT, Ln, {}, 0.5, true);
        check("auto casi parado (0.5 m/s) -> FALSE", !r5.ok && r5.reason.find("velocidad muy baja") != std::string::npos);
        auto r6 = w.can_change_lane(Request::LEFT, Ln, {}, 2.5, true);
        check("a 2.5 m/s el volante no alcanza -> FALSE", !r6.ok && r6.reason.find("direccion insuficiente") != std::string::npos);
        check("a 8 m/s en recta -> TRUE", w.can_change_lane(Request::LEFT, Ln, {}, 8.0, true).ok);
        LaneObs curva = lane(); curva.curvature = 0.04;
        auto r7 = w.can_change_lane(Request::LEFT, curva, {}, 8.0, true);
        check("curva cerrada (R=25 m) a 8 m/s -> FALSE", !r7.ok && r7.reason.find("curva demasiado cerrada") != std::string::npos);
        check("sin velocidad valida no se evalua la factibilidad (compatibilidad)", w.can_change_lane(Request::LEFT, curva, {}).ok);
        Params nz = p; nz.use_lane_geometry = false; LaneChangeValidator w2(nz);
        check("sin geometria de carril sigue funcionando", w2.can_change_lane(Request::LEFT, curva, {}).ok);
    }

    std::printf("\n%s\n", fails ? "HAY FALLOS" : "TODO OK");
    return fails ? 1 : 0;
}
