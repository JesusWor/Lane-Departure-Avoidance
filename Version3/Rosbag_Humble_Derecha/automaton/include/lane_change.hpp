#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include "types.hpp"

namespace lda {

struct LaneChangeResult {
    bool ok = false;
    std::string reason;
};

// Port de LaneChangeValidator, con posicion delante/detras (seccion 15 del documento) y, ademas:
//  * el carril objetivo se ubica con e_y, e_psi y curvatura (no como una recta fija en +-lane_width);
//  * un objeto "invade" el carril objetivo si su CUERPO (ancho) se traslapa con la banda del carril;
//  * la distancia minima crece con la velocidad del ego (headway_s) cuando esta es valida.
class LaneChangeValidator {
public:
    explicit LaneChangeValidator(const Params& p) : p_(p) {}

    static double ttc(double gap, double closing) {
        return closing > 0.0 ? gap / closing : kInf;
    }

    // Centro lateral (marco del ego, y izquierda +) del carril objetivo a la distancia x.
    //   carril propio: y_c(x) = -e_y - e_psi*x + 0.5*kappa*x^2     (e_psi>0: el ego apunta a la izquierda del carril)
    double target_center(const LaneObs& lane, double side, double x) const {
        double yc = side * lane.lane_width;
        if (p_.use_lane_geometry) {
            const double xc = std::clamp(x, -80.0, 80.0);
            yc += -lane.lateral_error - lane.heading_error * xc + 0.5 * lane.curvature * xc * xc;
        }
        return yc;
    }

    // Factibilidad cinematica: ¿puede el auto dar este cambio de carril a esta velocidad y en esta curva?
    //   a_req = 5.7735 * ancho / T^2   (pico de aceleracion lateral de una trayectoria quintica de un carril en T s)
    //   k_req = a_req / v^2 ;  volante = atan(L * (k_req + |k_calle|))
    bool maneuver_ok(const LaneObs& lane, double v, std::string& why) const {
        if (v < p_.min_lc_speed) {
            why = "velocidad muy baja para cambiar de carril (" + std::to_string(v) + " m/s)";
            return false;
        }
        const double a_req = 5.7735 * lane.lane_width / (p_.lc_duration_s * p_.lc_duration_s);
        const double a_road = v * v * std::fabs(lane.curvature);
        if (a_req + a_road > p_.max_lat_accel) {
            why = "curva demasiado cerrada para cambiar de carril (a_lat " + std::to_string(a_req + a_road) + " m/s2)";
            return false;
        }
        const double delta = std::atan(p_.wheelbase * (a_req / (v * v) + std::fabs(lane.curvature)));
        if (delta > p_.steer_margin * p_.max_steering) {
            why = "no se puede girar: direccion insuficiente a " + std::to_string(v) + " m/s";
            return false;
        }
        return true;
    }

    LaneChangeResult can_change_lane(Request dir, const LaneObs& lane,
                                     const std::vector<ObjectObs>& objects,
                                     double ego_speed = 0.0, bool speed_valid = false) const {
        if (dir == Request::NONE) return {false, "sin solicitud"};
        // Conservador: sin geometria de carril valida no se puede definir el carril objetivo.
        if (!lane.valid || !std::isfinite(lane.lateral_error) || !std::isfinite(lane.heading_error) ||
            !std::isfinite(lane.curvature) || !std::isfinite(lane.lane_width) || lane.lane_width <= 0.0)
            return {false, "carril invalido"};

        const double side = (dir == Request::LEFT) ? +1.0 : -1.0;
        const double req_gap = (speed_valid && std::isfinite(ego_speed) && ego_speed > 0.0)
                                   ? std::max(p_.min_safe_distance, p_.headway_s * ego_speed)
                                   : p_.min_safe_distance;

        const bool speed_ok = speed_valid && std::isfinite(ego_speed);
        if (speed_ok) {
            std::string why;
            if (!maneuver_ok(lane, ego_speed, why)) return {false, why};
        }

        const double half_len = p_.vehicle_length / 2.0;
        bool any = false;
        for (const auto& o : objects) {
            if (!std::isfinite(o.x) || !std::isfinite(o.y) || !std::isfinite(o.vx_rel) ||
                !std::isfinite(o.length) || !std::isfinite(o.width))
                return {false, "objeto con valores no finitos (id " + std::to_string(o.id) + ")"};

            const double yc = target_center(lane, side, o.x);
            if (std::fabs(o.y - yc) > lane.lane_width / 2.0 + o.width / 2.0 + p_.target_lane_tol)
                continue;                                       // su cuerpo no toca el carril objetivo
            any = true;

            // Percepcion lateral: un vehiculo AHORA a un costado (zona lateral, con punto ciego atras) bloquea siempre.
            if (o.x + o.length / 2.0 >= -half_len - p_.side_zone_rear && o.x - o.length / 2.0 <= half_len + p_.side_zone_front)
                return {false, "vehiculo al costado (id " + std::to_string(o.id) + ")"};
            // Contraflujo: el objeto del carril destino viene en sentido contrario (v_abs = v_ego + vx_rel).
            if (speed_ok && ego_speed + o.vx_rel < -p_.oncoming_speed)
                return {false, "trafico en contraflujo en el carril destino (id " + std::to_string(o.id) + ")"};
            if (!o.valid)
                return {false, "dato invalido en carril objetivo (id " + std::to_string(o.id) + ")"};

            const bool ahead = o.x >= 0.0;
            const double gap = std::max(0.0, std::fabs(o.x) - (p_.vehicle_length + o.length) / 2.0);
            // velocidad de cierre: delante -> ego mas rapido; detras -> objeto mas rapido
            const double closing = ahead ? -o.vx_rel : o.vx_rel;
            const double t = ttc(gap, closing);

            if (gap < req_gap)
                return {false, "distancia insegura " + std::to_string(gap) + " m < " + std::to_string(req_gap) +
                                   " m (id " + std::to_string(o.id) + (ahead ? ", delante)" : ", detras/lateral)")};
            if (t < p_.min_safe_ttc)
                return {false, "TTC inseguro " + std::to_string(t) + " s (id " + std::to_string(o.id) + ")"};
        }
        return {true, any ? "objetos del carril objetivo seguros" : "carril objetivo vacio"};
    }

private:
    Params p_;
};

}  // namespace lda
