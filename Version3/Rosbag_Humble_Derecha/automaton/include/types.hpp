#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <cmath>
#include <limits>

namespace lda
{

    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kPi = 3.14159265358979323846; // M_PI no existe por defecto en MSVC

    struct Params
    {
        // Vehiculo (Porsche Taycan 4S, seccion 2 del notebook)
        double vehicle_length = 4.963;
        double vehicle_width = 1.966;
        double wheelbase = 2.9;
        // Control (seccion 11 del documento)
        double k_lateral = 0.8;
        double k_heading = 1.2;
        double max_steering = 30.0 * kPi / 180.0;
        double ff_gain = 1.0; // feedforward de curvatura (0 = desactivado, igual que el documento)
        // Seguridad (parametros de SIMULACION, no certificados)
        double min_safe_distance = 10.0;  // m
        double min_safe_ttc = 3.0;        // s
        double lane_safety_margin = 0.30; // m
        double target_lane_tol = 0.0;     // m, margen lateral EXTRA al decidir si un objeto invade el carril objetivo
        double headway_s = 1.0;           // distancia minima = max(min_safe_distance, headway_s * v_ego) si v_ego es valida
        bool use_lane_geometry = true;    // centro del carril objetivo con e_y, e_psi y curvatura (false = recta en +-lane_width)
        double max_objects_age_s = 0.5;   // edad maxima de la lista de objetos (si el puente la reporta)
        int lc_confirm_frames = 1;        // cuadros seguidos de TRUE para anunciar TRUE (1 = sin confirmacion); FALSE es inmediato
        // Tiempos
        double max_age_s = 0.30;
        double hz = 50.0;
        // Modo asistencia: solo corrige cuando hay riesgo de salida (como la animacion 16.1)
        bool assist_only = false;
        double recover_ey = 0.15; // m
        // Plausibilidad: un |e_psi| mayor que esto es un carril implausible (error de percepcion) -> DEGRADED; 0 = desactivado
        double max_heading_error = 20.0 * kPi / 180.0; // rad
        // Percepcion lateral y maniobrabilidad del cambio de carril
        double side_zone_front = 1.5; // m: la zona lateral llega hasta aqui DELANTE de la defensa delantera
        double side_zone_rear = 3.0;  // m: ... y hasta aqui DETRAS de la defensa trasera (punto ciego)
        double lc_duration_s = 4.0;   // s: duracion tipica del cambio de carril (para la factibilidad)
        double steer_margin = 0.8;    // fraccion del volante maximo que se permite usar en el cambio
        double max_lat_accel = 3.0;   // m/s^2: aceleracion lateral maxima permitida (curva + maniobra)
        double min_lc_speed = 1.0;    // m/s: por debajo de esto no se cambia de carril (auto casi parado)
        double oncoming_speed = 1.0;  // m/s: velocidad ABSOLUTA del objeto menor que -esto => contraflujo
    };

    struct LaneObs
    {
        bool valid = false;
        double lateral_error = 0.0; // y_vehiculo - y_centro_carril  (m, izquierda +)
        double heading_error = 0.0; // yaw_vehiculo - yaw_carril     (rad, CCW +)
        double curvature = 0.0;     // 1/m, izquierda +
        double lane_width = 3.5;    // m
        double confidence = 0.0;
    };

    struct ObjectObs
    {
        int id = -1;
        double x = 0.0;      // m, adelante +, marco del ego (centro del objeto)
        double y = 0.0;      // m, izquierda +
        double vx_rel = 0.0; // m/s, (v_obj - v_ego) a lo largo del carril
        double length = 4.5; // m, extension a lo largo del carril
        double width = 1.9;  // m, extension lateral
        bool valid = true;
        double confidence = 1.0;
        std::string source;
    };

    enum class Request
    {
        NONE,
        LEFT,
        RIGHT
    };

    struct Perception
    {
        int64_t ts_ns = 0;
        int64_t frame_id = -1;
        LaneObs lane;
        std::vector<ObjectObs> objects;
        Request request = Request::NONE;
        double ego_speed = 0.0;
        bool ego_speed_valid = false;
        bool objects_valid = true;     // false = NO hay fuente de objetos (lista vacia no significa "carril libre")
        double objects_age_s = -1.0;   // edad de los objetos al publicar; <0 = desconocida (no se revisa)
    };

    enum class State
    {
        LANE_KEEPING,
        CORRECTING,
        DEGRADED
    };

    inline const char *to_str(State s)
    {
        switch (s)
        {
        case State::LANE_KEEPING:
            return "LANE_KEEPING";
        case State::CORRECTING:
            return "CORRECTING";
        default:
            return "DEGRADED";
        }
    }

    struct Decision
    {
        State state = State::DEGRADED;
        double steer_rad = 0.0; // delta, izquierda +
        bool departing = false;
        bool fresh = false;
        bool lane_change_asked = false;
        bool lane_change_ok = false; // solo significativo si lane_change_asked
        std::string reason;
        int64_t frame_id = -1;
    };

} // namespace lda