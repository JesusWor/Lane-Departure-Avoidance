// Contrato JSON (percepcion -> automata): campos nuevos, valores por defecto y campos faltantes.
#include <cstdio>
#include "codec.hpp"
using namespace lda;
static int fails = 0;
static void check(const char* n, bool c) { std::printf("[%s] %s\n", c ? "PASS" : "FAIL", n); fails += !c; }

int main() {
    auto p = parse_perception(R"({"ts_ns":5,"frame_id":7,"request":"LEFT",
        "ego":{"speed":12.5,"speed_valid":true},
        "lane":{"valid":true,"lateral_error_m":0.1,"heading_error_rad":-0.02,"curvature_1pm":0.004,"lane_width_m":3.4,"confidence":0.9},
        "objects_valid":false,"objects_age_s":0.07,
        "objects":[{"id":3,"x_m":20.0,"y_m":3.2,"vx_rel_mps":-1.5,"length_m":5.1,"width_m":2.2,"valid":true,"conf":0.8,"source":"lidar_track"}]})");
    check("request LEFT", p.request == Request::LEFT);
    check("frame_id y ego", p.frame_id == 7 && p.ego_speed_valid && p.ego_speed == 12.5);
    check("carril completo", p.lane.valid && p.lane.curvature == 0.004 && p.lane.lane_width == 3.4);
    check("objects_valid=false y objects_age_s", !p.objects_valid && p.objects_age_s == 0.07);
    check("objeto: id, x, y, vx, length, width, source",
          p.objects.size() == 1 && p.objects[0].id == 3 && p.objects[0].x == 20.0 && p.objects[0].y == 3.2 &&
          p.objects[0].vx_rel == -1.5 && p.objects[0].length == 5.1 && p.objects[0].width == 2.2 && p.objects[0].source == "lidar_track");

    auto q = parse_perception(R"({"ts_ns":1,"frame_id":1,"objects":[{"id":1,"x_m":5,"y_m":0}]})");
    check("mensaje viejo: objects_valid=true y edad desconocida (-1)", q.objects_valid && q.objects_age_s < 0.0);
    check("mensaje viejo: width por defecto 1.9 y length 4.5", q.objects[0].width == 1.9 && q.objects[0].length == 4.5);
    check("sin carril -> lane.valid=false (conservador)", !q.lane.valid);
    check("sin request -> NONE", q.request == Request::NONE);

    Decision d; d.frame_id = 9; d.state = State::LANE_KEEPING; d.lane_change_asked = true; d.lane_change_ok = true; d.reason = "ok";
    auto s = encode_decision(d, 123);
    auto j = json::parse(s);
    check("decision: eco de frame_id y campos", j["frame_id"] == 9 && j["lane_change_ok"] == true && j["state"] == "LANE_KEEPING");

    bool threw = false;
    try { parse_perception("{no es json"); } catch (...) { threw = true; }
    check("JSON invalido lanza excepcion (main.cpp la captura)", threw);

    std::printf("\n%s\n", fails ? "HAY FALLOS" : "TODO OK");
    return fails ? 1 : 0;
}
