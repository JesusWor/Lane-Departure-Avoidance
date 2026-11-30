#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
. /etc/os-release
echo "Contenedor: $PRETTY_NAME, ROS_DISTRO=$ROS_DISTRO"
apt-get -qq update
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake g++ libzmq3-dev nlohmann-json3-dev python3-pip python3-opencv python3-zmq ros-humble-rosbag2-storage-mcap >/tmp/apt.log
python3 -m pip install --quiet mcap-ros2-support
mkdir -p /tmp/build
if [ ! -f /usr/include/zmq.hpp ]; then
  git clone --quiet --depth 1 --branch v4.10.0 https://github.com/zeromq/cppzmq.git /tmp/build/cppzmq
fi
for target in test_logic test_codec; do
  g++ -std=c++17 -O2 -I/automaton/include "/automaton/tests/$target.cpp" -o "/tmp/build/$target"
  "/tmp/build/$target"
done
g++ -std=c++17 -O2 -I/automaton/include -I/tmp/build/cppzmq /automaton/src/main.cpp -lzmq -o /tmp/build/lda_automaton
python3 /modelo/run_clips_rosbag.py /clip --automaton /tmp/build/lda_automaton --topics /zed_x_front/right/image_color/compressed --max-frames 1 --draw-lanes --save-bag /salida/derecha
ros2 bag info -s mcap /salida/derecha/clip_procesado.mcap
