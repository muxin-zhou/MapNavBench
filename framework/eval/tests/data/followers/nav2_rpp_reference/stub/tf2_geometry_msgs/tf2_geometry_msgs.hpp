#pragma once
#include "tf2/LinearMath/Quaternion.h"
#include "geometry_msgs/msg/point.hpp"
namespace tf2 {
inline geometry_msgs::msg::Quaternion toMsg(const Quaternion & q) {geometry_msgs::msg::Quaternion m; m.x = q.x(); m.y = q.y(); m.z = q.z(); m.w = q.w(); return m;}
}
