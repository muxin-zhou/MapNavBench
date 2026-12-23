#pragma once
#include <cmath>
#include <string>
#include "tf2/utils.h"
#include "geometry_msgs/msg/point.hpp"
namespace tf2_ros {
// Test double: the robot's pose in the plan frame; transform() takes a pose from the plan frame into the base frame.
struct Buffer {
  double rx = 0, ry = 0, ryaw = 0;
  template<class D>
  void transform(const geometry_msgs::msg::PoseStamped & in, geometry_msgs::msg::PoseStamped & out,
                 const std::string & frame, D) const {
    double c = std::cos(ryaw), s = std::sin(ryaw);
    double dx = in.pose.position.x - rx, dy = in.pose.position.y - ry;
    out = in;
    out.header.frame_id = frame;
    out.pose.position.x = c * dx + s * dy;
    out.pose.position.y = -s * dx + c * dy;
    double yaw = tf2::getYaw(in.pose.orientation) - ryaw;
    tf2::Quaternion q; q.setRPY(0, 0, yaw);
    out.pose.orientation.x = q.x(); out.pose.orientation.y = q.y(); out.pose.orientation.z = q.z(); out.pose.orientation.w = q.w();
  }
};
}
