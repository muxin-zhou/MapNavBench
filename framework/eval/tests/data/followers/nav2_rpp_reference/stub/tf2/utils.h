#pragma once
#include <cmath>
#include <exception>
#include "tf2/LinearMath/Quaternion.h"
#include "geometry_msgs/msg/point.hpp"
namespace tf2 {
namespace impl {
// the yaw of a quaternion: the arithmetic of geometry2's tf2::impl::getYaw (tf2/impl/utils.hpp,
// Copyright 2014 Open Source Robotics Foundation, Inc., Apache License 2.0)
inline double getYaw(const tf2::Quaternion & q)
{
  double yaw;
  double sqw;
  double sqx;
  double sqy;
  double sqz;
  sqx = q.x() * q.x();
  sqy = q.y() * q.y();
  sqz = q.z() * q.z();
  sqw = q.w() * q.w();
  double sarg = -2 * (q.x() * q.z() - q.w() * q.y()) / (sqx + sqy + sqz + sqw);
  if (sarg <= -0.99999) {
    yaw = -2 * atan2(q.y(), q.x());
  } else if (sarg >= 0.99999) {
    yaw = 2 * atan2(q.y(), q.x());
  } else {
    yaw = atan2(2 * (q.x() * q.y() + q.w() * q.z()), sqw + sqx - sqy - sqz);
  }
  return yaw;
}
}
inline double getYaw(const geometry_msgs::msg::Quaternion & m) {return impl::getYaw(tf2::Quaternion(m.x, m.y, m.z, m.w));}
struct Duration { double s = 0.0; };
inline Duration durationFromSec(double s) {return Duration{s};}
struct TransformException : public std::exception { const char * what() const noexcept override {return "tf";} };
}
