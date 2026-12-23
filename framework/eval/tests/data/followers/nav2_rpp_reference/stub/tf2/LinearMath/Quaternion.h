#pragma once
#include <cmath>
namespace tf2 {
struct Quaternion {
  double x_ = 0, y_ = 0, z_ = 0, w_ = 1;
  Quaternion() = default;
  Quaternion(double x, double y, double z, double w) : x_(x), y_(y), z_(z), w_(w) {}
  double x() const {return x_;} double y() const {return y_;} double z() const {return z_;} double w() const {return w_;}
  void setRPY(double roll, double pitch, double yaw) {   // the roll-pitch-yaw quaternion, as tf2's setRPY
    double halfYaw = yaw * 0.5, halfPitch = pitch * 0.5, halfRoll = roll * 0.5;
    double cosYaw = std::cos(halfYaw), sinYaw = std::sin(halfYaw);
    double cosPitch = std::cos(halfPitch), sinPitch = std::sin(halfPitch);
    double cosRoll = std::cos(halfRoll), sinRoll = std::sin(halfRoll);
    x_ = sinRoll * cosPitch * cosYaw - cosRoll * sinPitch * sinYaw;
    y_ = cosRoll * sinPitch * cosYaw + sinRoll * cosPitch * sinYaw;
    z_ = cosRoll * cosPitch * sinYaw - sinRoll * sinPitch * cosYaw;
    w_ = cosRoll * cosPitch * cosYaw + sinRoll * sinPitch * sinYaw;
  }
};
}
