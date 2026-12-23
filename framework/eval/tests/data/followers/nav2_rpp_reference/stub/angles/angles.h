#pragma once
// Stand-in for ros/angles (the two functions Nav2's code here calls), same arithmetic as angles.h.
#include <cmath>
namespace angles {
static inline double normalize_angle(double angle)
{
  const double r = std::fmod(angle + M_PI, 2.0 * M_PI);
  return r <= 0.0 ? r + M_PI : r - M_PI;
}
static inline double shortest_angular_distance(double from, double to) {return normalize_angle(to - from);}
}
