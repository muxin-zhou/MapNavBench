#pragma once
#include "tf2_ros/buffer.h"
#include "nav_msgs/msg/path.hpp"
#include <memory>
#include <mutex>
#include <string>
namespace nav2_costmap_2d {
static constexpr unsigned char NO_INFORMATION = 255;
static constexpr unsigned char LETHAL_OBSTACLE = 254;
static constexpr unsigned char INSCRIBED_INFLATED_OBSTACLE = 253;
static constexpr unsigned char FREE_SPACE = 0;
struct Costmap2D {
  using mutex_t = std::recursive_mutex;
  double size_x = 3.0, size_y = 3.0;
  mutex_t m;
  double getSizeInMetersX() const {return size_x;}
  double getSizeInMetersY() const {return size_y;}
  mutex_t * getMutex() {return &m;}
  bool worldToMap(double, double, unsigned int & mx, unsigned int & my) const {mx = 0; my = 0; return true;}
  unsigned char getCost(unsigned int, unsigned int) const {return FREE_SPACE;}
};
struct LayeredCostmap { double getInscribedRadius() const {return 0.1;} };
struct Costmap2DROS {
  Costmap2D costmap; LayeredCostmap layered; std::string base = "base_link";
  Costmap2D * getCostmap() {return &costmap;}
  LayeredCostmap * getLayeredCostmap() {return &layered;}
  std::string getBaseFrameID() const {return base;}
};
}
