#pragma once
#include <vector>
#include "geometry_msgs/msg/point.hpp"
namespace nav_msgs { namespace msg { struct Path { std_msgs::msg::Header header; std::vector<geometry_msgs::msg::PoseStamped> poses; }; } }
