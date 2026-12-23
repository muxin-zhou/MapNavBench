#pragma once
#include <string>
namespace std_msgs { namespace msg { struct Header { std::string frame_id; double stamp = 0.0; }; } }
namespace geometry_msgs { namespace msg {
struct Point { double x = 0.0, y = 0.0, z = 0.0; };
struct Vector3 { double x = 0.0, y = 0.0, z = 0.0; };
struct Quaternion { double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
  bool operator==(const Quaternion & o) const {return x == o.x && y == o.y && z == o.z && w == o.w;}
  bool operator!=(const Quaternion & o) const {return !(*this == o);} };
struct Pose { Point position; Quaternion orientation; };
struct PoseStamped { std_msgs::msg::Header header; Pose pose; };
struct PointStamped { std_msgs::msg::Header header; Point point; };
struct Pose2D { double x = 0.0, y = 0.0, theta = 0.0; };
struct Twist { Vector3 linear; Vector3 angular; };
struct TwistStamped { std_msgs::msg::Header header; Twist twist; };
} }
