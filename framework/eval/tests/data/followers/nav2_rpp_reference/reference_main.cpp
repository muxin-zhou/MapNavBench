// Reference driver for tests/test_followers_nav2_rpp_port.py (written for mapnav_eval; not part of Nav2).
// Test driver: Nav2's ORIGINAL RegulatedPurePursuitController (regulated_pure_pursuit_controller.cpp, path_handler.cpp,
// regulation_functions.hpp, compiled unmodified against stand-in ROS headers) and SimpleGoalChecker::isGoalReached.
// Reads commands on stdin, writes one line per step. Commands:
//   C <costmap side m>            the local costmap's size (the plan crop is half of it)
//   P key value ...               Parameters fields
//   D <control_duration s>
//   N <n> then n triples x y yaw  setPlan (frame "odom")
//   R                             reset()
//   S rx ry ryaw vx wz xytol      computeVelocityCommands at that pose and measured speed
//   G xytol yawtol stateful symmetric n, then n lines qx qy qyaw gx gy gyaw
//                                 SimpleGoalChecker::isGoalReached: one fresh checker, n queries in order
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "nav2_regulated_pure_pursuit_controller/regulated_pure_pursuit_controller.hpp"
#include "angles/angles.h"

rclcpp::Logger rclcpp_lifecycle::LifecycleNode::get_logger() {return {};}

namespace nav2_regulated_pure_pursuit_controller
{
ParameterHandler::ParameterHandler(
  rclcpp_lifecycle::LifecycleNode::SharedPtr, std::string &, rclcpp::Logger &, const double)
: params_() {}                       // every field zero until the driver's P command sets it
ParameterHandler::~ParameterHandler() {}
CollisionChecker::CollisionChecker(
  rclcpp_lifecycle::LifecycleNode::SharedPtr, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
  Parameters * params)
: costmap_ros_(costmap_ros), costmap_(costmap_ros->getCostmap()), params_(params) {}
bool CollisionChecker::isCollisionImminent(
  const geometry_msgs::msg::PoseStamped &, const double &, const double &, const double &) {return false;}
bool CollisionChecker::inCollision(const double &, const double &, const double &) {return false;}
#include "costatpose_extracted.inc"
}  // namespace nav2_regulated_pure_pursuit_controller

namespace nav2_controller
{
struct SimpleGoalChecker {
  double xy_goal_tolerance_ = 0.25, yaw_goal_tolerance_ = 0.25;
  bool stateful_ = true, check_xy_ = true, symmetric_yaw_tolerance_ = false;
  double xy_goal_tolerance_sq_ = 0.0625;
  bool isGoalReached(const geometry_msgs::msg::Pose & query_pose, const geometry_msgs::msg::Pose & goal_pose,
                     const geometry_msgs::msg::Twist & velocity);
};
#include "goalchecker_extracted.inc"
}  // namespace nav2_controller

using namespace nav2_regulated_pure_pursuit_controller;

struct TestRPP : public RegulatedPurePursuitController
{
  void setup(std::shared_ptr<tf2_ros::Buffer> tf, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> cm)
  {
    costmap_ros_ = cm;
    costmap_ = cm->getCostmap();
    tf_ = tf;
    std::string name = "FollowPath";
    rclcpp::Logger lg;
    param_handler_ = std::make_unique<ParameterHandler>(nullptr, name, lg, cm->getCostmap()->getSizeInMetersX());
    params_ = param_handler_->getParams();
    path_handler_ = std::make_unique<PathHandler>(tf2::durationFromSec(0.1), tf_, costmap_ros_);
    collision_checker_ = std::make_unique<CollisionChecker>(nullptr, costmap_ros_, params_);
    goal_dist_tol_ = 0.25;
    control_duration_ = 0.05;
    global_path_pub_ = std::make_shared<rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::Path>>();
    carrot_pub_ = std::make_shared<rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PointStamped>>();
    curvature_carrot_pub_ = std::make_shared<rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PointStamped>>();
    is_rotating_to_heading_pub_ = std::make_shared<rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::Bool>>();
  }
  Parameters * P() {return params_;}
  void setDuration(double d) {control_duration_ = d;}
  bool rotating() const {return is_rotating_to_heading_;}
  bool reachedXY() const {return has_reached_xy_tolerance_;}
  size_t planSize() {return path_handler_->getPlan().poses.size();}
};

struct TestGoalChecker : public nav2_core::GoalChecker
{
  double xy = 0.25;
  bool getTolerances(geometry_msgs::msg::Pose & pt, geometry_msgs::msg::Twist &) override
  {
    pt.position.x = xy;
    pt.position.y = xy;
    return true;
  }
};

static geometry_msgs::msg::Quaternion yawQ(double yaw)
{
  tf2::Quaternion q;
  q.setRPY(0, 0, yaw);
  return tf2::toMsg(q);
}

static void setParam(Parameters * p, const std::string & k, double v)
{
  std::map<std::string, double *> d = {
    {"desired_linear_vel", &p->desired_linear_vel}, {"base_desired_linear_vel", &p->base_desired_linear_vel},
    {"lookahead_dist", &p->lookahead_dist}, {"rotate_to_heading_angular_vel", &p->rotate_to_heading_angular_vel},
    {"max_lookahead_dist", &p->max_lookahead_dist}, {"min_lookahead_dist", &p->min_lookahead_dist},
    {"lookahead_time", &p->lookahead_time}, {"min_approach_linear_velocity", &p->min_approach_linear_velocity},
    {"approach_velocity_scaling_dist", &p->approach_velocity_scaling_dist},
    {"max_allowed_time_to_collision_up_to_carrot", &p->max_allowed_time_to_collision_up_to_carrot},
    {"cost_scaling_dist", &p->cost_scaling_dist}, {"cost_scaling_gain", &p->cost_scaling_gain},
    {"inflation_cost_scaling_factor", &p->inflation_cost_scaling_factor},
    {"regulated_linear_scaling_min_radius", &p->regulated_linear_scaling_min_radius},
    {"regulated_linear_scaling_min_speed", &p->regulated_linear_scaling_min_speed},
    {"curvature_lookahead_dist", &p->curvature_lookahead_dist}, {"max_angular_accel", &p->max_angular_accel},
    {"cancel_deceleration", &p->cancel_deceleration}, {"rotate_to_heading_min_angle", &p->rotate_to_heading_min_angle},
    {"max_robot_pose_search_dist", &p->max_robot_pose_search_dist}, {"transform_tolerance", &p->transform_tolerance}};
  std::map<std::string, bool *> b = {
    {"use_velocity_scaled_lookahead_dist", &p->use_velocity_scaled_lookahead_dist},
    {"use_regulated_linear_velocity_scaling", &p->use_regulated_linear_velocity_scaling},
    {"use_cost_regulated_linear_velocity_scaling", &p->use_cost_regulated_linear_velocity_scaling},
    {"use_fixed_curvature_lookahead", &p->use_fixed_curvature_lookahead},
    {"use_rotate_to_heading", &p->use_rotate_to_heading}, {"use_cancel_deceleration", &p->use_cancel_deceleration},
    {"allow_reversing", &p->allow_reversing}, {"interpolate_curvature_after_goal", &p->interpolate_curvature_after_goal},
    {"use_collision_detection", &p->use_collision_detection}, {"stateful", &p->stateful}};
  if (d.count(k)) {*d[k] = v; return;}
  if (b.count(k)) {*b[k] = (v != 0.0); return;}
  std::cerr << "unknown parameter " << k << "\n";
  std::exit(2);
}

int main()
{
  auto tf = std::make_shared<tf2_ros::Buffer>();
  auto cm = std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  std::unique_ptr<TestRPP> rpp;
  TestGoalChecker gc;
  std::string line;
  std::cout.precision(17);
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd;
    if (!(in >> cmd)) {continue;}
    if (cmd == "C") {
      double side; in >> side; cm->costmap.size_x = side; cm->costmap.size_y = side;
      rpp = std::make_unique<TestRPP>(); rpp->setup(tf, cm);
    } else if (cmd == "P") {
      std::string k; double v;
      while (in >> k >> v) {setParam(rpp->P(), k, v);}
    } else if (cmd == "D") {
      double d; in >> d; rpp->setDuration(d);
    } else if (cmd == "N") {
      size_t n; in >> n;
      nav_msgs::msg::Path path; path.header.frame_id = "odom";
      for (size_t i = 0; i < n; ++i) {
        std::getline(std::cin, line); std::istringstream pin(line);
        double x, y, yaw; pin >> x >> y >> yaw;
        geometry_msgs::msg::PoseStamped ps; ps.header.frame_id = "odom";
        ps.pose.position.x = x; ps.pose.position.y = y; ps.pose.orientation = yawQ(yaw);
        path.poses.push_back(ps);
      }
      rpp->setPlan(path);
    } else if (cmd == "R") {
      rpp->reset();
    } else if (cmd == "S") {
      double rx, ry, ryaw, vx, wz, xytol; in >> rx >> ry >> ryaw >> vx >> wz >> xytol;
      tf->rx = rx; tf->ry = ry; tf->ryaw = ryaw;
      geometry_msgs::msg::PoseStamped pose; pose.header.frame_id = "odom";
      pose.pose.position.x = rx; pose.pose.position.y = ry; pose.pose.orientation = yawQ(ryaw);
      geometry_msgs::msg::Twist speed; speed.linear.x = vx; speed.angular.z = wz;
      gc.xy = xytol;
      try {
        auto out = rpp->computeVelocityCommands(pose, speed, &gc);
        std::cout << "OK " << out.twist.linear.x << " " << out.twist.angular.z << " " << rpp->rotating() << " "
                  << rpp->reachedXY() << " " << rpp->planSize() << "\n";
      } catch (const nav2_core::InvalidPath & e) {
        std::cout << "INVALID " << rpp->planSize() << "\n";
      }
    } else if (cmd == "G") {
      double xytol, yawtol; int stateful, symmetric; size_t n; in >> xytol >> yawtol >> stateful >> symmetric >> n;
      nav2_controller::SimpleGoalChecker chk;
      chk.xy_goal_tolerance_ = xytol; chk.yaw_goal_tolerance_ = yawtol; chk.stateful_ = stateful != 0;
      chk.symmetric_yaw_tolerance_ = symmetric != 0;
      chk.xy_goal_tolerance_sq_ = xytol * xytol;
      std::ostringstream o; o << "GOAL";
      for (size_t i = 0; i < n; ++i) {
        std::getline(std::cin, line); std::istringstream qin(line);
        double qx, qy, qyaw, gx, gy, gyaw; qin >> qx >> qy >> qyaw >> gx >> gy >> gyaw;
        geometry_msgs::msg::Pose q, g; q.position.x = qx; q.position.y = qy; q.orientation = yawQ(qyaw);
        g.position.x = gx; g.position.y = gy; g.orientation = yawQ(gyaw);
        o << " " << chk.isGoalReached(q, g, geometry_msgs::msg::Twist());
      }
      std::cout << o.str() << "\n";
    }
  }
  return 0;
}
