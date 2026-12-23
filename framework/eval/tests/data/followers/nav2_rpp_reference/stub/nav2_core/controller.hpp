#pragma once
#include <memory>
#include <string>
#include "rclcpp/rclcpp.hpp"
#include "tf2_ros/buffer.h"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav_msgs/msg/path.hpp"
namespace nav2_core {
class GoalChecker { public: virtual ~GoalChecker() = default;
  virtual bool getTolerances(geometry_msgs::msg::Pose & pose_tolerance, geometry_msgs::msg::Twist & vel_tolerance) = 0; };
class Controller { public: virtual ~Controller() = default;
  virtual void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr &, std::string, std::shared_ptr<tf2_ros::Buffer>,
                         std::shared_ptr<nav2_costmap_2d::Costmap2DROS>) = 0;
  virtual void cleanup() = 0; virtual void activate() = 0; virtual void deactivate() = 0;
  virtual geometry_msgs::msg::TwistStamped computeVelocityCommands(const geometry_msgs::msg::PoseStamped &,
    const geometry_msgs::msg::Twist &, nav2_core::GoalChecker *) = 0;
  virtual bool cancel() {return true;}
  virtual void setPlan(const nav_msgs::msg::Path &) = 0;
  virtual void setSpeedLimit(const double &, const bool &) = 0;
  virtual void reset() {}
};
}
