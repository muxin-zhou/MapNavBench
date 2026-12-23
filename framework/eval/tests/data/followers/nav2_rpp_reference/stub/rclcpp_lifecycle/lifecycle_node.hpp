#pragma once
#include <memory>
#include <string>
namespace rclcpp { struct Logger; }
namespace rclcpp_lifecycle {
template<class M> struct LifecyclePublisher {
  template<class P> void publish(const P &) {}
  void on_activate() {}
  void on_deactivate() {}
};
struct LifecycleNode {
  using SharedPtr = std::shared_ptr<LifecycleNode>;
  using WeakPtr = std::weak_ptr<LifecycleNode>;
  template<class T> bool get_parameter(const std::string &, T &) {return false;}
  template<class M, class Q> std::shared_ptr<LifecyclePublisher<M>> create_publisher(const std::string &, Q) {
    return std::make_shared<LifecyclePublisher<M>>();
  }
  rclcpp::Logger get_logger();
};
}
