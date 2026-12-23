#pragma once
#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include <limits>
#include <cmath>
#define RCLCPP_INFO(...) do {} while (0)
#define RCLCPP_WARN(...) do {} while (0)
#define RCLCPP_ERROR(...) do {} while (0)
#define RCLCPP_FATAL(...) do {} while (0)
#define RCLCPP_DEBUG(...) do {} while (0)
namespace rclcpp {
struct Logger {};
inline Logger get_logger(const char *) {return {};}
struct Clock { using SharedPtr = std::shared_ptr<Clock>; };
struct Parameter {};
struct Duration { double s = 0.0; };
namespace node_interfaces { struct OnSetParametersCallbackHandle { using SharedPtr = std::shared_ptr<OnSetParametersCallbackHandle>; }; }
}
namespace rcl_interfaces { namespace msg { struct SetParametersResult { bool successful = true; std::string reason; }; } }
#include "rclcpp_lifecycle/lifecycle_node.hpp"
