#pragma once
#include <stdexcept>
#include <string>
namespace nav2_core {
struct ControllerException : public std::runtime_error { explicit ControllerException(const std::string & s) : std::runtime_error(s) {} };
struct NoValidControl : public ControllerException { using ControllerException::ControllerException; };
struct InvalidPath : public ControllerException { using ControllerException::ControllerException; };
struct ControllerTFError : public ControllerException { using ControllerException::ControllerException; };
}
