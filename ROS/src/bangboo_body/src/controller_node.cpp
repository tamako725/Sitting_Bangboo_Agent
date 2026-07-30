// Copyright 2026 zero
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

namespace
{
constexpr double kPi = 3.14159265358979323846;

enum class AngleMode
{
  NoCircle,
  Degree,
  Radian,
};

struct PidConfig
{
  double kp{0.0};
  double ki{0.0};
  double kd{0.0};
  double max_output{0.0};
  double integral_limit{0.0};
  double deadband{0.0};
  double output_lpf_rc{0.0};
  double derivative_lpf_rc{0.0};
  bool derivative_on_measurement{true};
  AngleMode angle_mode{AngleMode::NoCircle};
};

struct PidState
{
  double measure{0.0};
  double target{0.0};
  double error{0.0};
  double last_error{0.0};
  double last_measure{0.0};
  double p_out{0.0};
  double i_out{0.0};
  double d_out{0.0};
  double last_d_out{0.0};
  double output{0.0};
  double last_output{0.0};
};

std::string lower_copy(std::string text)
{
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
  });
  return text;
}

AngleMode parse_angle_mode(const std::string & text)
{
  const auto mode = lower_copy(text);
  if (mode == "radian" || mode == "rad") {
    return AngleMode::Radian;
  }
  if (mode == "degree" || mode == "deg" || mode == "angle") {
    return AngleMode::Degree;
  }
  return AngleMode::NoCircle;
}

double wrap_error(double error, AngleMode mode)
{
  double period = 0.0;
  if (mode == AngleMode::Degree) {
    period = 360.0;
  } else if (mode == AngleMode::Radian) {
    period = 2.0 * kPi;
  } else {
    return error;
  }

  while (error > period * 0.5) {
    error -= period;
  }
  while (error < -period * 0.5) {
    error += period;
  }
  return error;
}

bool parse_scalar(const std::string & text, double & value)
{
  std::istringstream direct(text);
  if (direct >> value) {
    return true;
  }

  const auto equal_pos = text.find('=');
  if (equal_pos == std::string::npos) {
    return false;
  }
  std::istringstream keyed(text.substr(equal_pos + 1));
  keyed >> value;
  return !keyed.fail();
}

class PidController
{
public:
  void configure(const PidConfig & config)
  {
    config_ = config;
    reset();
  }

  void reset()
  {
    state_ = PidState{};
  }

  double calculate(double measure, double target, double dt)
  {
    if (!std::isfinite(dt) || dt <= 0.0) {
      dt = 1e-3;
    }

    state_.measure = measure;
    state_.target = target;
    state_.error = wrap_error(target - measure, config_.angle_mode);

    if (std::abs(state_.error) <= config_.deadband) {
      state_.p_out = 0.0;
      state_.d_out = 0.0;
      state_.output = 0.0;
      update_last(measure);
      return state_.output;
    }

    state_.p_out = config_.kp * state_.error;
    state_.i_out += config_.ki * state_.error * dt;
    if (config_.integral_limit > 0.0) {
      state_.i_out = std::clamp(state_.i_out, -config_.integral_limit, config_.integral_limit);
    }

    if (config_.derivative_on_measurement) {
      state_.d_out = config_.kd * (state_.last_measure - measure) / dt;
    } else {
      state_.d_out = config_.kd * (state_.error - state_.last_error) / dt;
    }

    if (config_.derivative_lpf_rc > 0.0) {
      state_.d_out = state_.d_out * dt / (config_.derivative_lpf_rc + dt) +
        state_.last_d_out * config_.derivative_lpf_rc / (config_.derivative_lpf_rc + dt);
    }

    state_.output = state_.p_out + state_.i_out + state_.d_out;
    if (config_.output_lpf_rc > 0.0) {
      state_.output = state_.output * dt / (config_.output_lpf_rc + dt) +
        state_.last_output * config_.output_lpf_rc / (config_.output_lpf_rc + dt);
    }
    if (config_.max_output > 0.0) {
      state_.output = std::clamp(state_.output, -config_.max_output, config_.max_output);
    }

    update_last(measure);
    return state_.output;
  }

  const PidConfig & config() const {return config_;}
  const PidState & state() const {return state_;}

private:
  void update_last(double measure)
  {
    state_.last_measure = measure;
    state_.last_error = state_.error;
    state_.last_d_out = state_.d_out;
    state_.last_output = state_.output;
  }

  PidConfig config_;
  PidState state_;
};

struct FeedforwardConfig
{
  double c0{0.0};
  double c1{0.0};
  double c2{0.0};
  double max_output{0.0};
  double lpf_rc{0.0};
};

struct FeedforwardState
{
  double ref{0.0};
  double last_ref{0.0};
  double ref_dot{0.0};
  double last_ref_dot{0.0};
  double ref_ddot{0.0};
  double output{0.0};
};

class FeedforwardController
{
public:
  void configure(const FeedforwardConfig & config)
  {
    config_ = config;
    reset();
  }

  void reset()
  {
    state_ = FeedforwardState{};
  }

  double calculate(double target, double dt)
  {
    if (!std::isfinite(dt) || dt <= 0.0) {
      dt = 1e-3;
    }

    if (config_.lpf_rc > 0.0) {
      state_.ref = target * dt / (config_.lpf_rc + dt) + state_.ref * config_.lpf_rc /
        (config_.lpf_rc + dt);
    } else {
      state_.ref = target;
    }

    state_.ref_dot = (state_.ref - state_.last_ref) / dt;
    state_.ref_ddot = (state_.ref_dot - state_.last_ref_dot) / dt;
    state_.output = config_.c0 * state_.ref + config_.c1 * state_.ref_dot + config_.c2 *
      state_.ref_ddot;
    if (config_.max_output > 0.0) {
      state_.output = std::clamp(state_.output, -config_.max_output, config_.max_output);
    }
    state_.last_ref = state_.ref;
    state_.last_ref_dot = state_.ref_dot;
    return state_.output;
  }

  const FeedforwardState & state() const {return state_;}

private:
  FeedforwardConfig config_;
  FeedforwardState state_;
};
class ControllerNode : public rclcpp::Node
{
public:
  ControllerNode()
  : Node("controller_node")
  {
    measurement_topic_ = declare_parameter<std::string>("measurement_topic",
        "controller/measurement");
    target_topic_ = declare_parameter<std::string>("target_topic", "controller/target");
    output_topic_ = declare_parameter<std::string>("output_topic", "controller/output");
    status_topic_ = declare_parameter<std::string>("status_topic", "controller/status");
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 200.0);
    measurement_timeout_ms_ = declare_parameter<int>("measurement_timeout_ms", 500);
    enabled_ = declare_parameter<bool>("start_enabled", false);
    target_ = declare_parameter<double>("target", 0.0);
    output_offset_ = declare_parameter<double>("output_offset", 0.0);
    output_scale_ = declare_parameter<double>("output_scale", 1.0);

    PidConfig pid_config;
    pid_config.kp = declare_parameter<double>("pid.kp", 0.0);
    pid_config.ki = declare_parameter<double>("pid.ki", 0.0);
    pid_config.kd = declare_parameter<double>("pid.kd", 0.0);
    pid_config.max_output = declare_parameter<double>("pid.max_output", 0.0);
    pid_config.integral_limit = declare_parameter<double>("pid.integral_limit", 0.0);
    pid_config.deadband = declare_parameter<double>("pid.deadband", 0.0);
    pid_config.output_lpf_rc = declare_parameter<double>("pid.output_lpf_rc", 0.0);
    pid_config.derivative_lpf_rc = declare_parameter<double>("pid.derivative_lpf_rc", 0.0);
    pid_config.derivative_on_measurement = declare_parameter<bool>("pid.derivative_on_measurement",
        true);
    pid_config.angle_mode = parse_angle_mode(declare_parameter<std::string>("pid.angle_mode",
        "no_circle"));
    pid_.configure(pid_config);

    FeedforwardConfig feedforward_config;
    feedforward_config.c0 = declare_parameter<double>("feedforward.c0", 0.0);
    feedforward_config.c1 = declare_parameter<double>("feedforward.c1", 0.0);
    feedforward_config.c2 = declare_parameter<double>("feedforward.c2", 0.0);
    feedforward_config.max_output = declare_parameter<double>("feedforward.max_output", 0.0);
    feedforward_config.lpf_rc = declare_parameter<double>("feedforward.lpf_rc", 0.0);
    feedforward_.configure(feedforward_config);

    measurement_sub_ = create_subscription<std_msgs::msg::String>(
      measurement_topic_, rclcpp::QoS(50), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_measurement(msg->data);
      });
    target_sub_ = create_subscription<std_msgs::msg::String>(
      target_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_target(msg->data);
      });
    output_pub_ = create_publisher<std_msgs::msg::String>(output_topic_, rclcpp::QoS(10));
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(10));

    last_control_time_ = now();
    control_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / std::max(1.0, control_rate_hz_))),
      [this]() {update_control();});

    RCLCPP_INFO(
      get_logger(), "generic controller ready. measurement=%s target=%s output=%s",
      measurement_topic_.c_str(), target_topic_.c_str(), output_topic_.c_str());
  }

private:
  void handle_measurement(const std::string & text)
  {
    double value = 0.0;
    if (!parse_scalar(text, value)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "ignore malformed measurement: %s",
          text.c_str());
      return;
    }
    measurement_ = value;
    has_measurement_ = true;
    last_measurement_time_ = now();
  }

  void handle_target(const std::string & text)
  {
    std::istringstream iss(text);
    std::string command;
    iss >> command;
    const auto lower_command = lower_copy(command);

    if (lower_command == "start" || lower_command == "run") {
      enabled_ = true;
      return;
    }
    if (lower_command == "stop") {
      enabled_ = false;
      reset_controllers();
      publish_output(0.0);
      return;
    }
    if (lower_command == "reset") {
      reset_controllers();
      return;
    }
    if (lower_command == "hold") {
      if (has_measurement_) {
        target_ = measurement_;
        enabled_ = true;
        reset_controllers();
      }
      return;
    }
    if (lower_command == "pid") {
      auto config = pid_.config();
      if (iss >> config.kp >> config.ki >> config.kd) {
        pid_.configure(config);
      } else {
        RCLCPP_WARN(get_logger(), "usage: pid <kp> <ki> <kd>");
      }
      return;
    }
    if (lower_command == "status") {
      publish_status();
      return;
    }

    double value = 0.0;
    if (lower_command == "target" || lower_command == "set") {
      if (!(iss >> value)) {
        RCLCPP_WARN(get_logger(), "usage: target <value>");
        return;
      }
    } else if (!parse_scalar(text, value)) {
      RCLCPP_WARN(get_logger(), "unknown target command: %s", text.c_str());
      return;
    }

    target_ = value;
    enabled_ = true;
  }

  bool measurement_timed_out() const
  {
    if (!has_measurement_) {
      return true;
    }
    return (now() - last_measurement_time_).nanoseconds() >
           static_cast<int64_t>(measurement_timeout_ms_) * 1000000LL;
  }

  void update_control()
  {
    const auto current_time = now();
    auto dt = (current_time - last_control_time_).seconds();
    last_control_time_ = current_time;
    if (dt <= 0.0) {
      dt = 1.0 / std::max(1.0, control_rate_hz_);
    }

    if (!enabled_ || measurement_timed_out()) {
      publish_status();
      return;
    }

    const auto pid_output = pid_.calculate(measurement_, target_, dt);
    const auto feedforward_output = feedforward_.calculate(target_, dt);
    publish_output(output_offset_ + output_scale_ * (pid_output + feedforward_output));
    publish_status();
  }

  void reset_controllers()
  {
    pid_.reset();
    feedforward_.reset();
  }

  void publish_output(double output)
  {
    last_output_ = output;
    std_msgs::msg::String msg;
    std::ostringstream oss;
    oss << std::setprecision(10) << output;
    msg.data = oss.str();
    output_pub_->publish(msg);
  }

  void publish_status()
  {
    const auto & pid_state = pid_.state();
    std_msgs::msg::String msg;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "enabled=" << (enabled_ ? "true" : "false")
        << " measurement=" << (has_measurement_ && !measurement_timed_out() ? "online" : "offline")
        << " target=" << target_
        << " measure=" << measurement_
        << " error=" << pid_state.error
        << " output=" << last_output_
        << " p=" << pid_state.p_out
        << " i=" << pid_state.i_out
        << " d=" << pid_state.d_out;
    msg.data = oss.str();
    status_pub_->publish(msg);
  }

  std::string measurement_topic_;
  std::string target_topic_;
  std::string output_topic_;
  std::string status_topic_;
  double control_rate_hz_{200.0};
  int measurement_timeout_ms_{500};
  bool enabled_{false};
  bool has_measurement_{false};
  double target_{0.0};
  double measurement_{0.0};
  double last_output_{0.0};
  double output_offset_{0.0};
  double output_scale_{1.0};
  PidController pid_;
  FeedforwardController feedforward_;
  rclcpp::Time last_measurement_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_control_time_{0, 0, RCL_ROS_TIME};

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr measurement_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr target_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr output_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<ControllerNode>());
  } catch (const std::exception & ex) {
    std::cerr << "controller_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
