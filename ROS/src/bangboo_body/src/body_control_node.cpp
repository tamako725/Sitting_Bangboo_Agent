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
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include "bangboo_body/msg/body_motor_command.hpp"
#include "bangboo_body/msg/body_motor_control.hpp"
#include "bangboo_body/msg/body_motor_state.hpp"

namespace bangboo_body
{
namespace
{
struct EarTarget
{
  double left_roll_deg{0.0};
  double left_pitch_deg{0.0};
  double right_roll_deg{0.0};
  double right_pitch_deg{0.0};
};

struct AxisState
{
  bool active{true};
  std::string name;
  uint32_t motor_can_id{0};
  uint32_t master_id{0};
  rclcpp::Time last_feedback_time{0, 0, RCL_ROS_TIME};
  rclcpp::Time previous_feedback_time{0, 0, RCL_ROS_TIME};
  bool has_feedback{false};
  bool online{false};
  int state{-1};
  int id{-1};
  double position{0.0};
  double velocity{0.0};
  double torque{0.0};
  double feedback_hz{0.0};
  double mit_position{0.0};
  double neutral_position{0.0};
  double mit_position_min{-0.7};
  double mit_position_max{0.7};
  double mit_velocity{0.0};
  double mit_kp{3.0};
  double mit_kd{0.2};
  double mit_torque{0.0};
  double position_sign{1.0};
  rclcpp::Time last_enable_time{0, 0, RCL_ROS_TIME};
  int enable_attempts{0};
  bool offline_reported{false};
};

bool read_number_after_key(const std::string & text, const std::string & key, double & value)
{
  const auto pos = text.find(key);
  if (pos == std::string::npos) {
    return false;
  }
  std::istringstream iss(text.substr(pos + key.size()));
  iss >> value;
  return !iss.fail();
}

std::string shell_quote(const std::string & text)
{
  std::string quoted = "'";
  for (const char c : text) {
    if (c == '\'') {
      quoted += "'\\''";
    } else {
      quoted += c;
    }
  }
  quoted += "'";
  return quoted;
}
}  // namespace

class BodyControlNode : public rclcpp::Node
{
public:
  BodyControlNode()
  : Node("body_control_node")
  {
    feedback_log_path_ = declare_parameter<std::string>("feedback_log_path",
        "/tmp/body_axis_feedback.log");
    control_topic_ = declare_parameter<std::string>("control_topic", "body_control/test_command");
    test_control_topic_ = declare_parameter<std::string>("test_control_topic", control_topic_);
    external_target_topic_ = declare_parameter<std::string>(
      "external_target_topic", "body_control/external_targets");
    wait_for_external_target_before_enable_ = declare_parameter<bool>(
      "wait_for_external_target_before_enable", true);
    activation_requested_ = !wait_for_external_target_before_enable_;
    open_feedback_terminal_ = declare_parameter<bool>("open_feedback_terminal", true);
    startup_check_period_ms_ = declare_parameter<int>("startup_check_period_ms", 100);
    enable_retry_period_ms_ = declare_parameter<int>("enable_retry_period_ms", 200);
    offline_timeout_ms_ = declare_parameter<int>("offline_timeout_ms", 1000);
    disable_period_ms_ = declare_parameter<int>("disable_period_ms", 10);
    recovery_min_hz_ = declare_parameter<double>("recovery_min_hz", 80.0);
    print_period_ms_ = declare_parameter<int>("print_period_ms", 100);
    takeover_hold_seconds_ = std::max(0.0, declare_parameter<double>(
        "agent_takeover_hold_seconds", 0.5));
    takeover_transition_seconds_ = std::max(0.1, declare_parameter<double>(
        "agent_takeover_transition_seconds", 3.0));
    takeover_rate_hz_ = std::max(10.0, declare_parameter<double>(
        "agent_takeover_rate_hz", 100.0));
    max_agent_target_velocity_ = std::max(0.01, declare_parameter<double>(
        "agent_max_target_velocity", 0.5));
    motor_command_topic_ = declare_parameter<std::string>(
      "motor_command_topic", "/body_motors/command");
    motor_control_topic_ = declare_parameter<std::string>(
      "motor_control_topic", "/body_motors/control");
    motor_state_topic_ = declare_parameter<std::string>("motor_state_topic", "/body_motors/state");
    ear_target_topic_ = declare_parameter<std::string>("ear_target_topic",
        "body_motion/ear_target");
    ear_command_topic_ = declare_parameter<std::string>(
      "ear_command_topic", "/ear_servo/command");
    left_ear_roll_sign_ = declare_parameter<double>("left_ear_roll_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    left_ear_pitch_sign_ = declare_parameter<double>("left_ear_pitch_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    right_ear_roll_sign_ = declare_parameter<double>("right_ear_roll_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    right_ear_pitch_sign_ = declare_parameter<double>("right_ear_pitch_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    init_default_axes();
    configure_axes();
    start_time_ = now();

    feedback_log_.open(feedback_log_path_, std::ios::out | std::ios::trunc);
    if (!feedback_log_.is_open()) {
      throw std::runtime_error("failed to open body feedback log: " + feedback_log_path_);
    }
    feedback_log_ << "body axis feedback" << std::endl;

    test_control_sub_ = create_subscription<std_msgs::msg::String>(
      test_control_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_control_command(msg->data);
      });
    if (control_topic_ != test_control_topic_) {
      legacy_control_sub_ = create_subscription<std_msgs::msg::String>(
        control_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
          handle_control_command(msg->data);
        });
    }
    external_target_sub_ = create_subscription<std_msgs::msg::String>(
      external_target_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_external_target(msg->data);
      });
    ear_target_sub_ = create_subscription<std_msgs::msg::String>(
      ear_target_topic_, rclcpp::QoS(50), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_ear_target(msg->data);
      });
    ear_command_pub_ = create_publisher<std_msgs::msg::String>(
      ear_command_topic_, rclcpp::QoS(10));
    motor_command_pub_ = create_publisher<msg::BodyMotorCommand>(motor_command_topic_, rclcpp::QoS(10));
    motor_control_pub_ = create_publisher<msg::BodyMotorControl>(motor_control_topic_, rclcpp::QoS(10));
    motor_state_sub_ = create_subscription<msg::BodyMotorState>(
      motor_state_topic_, rclcpp::SensorDataQoS(),
      [this](msg::BodyMotorState::ConstSharedPtr message) {handle_motor_state(*message);});

    if (open_feedback_terminal_) {
      open_feedback_terminal();
    }
    startup_timer_ = create_wall_timer(
      std::chrono::milliseconds(startup_check_period_ms_),
      [this]() {start_control_when_ready();});
    disable_timer_ = create_wall_timer(
      std::chrono::milliseconds(disable_period_ms_),
      [this]() {enforce_offline_disable();});
    print_timer_ = create_wall_timer(
      std::chrono::milliseconds(print_period_ms_),
      [this]() {write_feedback_snapshot();});
    const auto takeover_period = std::chrono::duration<double>(1.0 / takeover_rate_hz_);
    takeover_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::microseconds>(takeover_period),
      [this]() {update_agent_takeover();});
    RCLCPP_INFO(
      get_logger(),
      "body control ready. test_topic=%s external_topic=%s offline_timeout=%.1fs "
      "enable_retry=%.1fs recovery_min_hz=%.1f yaw=0x%03X roll=0x%03X "
      "pitch=0x%03X takeover_hold=%.2fs transition=%.2fs max_velocity=%.2frad/s",
      test_control_topic_.c_str(), external_target_topic_.c_str(),
      static_cast<double>(offline_timeout_ms_) / 1000.0,
      static_cast<double>(enable_retry_period_ms_) / 1000.0, recovery_min_hz_,
      axes_[0].motor_can_id, axes_[1].motor_can_id, axes_[2].motor_can_id,
      takeover_hold_seconds_, takeover_transition_seconds_, max_agent_target_velocity_);
  }

private:
  void init_default_axes()
  {
    axes_[0].name = "yaw";
    axes_[0].motor_can_id = 0x03;
    axes_[0].master_id = 0x13;
    axes_[0].mit_position_min = -0.7;
    axes_[0].mit_position_max = 0.7;

    axes_[1].name = "roll";
    axes_[1].motor_can_id = 0x02;
    axes_[1].master_id = 0x12;
    axes_[1].mit_position_min = -0.54;
    axes_[1].mit_position_max = 0.54;

    axes_[2].name = "pitch";
    axes_[2].motor_can_id = 0x01;
    axes_[2].master_id = 0x11;
    axes_[2].mit_position_min = -0.4;
    axes_[2].mit_position_max = 0.5;
  }

  void configure_axes()
  {
    for (auto & axis : axes_) {
      axis.active = declare_parameter<bool>(axis.name + ".active", true);
      axis.motor_can_id = static_cast<uint32_t>(declare_parameter<int>(axis.name + ".motor_can_id",
          axis.motor_can_id));
      axis.master_id = static_cast<uint32_t>(declare_parameter<int>(axis.name + ".master_id",
          axis.master_id));
      axis.mit_position = declare_parameter<double>(axis.name + ".mit_position", axis.mit_position);
      axis.neutral_position = declare_parameter<double>(
        axis.name + ".neutral_position", axis.neutral_position);
      axis.mit_position_min = declare_parameter<double>(axis.name + ".mit_position_min",
          axis.mit_position_min);
      axis.mit_position_max = declare_parameter<double>(axis.name + ".mit_position_max",
          axis.mit_position_max);
      axis.mit_velocity = declare_parameter<double>(axis.name + ".mit_velocity", axis.mit_velocity);
      axis.mit_kp = declare_parameter<double>(axis.name + ".mit_kp", axis.mit_kp);
      axis.mit_kd = declare_parameter<double>(axis.name + ".mit_kd", axis.mit_kd);
      axis.mit_torque = declare_parameter<double>(axis.name + ".mit_torque", axis.mit_torque);
      axis.position_sign = declare_parameter<double>(axis.name + ".position_sign",
          axis.position_sign) < 0.0 ? -1.0 : 1.0;

    }
  }

  void open_feedback_terminal()
  {
    const std::string tail_script = "echo Body axis feedback window; tail -n +1 -f " +
      shell_quote(feedback_log_path_);
    const std::string tail_cmd = "bash -lc " + shell_quote(tail_script);
    open_terminal(tail_cmd, "body feedback", "tail -f " + feedback_log_path_);
  }

  void open_terminal(
    const std::string & shell_cmd, const std::string & label,
    const std::string & fallback)
  {
    const std::array<std::pair<std::string, std::string>, 4> commands = {
      std::make_pair("gnome-terminal", "gnome-terminal -- " + shell_cmd + " >/dev/null 2>&1 &"),
      std::make_pair("konsole", "konsole -e " + shell_cmd + " >/dev/null 2>&1 &"),
      std::make_pair("xfce4-terminal", "xfce4-terminal -e \"" + shell_cmd + "\" >/dev/null 2>&1 &"),
      std::make_pair("xterm", "xterm -e " + shell_cmd + " >/dev/null 2>&1 &")};

    for (const auto & [executable, command] : commands) {
      const auto probe = "command -v " + executable + " >/dev/null 2>&1";
      if (std::system(probe.c_str()) == 0 && std::system(command.c_str()) == 0) {
        return;
      }
    }
    RCLCPP_WARN(get_logger(), "failed to open %s window. Run manually: %s", label.c_str(),
        fallback.c_str());
  }

  AxisState * find_axis(const std::string & name)
  {
    for (auto & axis : axes_) {
      if (axis.name == name) {
        return &axis;
      }
    }
    return nullptr;
  }

  void handle_motor_state(const msg::BodyMotorState & message)
  {
    for (size_t index = 0; index < axes_.size(); ++index) {
      auto & axis = axes_[index];
      const rclcpp::Time stamp(message.feedback_stamp[index]);
      if (stamp.nanoseconds() > 0 && stamp != axis.last_feedback_time) {
        if (axis.has_feedback && axis.last_feedback_time.nanoseconds() > 0) {
          const auto dt = (stamp - axis.last_feedback_time).seconds();
          if (dt > 1e-6) {
            const auto instant_hz = 1.0 / dt;
            axis.feedback_hz = axis.feedback_hz <= 0.0 ? instant_hz :
              axis.feedback_hz * 0.8 + instant_hz * 0.2;
          }
        }
        axis.previous_feedback_time = axis.last_feedback_time;
        axis.last_feedback_time = stamp;
        axis.has_feedback = true;
      }
      axis.online = message.online[index];
      axis.state = message.state[index];
      axis.id = static_cast<int>(axis.motor_can_id & 0x0F);
      axis.position = message.position[index];
      axis.velocity = message.velocity[index];
      axis.torque = message.torque[index];
    }
  }

  bool parse_ear_target_text(const std::string & text, EarTarget & target) const
  {
    if (read_number_after_key(text, "left_roll_deg=", target.left_roll_deg) &&
      read_number_after_key(text, "left_pitch_deg=", target.left_pitch_deg) &&
      read_number_after_key(text, "right_roll_deg=", target.right_roll_deg) &&
      read_number_after_key(text, "right_pitch_deg=", target.right_pitch_deg))
    {
      return true;
    }

    std::istringstream values(text);
    if (!(values >> target.left_roll_deg >> target.left_pitch_deg >>
      target.right_roll_deg >> target.right_pitch_deg))
    {
      return false;
    }
    double transition_seconds = 0.0;
    if (values >> transition_seconds) {
      return values.eof();
    }
    return values.eof();
  }

  void handle_ear_target(const std::string & text)
  {
    EarTarget target;
    if (!parse_ear_target_text(text, target)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "ignore malformed ear target: %s",
          text.c_str());
      return;
    }
    target.left_roll_deg *= left_ear_roll_sign_;
    target.left_pitch_deg *= left_ear_pitch_sign_;
    target.right_roll_deg *= right_ear_roll_sign_;
    target.right_pitch_deg *= right_ear_pitch_sign_;
    current_ear_target_ = target;
    has_ear_target_ = true;
  }

  bool axis_is_offline(const AxisState & axis) const
  {
    const auto now_time = now();
    if (!axis.has_feedback) {
      return (now_time - start_time_).nanoseconds() >
             static_cast<int64_t>(offline_timeout_ms_) * 1000000LL;
    }
    return (now_time - axis.last_feedback_time).nanoseconds() >
           static_cast<int64_t>(offline_timeout_ms_) * 1000000LL;
  }

  bool any_axis_offline()
  {
    bool any_offline = false;
    for (auto & axis : axes_) {
      if (!axis.active) {
        axis.online = true;
        continue;
      }
      axis.online = !axis_is_offline(axis);
      any_offline = any_offline || !axis.online;
      if (axis.online) {
        axis.offline_reported = false;
      } else if (!axis.offline_reported) {
        RCLCPP_ERROR(
          get_logger(),
            "axis %s motor offline. last_feedback_age=%.3fs motor_id=0x%03X master_id=0x%03X",
          axis.name.c_str(), feedback_age_seconds(axis), axis.motor_can_id, axis.master_id);
        axis.offline_reported = true;
      }
    }
    return any_offline;
  }

  double feedback_age_seconds(const AxisState & axis) const
  {
    if (!axis.has_feedback) {
      return -1.0;
    }
    return (now() - axis.last_feedback_time).seconds();
  }

  bool all_axes_online()
  {
    bool all_online = true;
    for (auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      axis.online = !axis_is_offline(axis);
      all_online = all_online && axis.online;
    }
    return all_online;
  }

  bool all_axes_enabled() const
  {
    for (const auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      if (axis.state != 1) {
        return false;
      }
    }
    return true;
  }

  bool all_axes_recovered() const
  {
    for (const auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      if (!axis.online || axis.feedback_hz < recovery_min_hz_) {
        return false;
      }
    }
    return true;
  }

  uint8_t axis_mask(const AxisState & selected) const
  {
    for (size_t index = 0; index < axes_.size(); ++index) {
      if (&axes_[index] == &selected) {
        return static_cast<uint8_t>(1U << index);
      }
    }
    return 0;
  }

  void publish_motor_control(uint8_t command, uint8_t mask)
  {
    msg::BodyMotorControl message;
    message.header.stamp = now();
    message.sequence = ++motor_command_sequence_;
    message.command = command;
    message.axis_mask = mask;
    motor_control_pub_->publish(message);
  }

  double limited_mit_position(const AxisState & axis) const
  {
    // During bumpless takeover the measured physical position can be outside the
    // Agent soft limits. Preserve it while moving inward; only Agent targets are clamped.
    if (takeover_in_progress_ && std::isfinite(axis.mit_position)) {
      return axis.mit_position;
    }
    return std::clamp(axis.mit_position,
      axis.neutral_position + axis.mit_position_min,
      axis.neutral_position + axis.mit_position_max);
  }

  void publish_all_axes_mit_command()
  {
    msg::BodyMotorCommand message;
    message.header.stamp = now();
    message.sequence = ++motor_command_sequence_;
    for (size_t index = 0; index < axes_.size(); ++index) {
      const auto & axis = axes_[index];
      if (axis.active) {
        message.axis_mask |= static_cast<uint8_t>(1U << index);
      }
      message.position[index] = limited_mit_position(axis);
      message.velocity[index] = axis.mit_velocity;
      message.kp[index] = axis.mit_kp;
      message.kd[index] = axis.mit_kd;
      message.torque[index] = axis.mit_torque;
    }
    motor_command_pub_->publish(message);
  }

  void publish_zero_mit_command()
  {
    msg::BodyMotorCommand message;
    message.header.stamp = now();
    message.sequence = ++motor_command_sequence_;
    for (size_t index = 0; index < axes_.size(); ++index) {
      if (axes_[index].active) {
        message.axis_mask |= static_cast<uint8_t>(1U << index);
      }
    }
    motor_command_pub_->publish(message);
  }

  void reset_startup_sequence()
  {
    control_started_ = false;
    mit_control_enabled_ = false;
    startup_alignment_complete_ = false;
    has_agent_target_ = false;
    agent_follow_active_ = false;
    takeover_in_progress_ = false;
    ear_startup_home_sent_ = false;
    for (auto & axis : axes_) {
      axis.last_enable_time = rclcpp::Time(0, 0, RCL_ROS_TIME);
      axis.enable_attempts = 0;
    }
  }

  void clear_safety_if_recovered()
  {
    if (!safety_latched_ || !all_axes_recovered()) {
      return;
    }
    safety_latched_ = false;
    safety_disable_sent_ = false;
    reset_startup_sequence();
    RCLCPP_WARN(get_logger(), "all axes recovered above %.1f Hz; leave offline protection",
        recovery_min_hz_);
  }

  bool enable_retry_due(const AxisState & axis, const rclcpp::Time & now_time) const
  {
    if (axis.last_enable_time.nanoseconds() == 0) {
      return true;
    }
    return (now_time - axis.last_enable_time).nanoseconds() >=
           static_cast<int64_t>(enable_retry_period_ms_) * 1000000LL;
  }

  void send_enable_for_disabled_axes()
  {
    const auto now_time = now();
    for (auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      if (axis.state == 1 || !enable_retry_due(axis, now_time)) {
        continue;
      }
      publish_motor_control(msg::BodyMotorControl::ENABLE, axis_mask(axis));
      axis.last_enable_time = now_time;
      ++axis.enable_attempts;
      RCLCPP_WARN(
        get_logger(),
          "axis %s is online but not enabled; send enable attempt %d to motor 0x%03X state=%d",
        axis.name.c_str(), axis.enable_attempts, axis.motor_can_id, axis.state);
    }
  }

  void start_control_when_ready()
  {
    clear_safety_if_recovered();
    if (safety_latched_ || control_started_) {
      return;
    }
    if (any_axis_offline()) {
      safety_latched_ = true;
      return;
    }
    if (!all_axes_online()) {
      if (activation_requested_) {
        send_enable_for_disabled_axes();
      }
      return;
    }
    if (!activation_requested_) {
      return;
    }
    if (!all_axes_enabled()) {
      send_enable_for_disabled_axes();
      return;
    }

    control_started_ = true;
    pending_mit_enable_ = false;
    motion_authorized_ = true;
    start_agent_takeover();
    RCLCPP_WARN(get_logger(),
      "all axes enabled; startup alignment has priority over cached Agent targets");
  }

  void set_body_target(double yaw, double roll, double pitch)
  {
    const std::array<double, 3> relative{yaw, roll, pitch};
    for (size_t index = 0; index < axes_.size(); ++index) {
      const double limited_relative = std::clamp(
        relative[index] * axes_[index].position_sign,
        axes_[index].mit_position_min, axes_[index].mit_position_max);
      axes_[index].mit_position = axes_[index].neutral_position + limited_relative;
    }
  }

  void set_agent_target(double yaw, double roll, double pitch)
  {
    const std::array<double, 3> relative{yaw, roll, pitch};
    for (size_t index = 0; index < axes_.size(); ++index) {
      const double limited_relative = std::clamp(
        relative[index] * axes_[index].position_sign,
        axes_[index].mit_position_min, axes_[index].mit_position_max);
      agent_target_[index] = axes_[index].neutral_position + limited_relative;
    }
    has_agent_target_ = true;
  }

  void start_agent_takeover()
  {
    if (startup_alignment_complete_ && !has_agent_target_) {
      RCLCPP_WARN(get_logger(), "cannot restart Agent takeover before a valid target is received");
      return;
    }
    double max_distance = 0.0;
    for (size_t index = 0; index < axes_.size(); ++index) {
      takeover_start_[index] = axes_[index].position;
      takeover_target_[index] = startup_alignment_complete_ ?
        agent_target_[index] : axes_[index].neutral_position;
      axes_[index].mit_position = takeover_start_[index];
      max_distance = std::max(max_distance,
        std::abs(takeover_target_[index] - takeover_start_[index]));
    }
    // A minimum-jerk curve peaks at 1.875 * distance / duration. Extend the
    // transition when necessary so startup cannot exceed the configured slew limit.
    active_transition_seconds_ = std::max(takeover_transition_seconds_,
      1.875 * max_distance / max_agent_target_velocity_);
    takeover_start_time_ = now();
    takeover_last_update_time_ = takeover_start_time_;
    takeover_in_progress_ = true;
    agent_follow_active_ = true;
    mit_control_enabled_ = true;
    publish_all_axes_mit_command();
    if (startup_alignment_complete_) {
      RCLCPP_WARN(get_logger(),
        "Agent takeover: hold measured position %.2fs, then minimum-jerk transition %.2fs",
        takeover_hold_seconds_, active_transition_seconds_);
    } else {
      RCLCPP_WARN(get_logger(),
        "startup alignment: hold measured position %.2fs, then move to neutral over %.2fs",
        takeover_hold_seconds_, active_transition_seconds_);
    }
  }

  void update_agent_takeover()
  {
    if (!agent_follow_active_ || !mit_control_enabled_ || !motion_authorized_ ||
      safety_latched_ || !control_started_ || (!takeover_in_progress_ && !has_agent_target_))
    {
      return;
    }
    const auto now_time = now();
    const double elapsed = (now_time - takeover_start_time_).seconds();
    if (takeover_in_progress_) {
      if (elapsed <= takeover_hold_seconds_) {
        for (size_t index = 0; index < axes_.size(); ++index) {
          axes_[index].mit_position = takeover_start_[index];
        }
      } else {
        if (!startup_alignment_complete_ && !ear_startup_home_sent_) {
          if (ear_command_pub_->get_subscription_count() == 0) {
            takeover_start_time_ = now_time -
              rclcpp::Duration::from_seconds(takeover_hold_seconds_);
            RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 2000,
              "hold body startup position while waiting for ear command subscriber");
            publish_all_axes_mit_command();
            return;
          }
          std_msgs::msg::String command;
          std::ostringstream stream;
          stream << std::fixed << std::setprecision(3) << "startup_home " <<
            active_transition_seconds_;
          command.data = stream.str();
          ear_command_pub_->publish(command);
          ear_startup_home_sent_ = true;
          RCLCPP_WARN(get_logger(),
            "startup alignment moving; request synchronized ear home over %.3fs",
            active_transition_seconds_);
        }
        const double u = std::clamp(
          (elapsed - takeover_hold_seconds_) / active_transition_seconds_, 0.0, 1.0);
        const double blend = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
        for (size_t index = 0; index < axes_.size(); ++index) {
          axes_[index].mit_position = takeover_start_[index] +
            blend * (takeover_target_[index] - takeover_start_[index]);
        }
        if (u >= 1.0) {
          takeover_in_progress_ = false;
          if (!startup_alignment_complete_) {
            startup_alignment_complete_ = true;
            has_agent_target_ = false;
            RCLCPP_WARN(get_logger(),
              "startup neutral reached; enable slew-limited Agent standby tracking");
          } else {
            RCLCPP_WARN(get_logger(),
              "Agent takeover transition complete; enable slew-limited tracking");
          }
        }
      }
    } else {
      const double dt = std::clamp(
        (now_time - takeover_last_update_time_).seconds(), 0.0, 0.1);
      const double max_step = max_agent_target_velocity_ * dt;
      for (size_t index = 0; index < axes_.size(); ++index) {
        const double error = agent_target_[index] - axes_[index].mit_position;
        axes_[index].mit_position += std::clamp(error, -max_step, max_step);
      }
    }
    takeover_last_update_time_ = now_time;
    publish_all_axes_mit_command();
  }

  void enable_mit_control()
  {
    mit_control_enabled_ = true;
    publish_all_axes_mit_command();
  }

  void disable_mit_control()
  {
    mit_control_enabled_ = false;
    agent_follow_active_ = false;
    takeover_in_progress_ = false;
    publish_zero_mit_command();
  }

  void reset_body_target()
  {
    set_body_target(0.0, 0.0, 0.0);
    enable_mit_control();
    RCLCPP_WARN(get_logger(), "body target reset to yaw=0 roll=0 pitch=0");
  }

  void handle_body_target_command(std::istringstream & iss, const std::string & original_command)
  {
    double yaw = 0.0;
    double roll = 0.0;
    double pitch = 0.0;
    if (!(iss >> yaw >> roll >> pitch)) {
      RCLCPP_WARN(get_logger(), "invalid body target command: %s", original_command.c_str());
      return;
    }

    set_body_target(yaw, roll, pitch);
    if (mit_control_enabled_) {
      publish_all_axes_mit_command();
    }
  }


  bool parse_external_target_values(const std::string & text, std::vector<double> & values) const
  {
    values.clear();
    std::istringstream iss(text);
    std::string first;
    if (!(iss >> first)) {
      return false;
    }

    const auto parse_numbers = [&values](std::istringstream & stream) {
      double value = 0.0;
      while (stream >> value) {
        values.push_back(value);
      }
      return stream.eof();
    };

    if (first == "targets" || first == "target" || first == "external_targets" ||
      first == "motor_targets")
    {
      return parse_numbers(iss) && values.size() >= 3;
    }

    try {
      values.push_back(std::stod(first));
    } catch (const std::exception &) {
      return false;
    }
    return parse_numbers(iss) && values.size() >= 3;
  }

  void apply_ear_target(double left_roll, double left_pitch, double right_roll, double right_pitch)
  {
    current_ear_target_.left_roll_deg = left_roll * left_ear_roll_sign_;
    current_ear_target_.left_pitch_deg = left_pitch * left_ear_pitch_sign_;
    current_ear_target_.right_roll_deg = right_roll * right_ear_roll_sign_;
    current_ear_target_.right_pitch_deg = right_pitch * right_ear_pitch_sign_;
    has_ear_target_ = true;
  }

  void apply_external_target_values(const std::vector<double> & values)
  {
    // Body targets received before neutral alignment are intentionally discarded.
    // Once neutral is reached, the next live Agent frame becomes the active target.
    if (startup_alignment_complete_) {
      set_agent_target(values[0], values[1], values[2]);
    }
    if (values.size() >= 7) {
      apply_ear_target(values[3], values[4], values[5], values[6]);
    }
    last_external_target_ = values;
  }

  void handle_external_target(const std::string & command)
  {
    std::vector<double> values;
    if (!parse_external_target_values(command, values)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore malformed external target. expected: targets yaw roll pitch left_ear_roll "
        "left_ear_pitch right_ear_roll right_ear_pitch; got: %s", command.c_str());
      return;
    }

    // Agent publishes its idle trajectory continuously from startup. Cache it,
    // but require an explicit mit_on command before applying it to physical motors.
    apply_external_target_values(values);
    if (!motion_authorized_) {
      return;
    }
    if (!safety_latched_ && !control_started_) {
      pending_mit_enable_ = true;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "body not ready yet; queue external target and MIT enable request");
      return;
    }
    if (safety_latched_ || !control_started_) {
      RCLCPP_WARN(get_logger(), "ignore external target while body is in safety protection");
      return;
    }

    if (!agent_follow_active_) {
      start_agent_takeover();
    }
  }

  void handle_control_command(const std::string & command)
  {
    std::istringstream iss(command);
    std::string op;
    iss >> op;
    if (op.empty()) {
      return;
    }

    if (op == "mit_off" || op == "stop") {
      motion_authorized_ = false;
      pending_mit_enable_ = false;
      disable_mit_control();
      RCLCPP_WARN(get_logger(), "body control mode: STOP zero MIT");
      return;
    }

    if (control_started_ && !startup_alignment_complete_ &&
      op != "mit_off" && op != "stop" && op != "mit_on")
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "ignore %s during mandatory startup alignment", op.c_str());
      return;
    }

    if (op == "enable_only") {
      motion_authorized_ = false;
      activation_requested_ = true;
      pending_mit_enable_ = false;
      if (control_started_) {
        disable_mit_control();
      }
      RCLCPP_WARN(get_logger(),
          "body control mode: ENABLE ONLY with zero-gain, zero-torque MIT output");
      return;
    }

    if (op == "mit_on" && !safety_latched_ && !control_started_) {
      motion_authorized_ = true;
      activation_requested_ = true;
      pending_mit_enable_ = true;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "body not ready yet; queue MIT enable request");
      return;
    }
    if ((op == "body_target" || op == "target_body") && !safety_latched_ && !control_started_) {
      motion_authorized_ = true;
      handle_body_target_command(iss, command);
      activation_requested_ = true;
      pending_mit_enable_ = true;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "body not ready yet; queue body target and MIT enable request");
      return;
    }
    if (safety_latched_ || !control_started_) {
      RCLCPP_WARN(get_logger(),
          "ignore control command while body is not ready or in safety protection");
      return;
    }

    if (op == "toggle_mit") {
      if (mit_control_enabled_) {
        motion_authorized_ = false;
        disable_mit_control();
      } else {
        motion_authorized_ = true;
        enable_mit_control();
      }
      RCLCPP_WARN(
        get_logger(), "body control mode: %s",
          mit_control_enabled_ ? "MIT configured axis params" : "STOP zero MIT");
      return;
    }
    if (op == "mit_on") {
      motion_authorized_ = true;
      if (!agent_follow_active_) {
        start_agent_takeover();
        RCLCPP_WARN(get_logger(), "body control mode: MIT smooth Agent takeover");
      }
      return;
    }
    if (op == "reset_zero" || op == "reset_body") {
      motion_authorized_ = true;
      reset_body_target();
      return;
    }
    if (op == "body_target" || op == "target_body") {
      motion_authorized_ = true;
      handle_body_target_command(iss, command);
      return;
    }

    RCLCPP_WARN(get_logger(), "unknown body control command: %s", command.c_str());
  }

  void enforce_offline_disable()
  {
    if (any_axis_offline()) {
      safety_latched_ = true;
    }
    if (!safety_latched_ || safety_disable_sent_) {
      return;
    }
    publish_motor_control(msg::BodyMotorControl::DISABLE, 0x07);
    safety_disable_sent_ = true;
  }

  void write_feedback_snapshot()
  {
    if (any_axis_offline()) {
      safety_latched_ = true;
    } else {
      clear_safety_if_recovered();
    }

    feedback_log_ << std::fixed << std::setprecision(4);
    if (safety_latched_) {
      feedback_log_ << "ERROR: MOTOR_OFFLINE safety_disable=active ";
    } else if (!activation_requested_) {
      feedback_log_ << "WAIT_AGENT ";
    } else if (!all_axes_enabled()) {
      feedback_log_ << "WAIT_ENABLE ";
    } else {
      feedback_log_ << (mit_control_enabled_ ? "MIT " : "STOP ");
    }

    if (!control_started_) {
      feedback_log_ << "startup_phase=WAIT_READY ";
    } else if (!startup_alignment_complete_ && takeover_in_progress_) {
      feedback_log_ << "startup_phase=ALIGNING ";
    } else if (!startup_alignment_complete_) {
      feedback_log_ << "startup_phase=WAIT_ALIGN ";
    } else if (!has_agent_target_) {
      feedback_log_ << "startup_phase=WAIT_LIVE_AGENT ";
    } else {
      feedback_log_ << "startup_phase=AGENT_TRACKING ";
    }

    for (const auto & axis : axes_) {
      feedback_log_ << axis.name << "_pos=" << axis.position
                    << " " << axis.name << "_cmd=" << limited_mit_position(axis)
                    << " " << axis.name << "_neutral=" << axis.neutral_position
                    << " " << axis.name << "_active=" << (axis.active ? "true" : "false")
                    << " " << axis.name << "_state=" << axis.state
                    << " " << axis.name << "_hz=" << axis.feedback_hz
                    << " " << axis.name << "_online=" << (axis.online ? "true" : "false")
                    << " " << axis.name << "_age=" << feedback_age_seconds(axis) << " ";
    }
    if (!last_external_target_.empty()) {
      feedback_log_ << "external_target=";
      for (const auto value : last_external_target_) {
        feedback_log_ << value << ",";
      }
      feedback_log_ << " ";
    }
    feedback_log_ << "ear_left_roll=" << current_ear_target_.left_roll_deg
                  << " ear_left_pitch=" << current_ear_target_.left_pitch_deg
                  << " ear_right_roll=" << current_ear_target_.right_roll_deg
                  << " ear_right_pitch=" << current_ear_target_.right_pitch_deg << " ";
    feedback_log_ << std::endl;
  }

  std::array<AxisState, 3> axes_;
  std::string feedback_log_path_;
  std::string control_topic_;
  std::string test_control_topic_;
  std::string external_target_topic_;
  std::string ear_target_topic_;
  std::string ear_command_topic_;
  std::string motor_command_topic_;
  std::string motor_control_topic_;
  std::string motor_state_topic_;
  bool open_feedback_terminal_{true};
  int startup_check_period_ms_{100};
  int enable_retry_period_ms_{200};
  int offline_timeout_ms_{1000};
  rclcpp::Time start_time_{0, 0, RCL_ROS_TIME};
  bool safety_latched_{false};
  bool safety_disable_sent_{false};
  bool wait_for_external_target_before_enable_{true};
  bool activation_requested_{false};
  bool pending_mit_enable_{false};
  bool control_started_{false};
  bool mit_control_enabled_{false};
  bool motion_authorized_{false};
  int disable_period_ms_{10};
  double recovery_min_hz_{80.0};
  int print_period_ms_{100};
  double takeover_hold_seconds_{0.5};
  double takeover_transition_seconds_{3.0};
  double takeover_rate_hz_{100.0};
  double max_agent_target_velocity_{0.5};
  double active_transition_seconds_{3.0};
  double left_ear_roll_sign_{1.0};
  double left_ear_pitch_sign_{1.0};
  double right_ear_roll_sign_{1.0};
  double right_ear_pitch_sign_{1.0};
  bool has_ear_target_{false};
  bool has_agent_target_{false};
  bool agent_follow_active_{false};
  bool takeover_in_progress_{false};
  bool startup_alignment_complete_{false};
  bool ear_startup_home_sent_{false};
  std::array<double, 3> agent_target_{};
  std::array<double, 3> takeover_start_{};
  std::array<double, 3> takeover_target_{};
  rclcpp::Time takeover_start_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time takeover_last_update_time_{0, 0, RCL_ROS_TIME};
  EarTarget current_ear_target_;
  std::vector<double> last_external_target_;
  std::ofstream feedback_log_;
  uint64_t motor_command_sequence_{0};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr test_control_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr legacy_control_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr external_target_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr ear_target_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ear_command_pub_;
  rclcpp::Publisher<msg::BodyMotorCommand>::SharedPtr motor_command_pub_;
  rclcpp::Publisher<msg::BodyMotorControl>::SharedPtr motor_control_pub_;
  rclcpp::Subscription<msg::BodyMotorState>::SharedPtr motor_state_sub_;
  rclcpp::TimerBase::SharedPtr startup_timer_;
  rclcpp::TimerBase::SharedPtr disable_timer_;
  rclcpp::TimerBase::SharedPtr print_timer_;
  rclcpp::TimerBase::SharedPtr takeover_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::BodyControlNode>());
  } catch (const std::exception & ex) {
    std::cerr << "body_control_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
