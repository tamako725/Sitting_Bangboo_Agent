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
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include "bangboo_body/msg/body_head_pose.hpp"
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
  double last_feedback_interval_seconds{std::numeric_limits<double>::infinity()};
  uint64_t feedback_sample_count{0};
  double mit_position{0.0};
  double neutral_position{0.0};
  double mit_position_min{-0.7};
  double mit_position_max{0.7};
  double mit_velocity{0.0};
  double mit_kp{3.0};
  double mit_kd{0.2};
  double mit_torque{0.0};
  double max_target_velocity{0.5};
  double max_target_acceleration{1.0};
  double startup_alignment_position_tolerance_rad{0.05};
  double friction_feedforward_torque{0.0};
  double friction_feedforward_positive_torque{0.0};
  double friction_feedforward_negative_torque{0.0};
  double friction_feedforward_torque_rate{1.0};
  double gravity_feedforward_constant_torque{0.0};
  double gravity_feedforward_rear_torque{0.0};
  double gravity_feedforward_zero_position{0.0};
  double gravity_feedforward_torque_rate{1.0};
  double position_sign{1.0};
  rclcpp::Time last_enable_time{0, 0, RCL_ROS_TIME};
  int enable_attempts{0};
  bool offline_reported{false};
};

enum class OfflineRecoveryPhase : uint8_t
{
  IDLE,
  WAITING_TO_PROBE,
  STABILIZING,
  REENABLING,
};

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
    recovery_stable_seconds_ = std::max(1.0, declare_parameter<double>(
      "recovery_stable_seconds", 1.0));
    recovery_max_feedback_gap_ms_ = std::max(10, static_cast<int>(declare_parameter<int>(
      "recovery_max_feedback_gap_ms", 50)));
    recovery_probe_delay_ms_ = std::max(10, static_cast<int>(declare_parameter<int>(
      "recovery_probe_delay_ms", 100)));
    print_period_ms_ = declare_parameter<int>("print_period_ms", 100);
    takeover_hold_seconds_ = std::max(0.0, declare_parameter<double>(
        "agent_takeover_hold_seconds", 0.5));
    takeover_transition_seconds_ = std::max(0.1, declare_parameter<double>(
        "agent_takeover_transition_seconds", 3.0));
    takeover_rate_hz_ = std::max(10.0, declare_parameter<double>(
        "agent_takeover_rate_hz", 100.0));
    max_agent_target_velocity_ = std::max(0.01, declare_parameter<double>(
        "agent_max_target_velocity", 0.5));
    max_agent_target_acceleration_ = std::max(0.01, declare_parameter<double>(
        "agent_max_target_acceleration", 1.0));
    startup_alignment_timeout_seconds_ = std::max(1.0, declare_parameter<double>(
      "startup_alignment_timeout_seconds", 15.0));
    startup_alignment_position_tolerance_rad_ = std::max(0.001, declare_parameter<double>(
      "startup_alignment_position_tolerance_rad", 0.05));
    startup_alignment_speed_tolerance_rad_s_ = std::max(0.001, declare_parameter<double>(
      "startup_alignment_speed_tolerance_rad_s", 0.10));
    startup_alignment_settle_seconds_ = std::max(0.0, declare_parameter<double>(
      "startup_alignment_settle_seconds", 0.30));
    friction_feedforward_enabled_ = declare_parameter<bool>(
      "friction_feedforward_enabled", false);
    friction_feedforward_deadband_ = std::max(0.0, declare_parameter<double>(
      "friction_feedforward_deadband", 0.003));
    friction_feedforward_full_error_ = std::max(
      friction_feedforward_deadband_ + 1e-6, declare_parameter<double>(
        "friction_feedforward_full_error", 0.020));
    friction_feedforward_max_torque_ = std::max(0.0, declare_parameter<double>(
      "friction_feedforward_max_torque", 0.20));
    gravity_feedforward_enabled_ = declare_parameter<bool>(
      "gravity_feedforward_enabled", true);
    gravity_feedforward_max_torque_ = std::max(0.0, declare_parameter<double>(
      "gravity_feedforward_max_torque", 1.0));
    tracking_error_protection_enabled_ = declare_parameter<bool>(
      "tracking_error_protection_enabled", true);
    tracking_error_limit_rad_ = std::max(0.01, declare_parameter<double>(
      "tracking_error_limit_rad", 0.6981317008));  // 40 degrees
    tracking_error_duration_seconds_ = std::max(0.1, declare_parameter<double>(
      "tracking_error_duration_seconds", 3.0));
    motor_command_topic_ = declare_parameter<std::string>(
      "motor_command_topic", "/body_motors/command");
    motor_control_topic_ = declare_parameter<std::string>(
      "motor_control_topic", "/body_motors/control");
    motor_state_topic_ = declare_parameter<std::string>("motor_state_topic", "/body_motors/state");
    actual_head_pose_topic_ = declare_parameter<std::string>(
      "actual_head_pose_topic", "/body_control/actual_head_pose");
    ear_command_topic_ = declare_parameter<std::string>(
      "ear_command_topic", "/ear_servo/command");
    left_ear_roll_sign_ = declare_parameter<double>("left_ear_roll_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    left_ear_pitch_sign_ = declare_parameter<double>("left_ear_pitch_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    right_ear_roll_sign_ = declare_parameter<double>("right_ear_roll_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    right_ear_pitch_sign_ = declare_parameter<double>("right_ear_pitch_sign",
        1.0) < 0.0 ? -1.0 : 1.0;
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
    ear_command_pub_ = create_publisher<std_msgs::msg::String>(
      ear_command_topic_, rclcpp::QoS(10));
    motor_command_pub_ = create_publisher<msg::BodyMotorCommand>(motor_command_topic_,
        rclcpp::QoS(10));
    motor_control_pub_ = create_publisher<msg::BodyMotorControl>(motor_control_topic_,
        rclcpp::QoS(10));
    actual_head_pose_pub_ = create_publisher<msg::BodyHeadPose>(
      actual_head_pose_topic_, rclcpp::SensorDataQoS());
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
      "enable_retry=%.1fs recovery_min_hz=%.1f recovery_stable=%.1fs "
      "recovery_max_gap=%dms yaw=0x%03X roll=0x%03X "
      "pitch=0x%03X takeover_hold=%.2fs transition=%.2fs "
      "yaw_max_velocity=%.2frad/s yaw_max_acceleration=%.2frad/s^2 "
      "startup_timeout=%.2fs startup_tolerance_yaw=%.3frad "
      "startup_tolerance_roll=%.3frad startup_tolerance_pitch=%.3frad",
      test_control_topic_.c_str(), external_target_topic_.c_str(),
      static_cast<double>(offline_timeout_ms_) / 1000.0,
      static_cast<double>(enable_retry_period_ms_) / 1000.0, recovery_min_hz_,
      recovery_stable_seconds_, recovery_max_feedback_gap_ms_,
      axes_[0].motor_can_id, axes_[1].motor_can_id, axes_[2].motor_can_id,
      takeover_hold_seconds_, takeover_transition_seconds_, axes_[0].max_target_velocity,
      axes_[0].max_target_acceleration,
      startup_alignment_timeout_seconds_,
      axes_[0].startup_alignment_position_tolerance_rad,
      axes_[1].startup_alignment_position_tolerance_rad,
      axes_[2].startup_alignment_position_tolerance_rad);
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
      axis.max_target_velocity = std::max(0.01, declare_parameter<double>(
        axis.name + ".max_target_velocity", max_agent_target_velocity_));
      axis.max_target_acceleration = std::max(0.01, declare_parameter<double>(
        axis.name + ".max_target_acceleration", max_agent_target_acceleration_));
      axis.startup_alignment_position_tolerance_rad = std::max(
        0.001, declare_parameter<double>(
          axis.name + ".startup_alignment_position_tolerance_rad",
          startup_alignment_position_tolerance_rad_));
      axis.friction_feedforward_torque = std::clamp(std::abs(declare_parameter<double>(
        axis.name + ".friction_feedforward_torque", 0.0)), 0.0,
        friction_feedforward_max_torque_);
      axis.friction_feedforward_positive_torque = std::clamp(std::abs(declare_parameter<double>(
        axis.name + ".friction_feedforward_positive_torque",
        axis.friction_feedforward_torque)), 0.0, friction_feedforward_max_torque_);
      axis.friction_feedforward_negative_torque = std::clamp(std::abs(declare_parameter<double>(
        axis.name + ".friction_feedforward_negative_torque",
        axis.friction_feedforward_torque)), 0.0, friction_feedforward_max_torque_);
      axis.friction_feedforward_torque_rate = std::max(0.01, declare_parameter<double>(
        axis.name + ".friction_feedforward_torque_rate", 1.0));
      axis.gravity_feedforward_constant_torque = std::clamp(declare_parameter<double>(
        axis.name + ".gravity_feedforward_constant_torque", 0.0),
        -gravity_feedforward_max_torque_, gravity_feedforward_max_torque_);
      axis.gravity_feedforward_rear_torque = std::clamp(declare_parameter<double>(
        axis.name + ".gravity_feedforward_rear_torque", 0.0),
        -gravity_feedforward_max_torque_, gravity_feedforward_max_torque_);
      axis.gravity_feedforward_zero_position = std::clamp(declare_parameter<double>(
        axis.name + ".gravity_feedforward_zero_position", axis.neutral_position),
        axis.neutral_position + axis.mit_position_min,
        axis.neutral_position + axis.mit_position_max);
      axis.gravity_feedforward_torque_rate = std::max(0.01, declare_parameter<double>(
        axis.name + ".gravity_feedforward_torque_rate", 1.0));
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
            axis.last_feedback_interval_seconds = dt;
            const auto instant_hz = 1.0 / dt;
            axis.feedback_hz = axis.feedback_hz <= 0.0 ? instant_hz :
              axis.feedback_hz * 0.8 + instant_hz * 0.2;
          } else {
            axis.last_feedback_interval_seconds =
              std::numeric_limits<double>::infinity();
          }
        }
        axis.previous_feedback_time = axis.last_feedback_time;
        axis.last_feedback_time = stamp;
        axis.has_feedback = true;
        ++axis.feedback_sample_count;
      }
      axis.online = message.online[index];
      axis.state = message.state[index];
      axis.id = static_cast<int>(axis.motor_can_id & 0x0F);
      axis.position = message.position[index];
      axis.velocity = message.velocity[index];
      axis.torque = message.torque[index];
    }
    publish_actual_head_pose(message);
  }

  void publish_actual_head_pose(const msg::BodyMotorState & source)
  {
    msg::BodyHeadPose pose;
    pose.header = source.header;
    pose.sequence = source.sequence;
    pose.monotonic_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    pose.valid = true;
    for (const auto & axis : axes_) {
      pose.valid = pose.valid && axis.active && axis.has_feedback && axis.online &&
        axis.state == 1 && std::isfinite(axis.position) && std::isfinite(axis.velocity);
    }

    // Agent joint coordinates are the sign-inverted logical body targets:
    // motor = neutral + logical * position_sign; BVH joint = -logical.
    const auto joint_position = [this](size_t index) {
        const auto & axis = axes_[index];
        return -(axis.position - axis.neutral_position) * axis.position_sign;
      };
    const auto joint_velocity = [this](size_t index) {
        const auto & axis = axes_[index];
        return -axis.velocity * axis.position_sign;
      };
    pose.pitch = joint_position(2);
    pose.roll = joint_position(1);
    pose.yaw = joint_position(0);
    pose.tracking_target_valid = startup_alignment_complete_ && agent_follow_active_ &&
      has_agent_target_ && mit_control_enabled_ && motion_authorized_ &&
      !safety_latched_ && control_started_;
    const auto joint_target = [this](size_t index) {
        const auto & axis = axes_[index];
        return -(limited_mit_position(axis) - axis.neutral_position) * axis.position_sign;
      };
    pose.target_pitch = joint_target(2);
    pose.target_roll = joint_target(1);
    pose.target_yaw = joint_target(0);
    pose.pitch_velocity = joint_velocity(2);
    pose.roll_velocity = joint_velocity(1);
    pose.yaw_velocity = joint_velocity(0);
    actual_head_pose_pub_->publish(pose);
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

  bool all_axes_recovery_feedback_fresh() const
  {
    const auto current_time = now();
    const double maximum_gap_seconds =
      static_cast<double>(recovery_max_feedback_gap_ms_) / 1000.0;
    for (const auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      if (!axis.has_feedback || axis.last_feedback_time.nanoseconds() <= 0 ||
        (current_time - axis.last_feedback_time).seconds() > maximum_gap_seconds ||
        !std::isfinite(axis.last_feedback_interval_seconds) ||
        axis.last_feedback_interval_seconds > maximum_gap_seconds)
      {
        return false;
      }
    }
    return true;
  }

  bool all_axes_reenabled_after_command() const
  {
    if (recovery_enable_sent_at_.nanoseconds() <= 0) {
      return false;
    }
    for (const auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      if (axis.state != 1 || axis.last_feedback_time <= recovery_enable_sent_at_) {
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
    update_feedforward();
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
      message.torque[index] = axis.mit_torque + friction_feedforward_output_[index] +
        gravity_feedforward_output_[index];
    }
    motor_command_pub_->publish(message);
  }

  double desired_friction_feedforward(size_t index) const
  {
    if (!friction_feedforward_enabled_ || !startup_alignment_complete_ ||
      takeover_in_progress_ || !agent_follow_active_ || !has_agent_target_ ||
      !mit_control_enabled_ || !motion_authorized_ || safety_latched_ || !control_started_)
    {
      return 0.0;
    }
    const auto & axis = axes_[index];
    const double error = limited_mit_position(axis) - axis.position;
    const double magnitude = error >= 0.0 ? axis.friction_feedforward_positive_torque :
      axis.friction_feedforward_negative_torque;
    if (!axis.active || magnitude <= 0.0 || !axis.has_feedback || !axis.online) {
      return 0.0;
    }
    const double absolute_error = std::abs(error);
    if (!std::isfinite(error) || absolute_error <= friction_feedforward_deadband_) {
      return 0.0;
    }
    const double u = std::clamp(
      (absolute_error - friction_feedforward_deadband_) /
      (friction_feedforward_full_error_ - friction_feedforward_deadband_), 0.0, 1.0);
    const double gain = u * u * (3.0 - 2.0 * u);
    return std::copysign(magnitude * gain, error);
  }

  double desired_gravity_feedforward(size_t index) const
  {
    if (!gravity_feedforward_enabled_ || !mit_control_enabled_ || !motion_authorized_ ||
      safety_latched_ || !control_started_)
    {
      return 0.0;
    }
    const auto & axis = axes_[index];
    if (!axis.active || !axis.has_feedback || !axis.online || axis.state != 1 ||
      !std::isfinite(axis.position))
    {
      return 0.0;
    }
    if (axis.gravity_feedforward_constant_torque != 0.0) {
      return axis.gravity_feedforward_constant_torque;
    }
    if (axis.gravity_feedforward_rear_torque == 0.0) {
      return 0.0;
    }
    const double rear_limit = axis.neutral_position + axis.mit_position_min;
    const double compensation_span = axis.gravity_feedforward_zero_position - rear_limit;
    if (compensation_span <= 1e-9) {
      return 0.0;
    }
    const double rear_weight = std::clamp(
      (axis.gravity_feedforward_zero_position - axis.position) / compensation_span, 0.0, 1.0);
    return axis.gravity_feedforward_rear_torque * rear_weight;
  }

  void update_feedforward()
  {
    const auto now_time = std::chrono::steady_clock::now();
    const double dt = std::clamp(std::chrono::duration<double>(
      now_time - friction_feedforward_last_update_).count(), 0.0, 0.1);
    friction_feedforward_last_update_ = now_time;
    for (size_t index = 0; index < axes_.size(); ++index) {
      const double friction_target = desired_friction_feedforward(index);
      const double friction_max_change =
        axes_[index].friction_feedforward_torque_rate * dt;
      friction_feedforward_output_[index] += std::clamp(
        friction_target - friction_feedforward_output_[index],
        -friction_max_change, friction_max_change);
      const double gravity_target = desired_gravity_feedforward(index);
      const double gravity_max_change =
        axes_[index].gravity_feedforward_torque_rate * dt;
      gravity_feedforward_output_[index] += std::clamp(
        gravity_target - gravity_feedforward_output_[index],
        -gravity_max_change, gravity_max_change);
    }
  }

  void reset_feedforward()
  {
    friction_feedforward_output_.fill(0.0);
    gravity_feedforward_output_.fill(0.0);
    friction_feedforward_last_update_ = std::chrono::steady_clock::now();
  }

  void reset_tracking_error_monitor()
  {
    tracking_error_active_.fill(false);
  }

  void reset_startup_alignment_monitor()
  {
    startup_alignment_waiting_for_settle_ = false;
    startup_alignment_settle_started_at_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    startup_alignment_deadline_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
  }

  bool startup_alignment_settled(const rclcpp::Time & now_time)
  {
    bool within_tolerance = true;
    for (const auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      const double position_error = axis.neutral_position - axis.position;
      if (!axis.has_feedback || !axis.online || axis.state != 1 ||
        !std::isfinite(position_error) || !std::isfinite(axis.velocity) ||
        std::abs(position_error) > axis.startup_alignment_position_tolerance_rad ||
        std::abs(axis.velocity) > startup_alignment_speed_tolerance_rad_s_)
      {
        within_tolerance = false;
        break;
      }
    }
    if (!within_tolerance) {
      startup_alignment_settle_started_at_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
      return false;
    }
    if (startup_alignment_settle_started_at_.nanoseconds() == 0) {
      startup_alignment_settle_started_at_ = now_time;
    }
    return (now_time - startup_alignment_settle_started_at_).seconds() >=
           startup_alignment_settle_seconds_;
  }

  std::string startup_alignment_diagnostics() const
  {
    std::ostringstream message;
    message << std::fixed << std::setprecision(3);
    for (const auto & axis : axes_) {
      if (!axis.active) {
        continue;
      }
      message << axis.name << " target=" << axis.neutral_position <<
        "rad position=" << axis.position << "rad error=" <<
        (axis.neutral_position - axis.position) << "rad velocity=" <<
        axis.velocity << "rad/s state=" << axis.state << "; ";
    }
    return message.str();
  }

  void latch_startup_alignment_fault(const std::string & reason)
  {
    tracking_error_fault_message_ = reason;
    tracking_error_fault_latched_ = true;
    safety_latched_ = true;
    safety_disable_sent_ = false;
    motion_authorized_ = false;
    activation_requested_ = false;
    pending_mit_enable_ = false;
    disable_mit_control();
    publish_motor_control(msg::BodyMotorControl::DISABLE, 0x07);
    safety_disable_sent_ = true;
    reset_tracking_error_monitor();
    reset_startup_alignment_monitor();
    RCLCPP_ERROR(
      get_logger(), "body startup-alignment protection latched; all motors disabled: %s",
      tracking_error_fault_message_.c_str());
  }

  void latch_tracking_error_fault(
    size_t index, double command, double error, double duration_seconds)
  {
    std::ostringstream message;
    message << std::fixed << std::setprecision(3) <<
      "axis=" << axes_[index].name << " command=" << command <<
      "rad position=" << axes_[index].position << "rad error=" << error <<
      "rad velocity=" << axes_[index].velocity << "rad/s torque=" <<
      axes_[index].torque << "Nm duration=" << duration_seconds << "s";
    tracking_error_fault_message_ = message.str();
    tracking_error_fault_latched_ = true;
    safety_latched_ = true;
    safety_disable_sent_ = false;
    motion_authorized_ = false;
    activation_requested_ = false;
    pending_mit_enable_ = false;
    disable_mit_control();
    publish_motor_control(msg::BodyMotorControl::DISABLE, 0x07);
    safety_disable_sent_ = true;
    reset_tracking_error_monitor();
    RCLCPP_ERROR(
      get_logger(), "body tracking-error protection latched; all motors disabled: %s",
      tracking_error_fault_message_.c_str());
  }

  bool check_tracking_error_protection(std::chrono::steady_clock::time_point now_time)
  {
    if (!tracking_error_protection_enabled_ || !startup_alignment_complete_ ||
      takeover_in_progress_ || !agent_follow_active_ || !has_agent_target_ ||
      !mit_control_enabled_ || !motion_authorized_ || safety_latched_ || !control_started_)
    {
      reset_tracking_error_monitor();
      return false;
    }
    for (size_t index = 0; index < axes_.size(); ++index) {
      const auto & axis = axes_[index];
      const double command = limited_mit_position(axis);
      const double error = command - axis.position;
      if (!axis.active || !axis.has_feedback || !axis.online || !std::isfinite(error) ||
        std::abs(error) <= tracking_error_limit_rad_)
      {
        tracking_error_active_[index] = false;
        continue;
      }
      if (!tracking_error_active_[index]) {
        tracking_error_active_[index] = true;
        tracking_error_started_at_[index] = now_time;
        continue;
      }
      const double duration_seconds = std::chrono::duration<double>(
        now_time - tracking_error_started_at_[index]).count();
      if (duration_seconds >= tracking_error_duration_seconds_) {
        latch_tracking_error_fault(index, command, error, duration_seconds);
        return true;
      }
    }
    return false;
  }

  void publish_zero_mit_command()
  {
    reset_feedforward();
    msg::BodyMotorCommand message;
    message.header.stamp = now();
    message.sequence = ++motor_command_sequence_;
    for (size_t index = 0; index < axes_.size(); ++index) {
      axes_[index].mit_velocity = 0.0;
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
    reset_tracking_error_monitor();
    reset_startup_alignment_monitor();
    for (auto & axis : axes_) {
      axis.last_enable_time = rclcpp::Time(0, 0, RCL_ROS_TIME);
      axis.enable_attempts = 0;
    }
  }

  const char * offline_recovery_phase_name() const
  {
    switch (offline_recovery_phase_) {
      case OfflineRecoveryPhase::IDLE:
        return "IDLE";
      case OfflineRecoveryPhase::WAITING_TO_PROBE:
        return "WAITING_TO_PROBE";
      case OfflineRecoveryPhase::STABILIZING:
        return "STABILIZING";
      case OfflineRecoveryPhase::REENABLING:
        return "REENABLING";
    }
    return "UNKNOWN";
  }

  void reset_recovery_stability_window()
  {
    recovery_stability_active_ = false;
    for (size_t index = 0; index < axes_.size(); ++index) {
      recovery_stability_start_samples_[index] = axes_[index].feedback_sample_count;
    }
  }

  void begin_offline_protection()
  {
    if (tracking_error_fault_latched_ ||
      offline_recovery_phase_ != OfflineRecoveryPhase::IDLE)
    {
      return;
    }
    offline_reenable_requested_ = activation_requested_ || control_started_;
    safety_latched_ = true;
    motion_authorized_ = false;
    pending_mit_enable_ = false;
    reset_startup_sequence();
    reset_feedforward();
    publish_motor_control(msg::BodyMotorControl::DISABLE, 0x07);
    safety_disable_sent_ = true;
    offline_disable_sent_at_ = std::chrono::steady_clock::now();
    recovery_enable_sent_at_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    offline_recovery_phase_ = OfflineRecoveryPhase::WAITING_TO_PROBE;
    reset_recovery_stability_window();
    RCLCPP_ERROR(
      get_logger(),
      "offline protection sent DISABLE to all axes; wait %dms before zero-gain probing, "
      "then require %.1fs continuous feedback before explicit re-enable",
      recovery_probe_delay_ms_, recovery_stable_seconds_);
  }

  void restart_offline_recovery(const std::string & reason)
  {
    safety_latched_ = true;
    motion_authorized_ = false;
    pending_mit_enable_ = false;
    reset_startup_sequence();
    reset_feedforward();
    publish_motor_control(msg::BodyMotorControl::DISABLE, 0x07);
    safety_disable_sent_ = true;
    offline_disable_sent_at_ = std::chrono::steady_clock::now();
    recovery_enable_sent_at_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    offline_recovery_phase_ = OfflineRecoveryPhase::WAITING_TO_PROBE;
    reset_recovery_stability_window();
    RCLCPP_ERROR(
      get_logger(), "offline recovery restarted and all axes disabled: %s", reason.c_str());
  }

  void process_offline_recovery()
  {
    if (tracking_error_fault_latched_ ||
      offline_recovery_phase_ == OfflineRecoveryPhase::IDLE)
    {
      return;
    }

    const auto steady_now = std::chrono::steady_clock::now();
    if (offline_recovery_phase_ == OfflineRecoveryPhase::WAITING_TO_PROBE) {
      const double elapsed = std::chrono::duration<double>(
        steady_now - offline_disable_sent_at_).count();
      if (elapsed < static_cast<double>(recovery_probe_delay_ms_) / 1000.0) {
        return;
      }
      // A disabled DM motor only returns feedback while it receives MIT frames.
      // Zero gain, zero velocity and zero torque resumes observation without torque output.
      publish_zero_mit_command();
      offline_recovery_phase_ = OfflineRecoveryPhase::STABILIZING;
      reset_recovery_stability_window();
      RCLCPP_WARN(
        get_logger(),
        "offline recovery zero-gain probing started; motor torque remains disabled");
      return;
    }

    if (offline_recovery_phase_ == OfflineRecoveryPhase::STABILIZING) {
      if (!all_axes_recovery_feedback_fresh()) {
        reset_recovery_stability_window();
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "offline recovery waiting for continuous feedback; maximum allowed gap=%dms",
          recovery_max_feedback_gap_ms_);
        return;
      }
      if (!recovery_stability_active_) {
        recovery_stability_active_ = true;
        recovery_stability_started_at_ = steady_now;
        for (size_t index = 0; index < axes_.size(); ++index) {
          recovery_stability_start_samples_[index] = axes_[index].feedback_sample_count;
        }
        RCLCPP_WARN(
          get_logger(), "offline recovery stability window started; require %.1fs at %.1fHz",
          recovery_stable_seconds_, recovery_min_hz_);
        return;
      }

      const double stable_elapsed = std::chrono::duration<double>(
        steady_now - recovery_stability_started_at_).count();
      if (stable_elapsed < recovery_stable_seconds_) {
        return;
      }
      double minimum_observed_hz = std::numeric_limits<double>::infinity();
      for (size_t index = 0; index < axes_.size(); ++index) {
        if (!axes_[index].active) {
          continue;
        }
        const auto samples = axes_[index].feedback_sample_count -
          recovery_stability_start_samples_[index];
        minimum_observed_hz = std::min(
          minimum_observed_hz, static_cast<double>(samples) / stable_elapsed);
      }
      if (!std::isfinite(minimum_observed_hz) || minimum_observed_hz < recovery_min_hz_) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "offline recovery feedback rate is not stable yet: minimum=%.1fHz required=%.1fHz",
          minimum_observed_hz, recovery_min_hz_);
        return;
      }

      if (!offline_reenable_requested_) {
        safety_latched_ = false;
        safety_disable_sent_ = false;
        offline_recovery_phase_ = OfflineRecoveryPhase::IDLE;
        reset_recovery_stability_window();
        RCLCPP_WARN(
          get_logger(),
          "offline feedback recovered but no motion activation was pending; remain disabled");
        return;
      }

      recovery_enable_sent_at_ = now();
      publish_motor_control(msg::BodyMotorControl::ENABLE, 0x07);
      for (auto & axis : axes_) {
        if (!axis.active) {
          continue;
        }
        axis.last_enable_time = recovery_enable_sent_at_;
        axis.enable_attempts = 1;
      }
      offline_recovery_phase_ = OfflineRecoveryPhase::REENABLING;
      RCLCPP_WARN(
        get_logger(),
        "offline feedback stable for %.3fs at minimum %.1fHz; explicitly sent ENABLE to all axes",
        stable_elapsed, minimum_observed_hz);
      return;
    }

    if (!all_axes_recovery_feedback_fresh()) {
      restart_offline_recovery("feedback became unstable while waiting for state==1");
      return;
    }
    if (!all_axes_reenabled_after_command()) {
      send_enable_for_disabled_axes();
      return;
    }

    safety_latched_ = false;
    safety_disable_sent_ = false;
    offline_recovery_phase_ = OfflineRecoveryPhase::IDLE;
    reset_recovery_stability_window();
    reset_startup_sequence();
    RCLCPP_WARN(
      get_logger(),
      "explicit re-enable confirmed by fresh feedback: all axes state==1; "
      "startup alignment may begin");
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
    if (offline_recovery_phase_ != OfflineRecoveryPhase::IDLE) {
      return;
    }
    if (safety_latched_ || control_started_) {
      return;
    }
    if (any_axis_offline()) {
      begin_offline_protection();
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
      axes_[index].mit_velocity = 0.0;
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
    double required_transition_seconds = takeover_transition_seconds_;
    for (size_t index = 0; index < axes_.size(); ++index) {
      takeover_start_[index] = axes_[index].position;
      takeover_target_[index] = startup_alignment_complete_ ?
        agent_target_[index] : axes_[index].neutral_position;
      axes_[index].mit_position = takeover_start_[index];
      axes_[index].mit_velocity = 0.0;
      const double distance = std::abs(takeover_target_[index] - takeover_start_[index]);
      if (axes_[index].active) {
        required_transition_seconds = std::max(required_transition_seconds,
          1.875 * distance / axes_[index].max_target_velocity);
        required_transition_seconds = std::max(required_transition_seconds,
          std::sqrt(5.773502692 * distance / axes_[index].max_target_acceleration));
      }
    }
    // Quintic minimum-jerk motion peaks at 1.875*distance/duration velocity and
    // 5.7735*distance/duration^2 acceleration. Extend it to obey every active axis.
    active_transition_seconds_ = required_transition_seconds;
    takeover_start_time_ = now();
    takeover_last_update_time_ = takeover_start_time_;
    if (!startup_alignment_complete_) {
      reset_startup_alignment_monitor();
    }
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
      reset_tracking_error_monitor();
      return;
    }
    if (!startup_alignment_complete_ && !all_axes_enabled()) {
      latch_startup_alignment_fault(
        "startup alignment aborted because an axis is not enabled: " +
        startup_alignment_diagnostics());
      return;
    }
    const auto now_time = now();
    const double elapsed = (now_time - takeover_start_time_).seconds();
    if (takeover_in_progress_) {
      if (elapsed <= takeover_hold_seconds_) {
        for (size_t index = 0; index < axes_.size(); ++index) {
          axes_[index].mit_position = takeover_start_[index];
          axes_[index].mit_velocity = 0.0;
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
          startup_alignment_deadline_ = now_time + rclcpp::Duration::from_seconds(std::max(
            startup_alignment_timeout_seconds_,
            active_transition_seconds_ + startup_alignment_settle_seconds_ + 1.0));
          RCLCPP_WARN(get_logger(),
            "startup alignment moving; request synchronized ear home over %.3fs",
            active_transition_seconds_);
        }
        const double u = std::clamp(
          (elapsed - takeover_hold_seconds_) / active_transition_seconds_, 0.0, 1.0);
        const double u2 = u * u;
        const double u3 = u2 * u;
        const double blend = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
        const double blend_velocity =
          (30.0 * u2 - 60.0 * u3 + 30.0 * u3 * u) / active_transition_seconds_;
        for (size_t index = 0; index < axes_.size(); ++index) {
          const double distance = takeover_target_[index] - takeover_start_[index];
          axes_[index].mit_position = takeover_start_[index] + blend * distance;
          axes_[index].mit_velocity = blend_velocity * distance;
        }
        if (u >= 1.0) {
          if (!startup_alignment_complete_) {
            if (!startup_alignment_waiting_for_settle_) {
              startup_alignment_waiting_for_settle_ = true;
              RCLCPP_WARN(
                get_logger(),
                "startup neutral trajectory complete; hold target until all active axes stay "
                "within yaw=%.3frad roll=%.3frad pitch=%.3frad and %.3frad/s "
                "for %.2fs (timeout %.2fs)",
                axes_[0].startup_alignment_position_tolerance_rad,
                axes_[1].startup_alignment_position_tolerance_rad,
                axes_[2].startup_alignment_position_tolerance_rad,
                startup_alignment_speed_tolerance_rad_s_,
                startup_alignment_settle_seconds_, startup_alignment_timeout_seconds_);
            }
            const bool alignment_timed_out =
              startup_alignment_deadline_.nanoseconds() > 0 &&
              now_time >= startup_alignment_deadline_;
            if (startup_alignment_settled(now_time)) {
              takeover_in_progress_ = false;
              startup_alignment_complete_ = true;
              startup_alignment_waiting_for_settle_ = false;
              has_agent_target_ = false;
              RCLCPP_WARN(
                get_logger(),
                "startup neutral actually reached and settled; enable slew-limited Agent "
                "standby tracking");
            } else if (alignment_timed_out) {
              latch_startup_alignment_fault(
                "startup alignment timeout: " + startup_alignment_diagnostics());
              return;
            } else {
              RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "startup neutral not settled yet; continue holding: %s",
                startup_alignment_diagnostics().c_str());
            }
          } else {
            takeover_in_progress_ = false;
            RCLCPP_WARN(get_logger(),
              "Agent takeover transition complete; enable slew-limited tracking");
          }
        }
      }
    } else {
      const double dt = std::clamp(
        (now_time - takeover_last_update_time_).seconds(), 0.0, 0.1);
      for (size_t index = 0; index < axes_.size(); ++index) {
        auto & axis = axes_[index];
        if (!axis.active || dt <= 0.0) {
          axis.mit_velocity = 0.0;
          continue;
        }
        const double error = agent_target_[index] - axis.mit_position;
        const double max_velocity_change = axis.max_target_acceleration * dt;
        const double settle_position_tolerance =
          0.5 * axis.max_target_acceleration * dt * dt;
        if (std::abs(error) <= settle_position_tolerance &&
          std::abs(axis.mit_velocity) <= max_velocity_change)
        {
          axis.mit_position = agent_target_[index];
          axis.mit_velocity = 0.0;
          continue;
        }
        const double stopping_velocity = std::sqrt(
          2.0 * axis.max_target_acceleration * std::abs(error));
        const double desired_velocity = error == 0.0 ? 0.0 : std::copysign(
          std::min(axis.max_target_velocity, stopping_velocity), error);
        const double previous_velocity = axis.mit_velocity;
        axis.mit_velocity += std::clamp(
          desired_velocity - axis.mit_velocity,
          -max_velocity_change, max_velocity_change);
        const double next_position = axis.mit_position +
          0.5 * (previous_velocity + axis.mit_velocity) * dt;
        const bool crosses_target =
          (error > 0.0 && next_position >= agent_target_[index]) ||
          (error < 0.0 && next_position <= agent_target_[index]);
        if (crosses_target && std::abs(previous_velocity) <= max_velocity_change)
        {
          axis.mit_position = agent_target_[index];
          axis.mit_velocity = 0.0;
        } else {
          axis.mit_position = next_position;
        }
      }
    }
    takeover_last_update_time_ = now_time;
    if (check_tracking_error_protection(std::chrono::steady_clock::now())) {
      return;
    }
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

    if (op == "reset_fault" || op == "reset_safety" || op == "clear_fault") {
      if (!tracking_error_fault_latched_) {
        RCLCPP_WARN(get_logger(), "no latched body tracking-error fault to reset");
        return;
      }
      tracking_error_fault_latched_ = false;
      tracking_error_fault_message_.clear();
      safety_latched_ = false;
      safety_disable_sent_ = false;
      motion_authorized_ = false;
      activation_requested_ = false;
      pending_mit_enable_ = false;
      reset_startup_sequence();
      // A disabled DM motor stops the driver's continuous MIT exchange. Resume
      // zero-gain, zero-torque probing without enabling torque so feedback can
      // recover before the operator explicitly sends mit_on.
      publish_zero_mit_command();
      RCLCPP_WARN(get_logger(),
        "body tracking-error fault reset; inspect mechanics, then send mit_on to re-enable");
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
    const bool any_offline = any_axis_offline();
    if (tracking_error_fault_latched_) {
      return;
    }
    if (any_offline && offline_recovery_phase_ == OfflineRecoveryPhase::IDLE) {
      begin_offline_protection();
    }
    process_offline_recovery();
  }

  void write_feedback_snapshot()
  {
    feedback_log_ << std::fixed << std::setprecision(4);
    if (tracking_error_fault_latched_) {
      feedback_log_ << "ERROR: TRACKING_ERROR safety_disable=active fault=\"" <<
        tracking_error_fault_message_ << "\" ";
    } else if (safety_latched_) {
      feedback_log_ << "ERROR: MOTOR_OFFLINE safety_disable=active ";
    } else if (!activation_requested_) {
      feedback_log_ << "WAIT_AGENT ";
    } else if (!all_axes_enabled()) {
      feedback_log_ << "WAIT_ENABLE ";
    } else {
      feedback_log_ << (mit_control_enabled_ ? "MIT " : "STOP ");
    }
    feedback_log_ << "recovery_phase=" << offline_recovery_phase_name() << " ";

    if (!control_started_) {
      feedback_log_ << "startup_phase=WAIT_READY ";
    } else if (!startup_alignment_complete_ && startup_alignment_waiting_for_settle_) {
      feedback_log_ << "startup_phase=SETTLING ";
    } else if (!startup_alignment_complete_ && takeover_in_progress_) {
      feedback_log_ << "startup_phase=ALIGNING ";
    } else if (!startup_alignment_complete_) {
      feedback_log_ << "startup_phase=WAIT_ALIGN ";
    } else if (!has_agent_target_) {
      feedback_log_ << "startup_phase=WAIT_LIVE_AGENT ";
    } else {
      feedback_log_ << "startup_phase=AGENT_TRACKING ";
    }

    for (size_t index = 0; index < axes_.size(); ++index) {
      const auto & axis = axes_[index];
      feedback_log_ << axis.name << "_pos=" << axis.position
                    << " " << axis.name << "_cmd=" << limited_mit_position(axis)
                    << " " << axis.name << "_vel=" << axis.velocity
                    << " " << axis.name << "_cmd_vel=" << axis.mit_velocity
                    << " " << axis.name << "_torque=" << axis.torque
                    << " " << axis.name << "_ff="
                    << (friction_feedforward_output_[index] +
      gravity_feedforward_output_[index])
                    << " " << axis.name << "_friction_ff="
                    << friction_feedforward_output_[index]
                    << " " << axis.name << "_gravity_ff="
                    << gravity_feedforward_output_[index]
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
  std::string ear_command_topic_;
  std::string motor_command_topic_;
  std::string motor_control_topic_;
  std::string motor_state_topic_;
  std::string actual_head_pose_topic_;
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
  double recovery_stable_seconds_{1.0};
  int recovery_max_feedback_gap_ms_{50};
  int recovery_probe_delay_ms_{100};
  OfflineRecoveryPhase offline_recovery_phase_{OfflineRecoveryPhase::IDLE};
  bool offline_reenable_requested_{false};
  bool recovery_stability_active_{false};
  std::chrono::steady_clock::time_point offline_disable_sent_at_{};
  std::chrono::steady_clock::time_point recovery_stability_started_at_{};
  std::array<uint64_t, 3> recovery_stability_start_samples_{};
  rclcpp::Time recovery_enable_sent_at_{0, 0, RCL_ROS_TIME};
  int print_period_ms_{100};
  double takeover_hold_seconds_{0.5};
  double takeover_transition_seconds_{3.0};
  double takeover_rate_hz_{100.0};
  double max_agent_target_velocity_{0.5};
  double max_agent_target_acceleration_{1.0};
  double startup_alignment_timeout_seconds_{15.0};
  double startup_alignment_position_tolerance_rad_{0.05};
  double startup_alignment_speed_tolerance_rad_s_{0.10};
  double startup_alignment_settle_seconds_{0.30};
  bool friction_feedforward_enabled_{false};
  double friction_feedforward_deadband_{0.003};
  double friction_feedforward_full_error_{0.020};
  double friction_feedforward_max_torque_{0.20};
  bool gravity_feedforward_enabled_{true};
  double gravity_feedforward_max_torque_{1.0};
  bool tracking_error_protection_enabled_{true};
  double tracking_error_limit_rad_{0.6981317008};  // 40 degrees
  double tracking_error_duration_seconds_{3.0};
  bool tracking_error_fault_latched_{false};
  std::string tracking_error_fault_message_;
  std::array<bool, 3> tracking_error_active_{};
  std::array<std::chrono::steady_clock::time_point, 3> tracking_error_started_at_{};
  std::array<double, 3> friction_feedforward_output_{};
  std::array<double, 3> gravity_feedforward_output_{};
  std::chrono::steady_clock::time_point friction_feedforward_last_update_{
    std::chrono::steady_clock::now()};
  double active_transition_seconds_{3.0};
  double left_ear_roll_sign_{1.0};
  double left_ear_pitch_sign_{1.0};
  double right_ear_roll_sign_{1.0};
  double right_ear_pitch_sign_{1.0};
  bool has_agent_target_{false};
  bool agent_follow_active_{false};
  bool takeover_in_progress_{false};
  bool startup_alignment_complete_{false};
  bool startup_alignment_waiting_for_settle_{false};
  bool ear_startup_home_sent_{false};
  std::array<double, 3> agent_target_{};
  std::array<double, 3> takeover_start_{};
  std::array<double, 3> takeover_target_{};
  rclcpp::Time takeover_start_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time takeover_last_update_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time startup_alignment_settle_started_at_{0, 0, RCL_ROS_TIME};
  rclcpp::Time startup_alignment_deadline_{0, 0, RCL_ROS_TIME};
  EarTarget current_ear_target_;
  std::vector<double> last_external_target_;
  std::ofstream feedback_log_;
  uint64_t motor_command_sequence_{0};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr test_control_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr legacy_control_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr external_target_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ear_command_pub_;
  rclcpp::Publisher<msg::BodyMotorCommand>::SharedPtr motor_command_pub_;
  rclcpp::Publisher<msg::BodyMotorControl>::SharedPtr motor_control_pub_;
  rclcpp::Publisher<msg::BodyHeadPose>::SharedPtr actual_head_pose_pub_;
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
