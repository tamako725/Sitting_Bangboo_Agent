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
  std::string name;
  std::string command_topic;
  std::string feedback_topic;
  std::string controller_measurement_topic;
  std::string controller_target_topic;
  std::string controller_output_topic;
  uint32_t motor_can_id{0};
  uint32_t master_id{0};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr command_pub;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr controller_measurement_pub;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr controller_target_pub;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr feedback_sub;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr controller_output_sub;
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
  double mit_position_min{-0.7};
  double mit_position_max{0.7};
  double mit_velocity{0.0};
  double mit_kp{3.0};
  double mit_kd{0.2};
  double mit_torque{0.0};
  double torque_feedforward{0.0};
  double torque_feedforward_limit{0.125};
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

bool read_number_after_key(const std::string & text, const std::string & key, int & value)
{
  double numeric = 0.0;
  if (!read_number_after_key(text, key, numeric)) {
    return false;
  }
  value = static_cast<int>(numeric);
  return true;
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
    open_feedback_terminal_ = declare_parameter<bool>("open_feedback_terminal", true);
    startup_check_period_ms_ = declare_parameter<int>("startup_check_period_ms", 100);
    enable_retry_period_ms_ = declare_parameter<int>("enable_retry_period_ms", 200);
    offline_timeout_ms_ = declare_parameter<int>("offline_timeout_ms", 1000);
    disable_period_ms_ = declare_parameter<int>("disable_period_ms", 10);
    recovery_min_hz_ = declare_parameter<double>("recovery_min_hz", 80.0);
    print_period_ms_ = declare_parameter<int>("print_period_ms", 100);
    torque_feedforward_period_ms_ = declare_parameter<int>("torque_feedforward_period_ms", 20);
    ear_target_topic_ = declare_parameter<std::string>("ear_target_topic",
        "body_motion/ear_target");
    ear_can_tx_topic_ = declare_parameter<std::string>("ear_can_tx_topic", "can_tx");
    ear_can_id_ = static_cast<uint32_t>(declare_parameter<int>("ear_can_id", 0x18));
    ear_position_scale_ = declare_parameter<double>("ear_position_scale", 100.0);
    left_ear_roll_sign_ = declare_parameter<double>("left_ear_roll_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    left_ear_pitch_sign_ = declare_parameter<double>("left_ear_pitch_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    right_ear_roll_sign_ = declare_parameter<double>("right_ear_roll_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    right_ear_pitch_sign_ = declare_parameter<double>("right_ear_pitch_sign", 1.0) < 0.0 ? -1.0 : 1.0;
    ear_can_publish_rate_hz_ = declare_parameter<double>("ear_can_publish_rate_hz", 200.0);
    enable_ear_can_output_ = declare_parameter<bool>("enable_ear_can_output", true);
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
    ear_can_pub_ = create_publisher<std_msgs::msg::String>(ear_can_tx_topic_, rclcpp::QoS(50));
    ear_target_sub_ = create_subscription<std_msgs::msg::String>(
      ear_target_topic_, rclcpp::QoS(50), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_ear_target(msg->data);
      });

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
    torque_feedforward_timer_ = create_wall_timer(
      std::chrono::milliseconds(torque_feedforward_period_ms_),
      [this]() {update_torque_feedforward();});
    const auto ear_can_period = std::chrono::duration<double>(
      1.0 / std::max(1.0, ear_can_publish_rate_hz_));
    ear_can_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::microseconds>(ear_can_period),
      [this]() {publish_ear_can_target();});

    RCLCPP_INFO(
      get_logger(),
      "body control ready. test_topic=%s external_topic=%s offline_timeout=%.1fs "
      "enable_retry=%.1fs recovery_min_hz=%.1f yaw=0x%03X roll=0x%03X "
      "pitch=0x%03X ear_can_id=0x%03X ear_rate=%.1fHz",
      test_control_topic_.c_str(), external_target_topic_.c_str(),
      static_cast<double>(offline_timeout_ms_) / 1000.0,
      static_cast<double>(enable_retry_period_ms_) / 1000.0, recovery_min_hz_,
      axes_[0].motor_can_id, axes_[1].motor_can_id, axes_[2].motor_can_id, ear_can_id_,
      ear_can_publish_rate_hz_);
  }

private:
  void init_default_axes()
  {
    axes_[0].name = "yaw";
    axes_[0].command_topic = "dm_motor/yaw/command";
    axes_[0].feedback_topic = "dm_motor/yaw/feedback";
    axes_[0].controller_measurement_topic = "body_control/yaw_ff/measurement";
    axes_[0].controller_target_topic = "body_control/yaw_ff/target";
    axes_[0].controller_output_topic = "body_control/yaw_ff/output";
    axes_[0].motor_can_id = 0x03;
    axes_[0].master_id = 0x13;
    axes_[0].mit_position_min = -0.7;
    axes_[0].mit_position_max = 0.7;

    axes_[1].name = "roll";
    axes_[1].command_topic = "dm_motor/roll/command";
    axes_[1].feedback_topic = "dm_motor/roll/feedback";
    axes_[1].controller_measurement_topic = "body_control/roll_ff/measurement";
    axes_[1].controller_target_topic = "body_control/roll_ff/target";
    axes_[1].controller_output_topic = "body_control/roll_ff/output";
    axes_[1].motor_can_id = 0x02;
    axes_[1].master_id = 0x12;
    axes_[1].mit_position_min = -0.54;
    axes_[1].mit_position_max = 0.54;

    axes_[2].name = "pitch";
    axes_[2].command_topic = "dm_motor/pitch/command";
    axes_[2].feedback_topic = "dm_motor/pitch/feedback";
    axes_[2].controller_measurement_topic = "body_control/pitch_ff/measurement";
    axes_[2].controller_target_topic = "body_control/pitch_ff/target";
    axes_[2].controller_output_topic = "body_control/pitch_ff/output";
    axes_[2].motor_can_id = 0x01;
    axes_[2].master_id = 0x11;
    axes_[2].mit_position_min = -0.4;
    axes_[2].mit_position_max = 0.5;
  }

  void configure_axes()
  {
    for (auto & axis : axes_) {
      axis.command_topic = declare_parameter<std::string>(axis.name + ".command_topic",
          axis.command_topic);
      axis.feedback_topic = declare_parameter<std::string>(axis.name + ".feedback_topic",
          axis.feedback_topic);
      axis.controller_measurement_topic = declare_parameter<std::string>(
        axis.name + ".controller_measurement_topic", axis.controller_measurement_topic);
      axis.controller_target_topic = declare_parameter<std::string>(
        axis.name + ".controller_target_topic", axis.controller_target_topic);
      axis.controller_output_topic = declare_parameter<std::string>(
        axis.name + ".controller_output_topic", axis.controller_output_topic);
      axis.motor_can_id = static_cast<uint32_t>(declare_parameter<int>(axis.name + ".motor_can_id",
          axis.motor_can_id));
      axis.master_id = static_cast<uint32_t>(declare_parameter<int>(axis.name + ".master_id",
          axis.master_id));
      axis.mit_position = declare_parameter<double>(axis.name + ".mit_position", axis.mit_position);
      axis.mit_position_min = declare_parameter<double>(axis.name + ".mit_position_min",
          axis.mit_position_min);
      axis.mit_position_max = declare_parameter<double>(axis.name + ".mit_position_max",
          axis.mit_position_max);
      axis.mit_velocity = declare_parameter<double>(axis.name + ".mit_velocity", axis.mit_velocity);
      axis.mit_kp = declare_parameter<double>(axis.name + ".mit_kp", axis.mit_kp);
      axis.mit_kd = declare_parameter<double>(axis.name + ".mit_kd", axis.mit_kd);
      axis.mit_torque = declare_parameter<double>(axis.name + ".mit_torque", axis.mit_torque);
      axis.torque_feedforward_limit = declare_parameter<double>(
        axis.name + ".torque_feedforward_limit", axis.torque_feedforward_limit);
      axis.position_sign = declare_parameter<double>(axis.name + ".position_sign",
          axis.position_sign) < 0.0 ? -1.0 : 1.0;

      axis.command_pub = create_publisher<std_msgs::msg::String>(axis.command_topic,
          rclcpp::QoS(10));
      axis.controller_measurement_pub = create_publisher<std_msgs::msg::String>(
        axis.controller_measurement_topic, rclcpp::QoS(10));
      axis.controller_target_pub = create_publisher<std_msgs::msg::String>(
        axis.controller_target_topic, rclcpp::QoS(10));
      axis.feedback_sub = create_subscription<std_msgs::msg::String>(
        axis.feedback_topic, rclcpp::QoS(50),
        [this, axis_name = axis.name](const std_msgs::msg::String::SharedPtr msg) {
          handle_axis_feedback(axis_name, msg->data);
        });
      axis.controller_output_sub = create_subscription<std_msgs::msg::String>(
        axis.controller_output_topic, rclcpp::QoS(10),
        [this, axis_name = axis.name](const std_msgs::msg::String::SharedPtr msg) {
          handle_controller_output(axis_name, msg->data);
        });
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

  void handle_axis_feedback(const std::string & axis_name, const std::string & text)
  {
    auto * axis = find_axis(axis_name);
    if (axis == nullptr) {
      return;
    }

    int state = -1;
    int id = -1;
    double position = 0.0;
    double velocity = 0.0;
    double torque = 0.0;
    if (!read_number_after_key(text, "state=", state) || !read_number_after_key(text, "id=", id) ||
      !read_number_after_key(text, "position=", position))
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "ignore malformed %s feedback: %s", axis_name.c_str(),
          text.c_str());
      return;
    }
    read_number_after_key(text, "velocity=", velocity);
    read_number_after_key(text, "torque=", torque);

    const auto now_time = now();
    if (axis->has_feedback && axis->last_feedback_time.nanoseconds() > 0) {
      const auto dt = (now_time - axis->last_feedback_time).seconds();
      if (dt > 1e-6) {
        const auto instant_hz = 1.0 / dt;
        axis->feedback_hz = axis->feedback_hz <=
          0.0 ? instant_hz : axis->feedback_hz * 0.8 + instant_hz * 0.2;
      }
    }

    axis->previous_feedback_time = axis->last_feedback_time;
    axis->last_feedback_time = now_time;
    axis->has_feedback = true;
    axis->online = true;
    axis->state = state;
    axis->id = id;
    axis->position = position;
    axis->velocity = velocity;
    axis->torque = torque;
  }

  void handle_controller_output(const std::string & axis_name, const std::string & text)
  {
    auto * axis = find_axis(axis_name);
    if (axis == nullptr) {
      return;
    }

    double output = 0.0;
    if (!parse_scalar(text, output)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "ignore malformed %s feedforward output: %s",
        axis_name.c_str(), text.c_str());
      return;
    }

    if (axis->torque_feedforward_limit > 0.0) {
      output = std::clamp(output, -axis->torque_feedforward_limit, axis->torque_feedforward_limit);
    }
    axis->torque_feedforward = output;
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

  int16_t encode_ear_position(double degrees) const
  {
    const auto scaled = std::lround(degrees * ear_position_scale_);
    const auto clamped = std::clamp<int64_t>(scaled, -32768, 32767);
    return static_cast<int16_t>(clamped);
  }

  void append_encoded_position(std::ostringstream & oss, double degrees) const
  {
    const auto encoded = static_cast<uint16_t>(encode_ear_position(degrees));
    const auto high = static_cast<uint8_t>((encoded >> 8) & 0xFF);
    const auto low = static_cast<uint8_t>(encoded & 0xFF);
    oss << ' ' << std::hex << std::uppercase << std::setw(2) << std::setfill('0') <<
      static_cast<int>(high)
        << ' ' << std::hex << std::uppercase << std::setw(2) << std::setfill('0') <<
      static_cast<int>(low);
  }

  std::string make_ear_can_frame(const EarTarget & target) const
  {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::uppercase << std::setw(3) << std::setfill('0') << ear_can_id_;
    append_encoded_position(oss, target.left_roll_deg);
    append_encoded_position(oss, target.left_pitch_deg);
    append_encoded_position(oss, target.right_roll_deg);
    append_encoded_position(oss, target.right_pitch_deg);
    return oss.str();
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

  void publish_ear_can_target()
  {
    if (!enable_ear_can_output_ || !has_ear_target_) {
      return;
    }

    std_msgs::msg::String msg;
    msg.data = make_ear_can_frame(current_ear_target_);
    ear_can_pub_->publish(msg);
    last_ear_can_frame_ = msg.data;
  }

  void publish_controller_input(AxisState & axis)
  {
    std_msgs::msg::String measurement_msg;
    std_msgs::msg::String target_msg;
    measurement_msg.data = std::to_string(axis.position);
    target_msg.data = "target " + std::to_string(limited_mit_position(axis));
    axis.controller_measurement_pub->publish(measurement_msg);
    axis.controller_target_pub->publish(target_msg);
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
      axis.online = !axis_is_offline(axis);
      all_online = all_online && axis.online;
    }
    return all_online;
  }

  bool all_axes_enabled() const
  {
    for (const auto & axis : axes_) {
      if (axis.state != 1) {
        return false;
      }
    }
    return true;
  }

  bool all_axes_recovered() const
  {
    for (const auto & axis : axes_) {
      if (!axis.online || axis.feedback_hz < recovery_min_hz_) {
        return false;
      }
    }
    return true;
  }

  void publish_axis_command(AxisState & axis, const std::string & command)
  {
    std_msgs::msg::String msg;
    msg.data = command;
    axis.command_pub->publish(msg);
  }

  void publish_all_axes_command(const std::string & command)
  {
    for (auto & axis : axes_) {
      publish_axis_command(axis, command);
    }
  }

  double limited_mit_position(const AxisState & axis) const
  {
    return std::clamp(axis.mit_position, axis.mit_position_min, axis.mit_position_max);
  }

  std::string make_mit_command(const AxisState & axis) const
  {
    const auto position = limited_mit_position(axis);
    const auto torque = axis.mit_torque + axis.torque_feedforward;
    std::ostringstream oss;
    oss << "mit " << position << " " << axis.mit_velocity << " " << axis.mit_kp << " "
        << axis.mit_kd << " " << torque;
    return oss.str();
  }

  void publish_all_axes_mit_command()
  {
    for (auto & axis : axes_) {
      publish_axis_command(axis, make_mit_command(axis));
    }
  }

  void update_torque_feedforward()
  {
    if (safety_latched_ || !control_started_ || !mit_control_enabled_) {
      return;
    }

    for (auto & axis : axes_) {
      if (axis.online) {
        publish_controller_input(axis);
      }
    }
    publish_all_axes_mit_command();
  }

  void reset_startup_sequence()
  {
    control_started_ = false;
    mit_control_enabled_ = false;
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
      if (!axis.online || axis.state == 1 || !enable_retry_due(axis, now_time)) {
        continue;
      }
      publish_axis_command(axis, "enable");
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
      return;
    }
    if (!all_axes_enabled()) {
      send_enable_for_disabled_axes();
      return;
    }

    publish_all_axes_command("stop");
    control_started_ = true;
    if (pending_mit_enable_) {
      enable_mit_control();
      pending_mit_enable_ = false;
      RCLCPP_WARN(get_logger(), "all axes enabled; apply pending MIT body target");
    } else {
      RCLCPP_WARN(get_logger(), "all axes enabled; start 800Hz zero MIT communication");
    }
  }

  void set_body_target(double yaw, double roll, double pitch)
  {
    axes_[0].mit_position = std::clamp(yaw * axes_[0].position_sign, axes_[0].mit_position_min,
        axes_[0].mit_position_max);
    axes_[1].mit_position = std::clamp(roll * axes_[1].position_sign, axes_[1].mit_position_min,
        axes_[1].mit_position_max);
    axes_[2].mit_position = std::clamp(pitch * axes_[2].position_sign, axes_[2].mit_position_min,
        axes_[2].mit_position_max);
  }

  void enable_mit_control()
  {
    mit_control_enabled_ = true;
    publish_all_axes_mit_command();
  }

  void disable_mit_control()
  {
    mit_control_enabled_ = false;
    publish_all_axes_command("stop");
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
    set_body_target(values[0], values[1], values[2]);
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

    apply_external_target_values(values);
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

    enable_mit_control();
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
      pending_mit_enable_ = false;
      disable_mit_control();
      RCLCPP_WARN(get_logger(), "body control mode: STOP zero MIT");
      return;
    }

    if (op == "mit_on" && !safety_latched_ && !control_started_) {
      pending_mit_enable_ = true;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "body not ready yet; queue MIT enable request");
      return;
    }
    if ((op == "body_target" || op == "target_body") && !safety_latched_ && !control_started_) {
      handle_body_target_command(iss, command);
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
        disable_mit_control();
      } else {
        enable_mit_control();
      }
      RCLCPP_WARN(
        get_logger(), "body control mode: %s",
          mit_control_enabled_ ? "MIT configured axis params" : "STOP zero MIT");
      return;
    }
    if (op == "mit_on") {
      enable_mit_control();
      RCLCPP_WARN(get_logger(), "body control mode: MIT configured axis params");
      return;
    }
    if (op == "reset_zero" || op == "reset_body") {
      reset_body_target();
      return;
    }
    if (op == "body_target" || op == "target_body") {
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
    if (!safety_latched_) {
      return;
    }
    publish_all_axes_command("disable");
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
    } else if (!all_axes_enabled()) {
      feedback_log_ << "WAIT_ENABLE ";
    } else {
      feedback_log_ << (mit_control_enabled_ ? "MIT " : "STOP ");
    }

    for (const auto & axis : axes_) {
      feedback_log_ << axis.name << "_pos=" << axis.position
                    << " " << axis.name << "_state=" << axis.state
                    << " " << axis.name << "_hz=" << axis.feedback_hz
                    << " " << axis.name << "_torque_ff=" << axis.torque_feedforward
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
                  << " ear_right_pitch=" << current_ear_target_.right_pitch_deg
                  << " ear_can=" << last_ear_can_frame_ << " ";
    feedback_log_ << std::endl;
  }

  std::array<AxisState, 3> axes_;
  std::string feedback_log_path_;
  std::string control_topic_;
  std::string test_control_topic_;
  std::string external_target_topic_;
  std::string ear_target_topic_;
  std::string ear_can_tx_topic_;
  bool open_feedback_terminal_{true};
  int startup_check_period_ms_{100};
  int enable_retry_period_ms_{200};
  int offline_timeout_ms_{1000};
  rclcpp::Time start_time_{0, 0, RCL_ROS_TIME};
  bool safety_latched_{false};
  bool pending_mit_enable_{false};
  bool control_started_{false};
  bool mit_control_enabled_{false};
  int disable_period_ms_{10};
  double recovery_min_hz_{80.0};
  int print_period_ms_{100};
  int torque_feedforward_period_ms_{20};
  uint32_t ear_can_id_{0x18};
  double ear_position_scale_{100.0};
  double left_ear_roll_sign_{1.0};
  double left_ear_pitch_sign_{1.0};
  double right_ear_roll_sign_{1.0};
  double right_ear_pitch_sign_{1.0};
  double ear_can_publish_rate_hz_{200.0};
  bool enable_ear_can_output_{true};
  bool has_ear_target_{false};
  EarTarget current_ear_target_;
  std::vector<double> last_external_target_;
  std::string last_ear_can_frame_;
  std::ofstream feedback_log_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr test_control_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr legacy_control_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr external_target_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr ear_target_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ear_can_pub_;
  rclcpp::TimerBase::SharedPtr startup_timer_;
  rclcpp::TimerBase::SharedPtr disable_timer_;
  rclcpp::TimerBase::SharedPtr print_timer_;
  rclcpp::TimerBase::SharedPtr torque_feedforward_timer_;
  rclcpp::TimerBase::SharedPtr ear_can_timer_;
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
