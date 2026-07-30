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
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

namespace bangboo_body
{
namespace fs = std::filesystem;
namespace
{
constexpr double kPi = 3.14159265358979323846;

double deg_to_rad(double value)
{
  return value * kPi / 180.0;
}

std::string lower_copy(std::string text)
{
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
      });
  return text;
}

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

struct AxisFeedback
{
  double position{0.0};
  double velocity{0.0};
  double torque{0.0};
  int state{-1};
  bool has_feedback{false};
};

struct BodyTarget
{
  double yaw{0.0};
  double roll{0.0};
  double pitch{0.0};
};

struct EarTarget
{
  double left_roll{0.0};
  double left_pitch{0.0};
  double right_roll{0.0};
  double right_pitch{0.0};
};
struct MotionTarget
{
  BodyTarget body;
  EarTarget ears;
};

struct KeyPoint
{
  double time{0.0};
  MotionTarget target;
};
}  // namespace

class BodyMotionNode : public rclcpp::Node
{
public:
  BodyMotionNode()
  : Node("body_motion_node")
  {
    control_topic_ = declare_parameter<std::string>("body_control_topic", "body_control/test_command");
    command_topic_ = declare_parameter<std::string>("motion_command_topic", "body_motion/keyboard");
    status_topic_ = declare_parameter<std::string>("status_topic", "body_motion/status");
    ear_target_topic_ = declare_parameter<std::string>("ear_target_topic",
        "body_motion/ear_target");
    yaw_feedback_topic_ = declare_parameter<std::string>("yaw_feedback_topic",
        "dm_motor/yaw/feedback");
    roll_feedback_topic_ = declare_parameter<std::string>("roll_feedback_topic",
        "dm_motor/roll/feedback");
    pitch_feedback_topic_ = declare_parameter<std::string>("pitch_feedback_topic",
        "dm_motor/pitch/feedback");
    open_control_terminal_ = declare_parameter<bool>("open_control_terminal", true);
    bvh_path_ = declare_parameter<std::string>(
      "calibration_bvh_path", "");
    motion_root_ = declare_parameter<std::string>("motion_root", "");
    idle_motion_directory_ = declare_parameter<std::string>(
      "idle_motion_directory", "");
    sleepy_motion_directory_ = declare_parameter<std::string>(
      "sleepy_motion_directory", "");
    alert_motion_directory_ = declare_parameter<std::string>(
      "alert_motion_directory", "");
    protest_motion_directory_ = declare_parameter<std::string>(
      "protest_motion_directory", "");
    happy_motion_directory_ = declare_parameter<std::string>(
      "happy_motion_directory", "");
    idle_loop_count_ = declare_parameter<int>("idle_loop_count", 3);
    expressive_loop_count_ = declare_parameter<int>("expressive_loop_count", 1);
    playback_rate_hz_ = declare_parameter<double>("playback_rate_hz", 24.0);
    status_period_ms_ = declare_parameter<int>("status_period_ms", 100);
    yaw_min_ = declare_parameter<double>("yaw_min", -0.7);
    yaw_max_ = declare_parameter<double>("yaw_max", 0.7);
    roll_min_ = declare_parameter<double>("roll_min", -0.54);
    roll_max_ = declare_parameter<double>("roll_max", 0.54);
    pitch_min_ = declare_parameter<double>("pitch_min", -0.4);
    pitch_max_ = declare_parameter<double>("pitch_max", 0.5);
    yaw_scale_ = declare_parameter<double>("yaw_scale", 1.0);
    roll_scale_ = declare_parameter<double>("roll_scale", 1.0);
    pitch_scale_ = declare_parameter<double>("pitch_scale", 1.0);
    left_ear_pitch_channel_ = declare_parameter<int>("left_ear_pitch_channel", 11);
    left_ear_roll_channel_ = declare_parameter<int>("left_ear_roll_channel", 10);
    right_ear_pitch_channel_ = declare_parameter<int>("right_ear_pitch_channel", 20);
    right_ear_roll_channel_ = declare_parameter<int>("right_ear_roll_channel", 19);
    left_ear_pitch_scale_ = declare_parameter<double>("left_ear_pitch_scale", 1.0);
    left_ear_roll_scale_ = declare_parameter<double>("left_ear_roll_scale", 1.0);
    right_ear_pitch_scale_ = declare_parameter<double>("right_ear_pitch_scale", 1.0);
    right_ear_roll_scale_ = declare_parameter<double>("right_ear_roll_scale", 1.0);
    left_ear_pitch_offset_ = declare_parameter<double>("left_ear_pitch_offset", 0.0);
    left_ear_roll_offset_ = declare_parameter<double>("left_ear_roll_offset", 0.0);
    right_ear_pitch_offset_ = declare_parameter<double>("right_ear_pitch_offset", 0.0);
    right_ear_roll_offset_ = declare_parameter<double>("right_ear_roll_offset", 0.0);
    ear_pitch_min_ = declare_parameter<double>("ear_pitch_min", -90.0);
    ear_pitch_max_ = declare_parameter<double>("ear_pitch_max", 90.0);
    ear_roll_min_ = declare_parameter<double>("ear_roll_min", -90.0);
    ear_roll_max_ = declare_parameter<double>("ear_roll_max", 90.0);

    body_control_pub_ = create_publisher<std_msgs::msg::String>(control_topic_, rclcpp::QoS(10));
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(10));
    ear_target_pub_ = create_publisher<std_msgs::msg::String>(ear_target_topic_, rclcpp::QoS(10));
    command_sub_ = create_subscription<std_msgs::msg::String>(
      command_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_motion_command(msg->data);
      });

    yaw_feedback_sub_ = create_subscription<std_msgs::msg::String>(
      yaw_feedback_topic_, rclcpp::QoS(50), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_feedback(0, msg->data);
      });
    roll_feedback_sub_ = create_subscription<std_msgs::msg::String>(
      roll_feedback_topic_, rclcpp::QoS(50), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_feedback(1, msg->data);
      });
    pitch_feedback_sub_ = create_subscription<std_msgs::msg::String>(
      pitch_feedback_topic_, rclcpp::QoS(50), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_feedback(2, msg->data);
      });

    const auto playback_period = std::chrono::duration<double>(
      1.0 / std::max(1.0, playback_rate_hz_));
    playback_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(playback_period),
      [this]() {update_playback();});
    status_timer_ = create_wall_timer(
      std::chrono::milliseconds(status_period_ms_),
      [this]() {publish_status();});

    if (open_control_terminal_) {
      open_control_terminal();
    }

    RCLCPP_INFO(
      get_logger(),
      "body motion ready. command_topic=%s body_control_topic=%s bvh=%s idle_dir=%s",
      command_topic_.c_str(), control_topic_.c_str(), bvh_path_.c_str(),
      idle_motion_directory_.c_str());
  }

private:
  void open_control_terminal()
  {
    const std::string control_script = "ros2 run bangboo_body body_motion_keyboard_control.py " +
      shell_quote(command_topic_);
    const std::string control_cmd = "bash -lc " + shell_quote(control_script);
    open_terminal(
      control_cmd, "body motion",
      "ros2 run bangboo_body body_motion_keyboard_control.py " + shell_quote(command_topic_));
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

  void handle_feedback(size_t index, const std::string & text)
  {
    if (index >= feedback_.size()) {
      return;
    }
    double position = 0.0;
    double velocity = 0.0;
    double torque = 0.0;
    int state = -1;
    if (!read_number_after_key(text, "position=", position)) {
      return;
    }
    read_number_after_key(text, "velocity=", velocity);
    read_number_after_key(text, "torque=", torque);
    read_number_after_key(text, "state=", state);

    feedback_[index].position = position;
    feedback_[index].velocity = velocity;
    feedback_[index].torque = torque;
    feedback_[index].state = state;
    feedback_[index].has_feedback = true;
  }

  BodyTarget clamp_target(BodyTarget target) const
  {
    target.yaw = std::clamp(target.yaw, yaw_min_, yaw_max_);
    target.roll = std::clamp(target.roll, roll_min_, roll_max_);
    target.pitch = std::clamp(target.pitch, pitch_min_, pitch_max_);
    return target;
  }

  void publish_body_control_command(const std::string & command)
  {
    std_msgs::msg::String msg;
    msg.data = command;
    body_control_pub_->publish(msg);
  }

  void publish_target(const MotionTarget & target)
  {
    current_target_ = clamp_target(target.body);
    current_ear_target_ = clamp_ear_target(target.ears);

    std::ostringstream body_oss;
    body_oss << std::fixed << std::setprecision(6)
             << "body_target " << current_target_.yaw << " " << current_target_.roll << " " <<
      current_target_.pitch;
    publish_body_control_command(body_oss.str());
    publish_ear_target();
  }

  void publish_zero_target()
  {
    publish_target(MotionTarget{});
  }

  double value_at_channel(const std::vector<double> & values, int one_based_channel) const
  {
    if (one_based_channel <= 0) {
      return 0.0;
    }
    const size_t index = static_cast<size_t>(one_based_channel - 1);
    if (index >= values.size()) {
      return 0.0;
    }
    return values[index];
  }

  EarTarget clamp_ear_target(EarTarget target) const
  {
    target.left_roll = std::clamp(target.left_roll, ear_roll_min_, ear_roll_max_);
    target.left_pitch = std::clamp(target.left_pitch, ear_pitch_min_, ear_pitch_max_);
    target.right_roll = std::clamp(target.right_roll, ear_roll_min_, ear_roll_max_);
    target.right_pitch = std::clamp(target.right_pitch, ear_pitch_min_, ear_pitch_max_);
    return target;
  }

  EarTarget parse_ear_target(const std::vector<double> & values) const
  {
    return clamp_ear_target({
        value_at_channel(values,
          left_ear_roll_channel_) * left_ear_roll_scale_ + left_ear_roll_offset_,
        value_at_channel(values,
          left_ear_pitch_channel_) * left_ear_pitch_scale_ + left_ear_pitch_offset_,
        value_at_channel(values,
          right_ear_roll_channel_) * right_ear_roll_scale_ + right_ear_roll_offset_,
        value_at_channel(values,
          right_ear_pitch_channel_) * right_ear_pitch_scale_ + right_ear_pitch_offset_});
  }

  void publish_ear_target()
  {
    std_msgs::msg::String msg;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "left_roll_deg=" << current_ear_target_.left_roll
        << " left_pitch_deg=" << current_ear_target_.left_pitch
        << " right_roll_deg=" << current_ear_target_.right_roll
        << " right_pitch_deg=" << current_ear_target_.right_pitch;
    msg.data = oss.str();
    ear_target_pub_->publish(msg);
  }

  bool load_bvh_keypoints(
    const std::string & path, std::vector<KeyPoint> & keypoints, double & next_time,
    bool skip_first, size_t start_frame = 0U,
    size_t end_frame = std::numeric_limits<size_t>::max())
  {
    std::ifstream file(path);
    if (!file.is_open()) {
      return false;
    }

    std::vector<MotionTarget> raw_targets;
    std::string line;
    bool in_motion = false;
    int header_lines_after_motion = 0;
    double source_frame_time = 1.0 / 24.0;
    while (std::getline(file, line)) {
      if (!in_motion) {
        if (line == "MOTION") {
          in_motion = true;
        }
        continue;
      }
      if (header_lines_after_motion < 2) {
        const std::string frame_time_key = "Frame Time:";
        const auto frame_time_pos = line.find(frame_time_key);
        if (frame_time_pos != std::string::npos) {
          std::istringstream frame_time_stream(line.substr(frame_time_pos + frame_time_key.size()));
          double parsed_frame_time = 0.0;
          if (frame_time_stream >> parsed_frame_time && parsed_frame_time > 0.0) {
            source_frame_time = parsed_frame_time;
          }
        }
        ++header_lines_after_motion;
        continue;
      }

      std::istringstream iss(line);
      std::vector<double> values;
      double value = 0.0;
      while (iss >> value) {
        values.push_back(value);
      }
      if (values.size() < 6) {
        continue;
      }

      MotionTarget target;
      target.body.roll = deg_to_rad(values[3]) * roll_scale_;
      target.body.pitch = deg_to_rad(values[4]) * pitch_scale_;
      target.body.yaw = deg_to_rad(values[5]) * yaw_scale_;
      target.body = clamp_target(target.body);
      target.ears = parse_ear_target(values);
      raw_targets.push_back(target);
    }

    if (raw_targets.empty()) {
      return false;
    }

    if (start_frame >= raw_targets.size()) {
      return false;
    }

    const double safe_frame_time = std::max(1e-6, source_frame_time);
    const size_t safe_end_frame = std::min(end_frame, raw_targets.size() - 1U);
    size_t appended_count = 0;
    for (size_t i = start_frame; i <= safe_end_frame; ++i) {
      const bool duplicate_boundary = skip_first && i == start_frame && !keypoints.empty();
      if (duplicate_boundary) {
        continue;
      }
      keypoints.push_back(KeyPoint{next_time, raw_targets[i]});
      next_time += safe_frame_time;
      ++appended_count;
    }
    return appended_count > 0U;
  }

  bool load_bvh_body_targets(
    const std::string & path, std::vector<MotionTarget> & targets)
  {
    std::vector<KeyPoint> keypoints;
    double next_time = 0.0;
    if (!load_bvh_keypoints(path, keypoints, next_time, false)) {
      return false;
    }
    resample_motion_targets(keypoints, targets);
    return !targets.empty();
  }

  bool load_bvh_calibration(std::vector<MotionTarget> & targets)
  {
    return load_bvh_body_targets(bvh_path_, targets);
  }

  bool load_three_part_motion(
    const std::string & directory, const std::string & intro_file, const std::string & loop_file,
    const std::string & outro_file, int loop_count,
    std::vector<MotionTarget> & targets)
  {
    std::vector<KeyPoint> keypoints;
    double next_time = 0.0;
    bool ok = load_bvh_keypoints(directory + "/" + intro_file, keypoints, next_time, false);
    const int safe_loop_count = std::max(1, loop_count);
    for (int i = 0; i < safe_loop_count; ++i) {
      ok = load_bvh_keypoints(directory + "/" + loop_file, keypoints, next_time,
          !keypoints.empty()) &&
        ok;
    }
    ok = load_bvh_keypoints(directory + "/" + outro_file, keypoints, next_time,
        !keypoints.empty()) &&
      ok;

    resample_motion_targets(keypoints, targets);
    return ok && !targets.empty();
  }

  bool load_idle_motion(std::vector<MotionTarget> & targets)
  {
    const std::string intro_path = idle_motion_directory_ +
      "/邦布M4-U0-I0-E1待机渐入状态0~5帧.bvh";
    const std::string loop_path = idle_motion_directory_ +
      "/邦布M4-U0-I0-E1待机循环状态5~117帧.bvh";
    const std::string outro_path = idle_motion_directory_ +
      "/邦布M4-U0-I0-E1待机渐出状态117~122帧.bvh";

    constexpr size_t kIdleLoopEnterStart = 0U;
    constexpr size_t kIdleLoopEnterEnd = 13U;
    constexpr size_t kIdleLoopCycleStart = 13U;
    constexpr size_t kIdleLoopCycleEnd = 41U;
    constexpr size_t kIdleLoopExitStart = 41U;
    constexpr size_t kIdleLoopExitEnd = 112U;
    constexpr int kMinimalCyclesPerOriginalLoop = 3;

    std::vector<KeyPoint> keypoints;
    double next_time = 0.0;
    bool ok = load_bvh_keypoints(intro_path, keypoints, next_time, false);
    ok = load_bvh_keypoints(
      loop_path, keypoints, next_time, !keypoints.empty(),
      kIdleLoopEnterStart, kIdleLoopEnterEnd) && ok;

    const int safe_loop_count = std::max(1, idle_loop_count_);
    const int minimal_cycle_count = safe_loop_count * kMinimalCyclesPerOriginalLoop;
    for (int i = 0; i < minimal_cycle_count; ++i) {
      ok = load_bvh_keypoints(
        loop_path, keypoints, next_time, !keypoints.empty(),
        kIdleLoopCycleStart, kIdleLoopCycleEnd) && ok;
    }

    ok = load_bvh_keypoints(
      loop_path, keypoints, next_time, !keypoints.empty(),
      kIdleLoopExitStart, kIdleLoopExitEnd) && ok;
    ok = load_bvh_keypoints(outro_path, keypoints, next_time, !keypoints.empty()) && ok;

    resample_motion_targets(keypoints, targets);
    return ok && !targets.empty();
  }

  bool load_sleepy_motion(std::vector<MotionTarget> & targets)
  {
    return load_three_part_motion(
      sleepy_motion_directory_,
      "邦布M4-I0-U0-E0动画0~108帧.bvh",
      "邦布M4-I0-U0-E0动画108~296帧.bvh",
      "邦布M4-I0-U0-E0动画296~355帧.bvh",
      expressive_loop_count_, targets);
  }

  bool load_alert_motion(std::vector<MotionTarget> & targets)
  {
    return load_three_part_motion(
      alert_motion_directory_,
      "邦布M2-U1-I1-E0渐入动画0~113帧.bvh",
      "邦布M2-U1-I1-E0循环动画113~173帧.bvh",
      "邦布M2-U1-I1-E0渐出动画173~203帧.bvh",
      expressive_loop_count_, targets);
  }

  bool load_protest_motion(std::vector<MotionTarget> & targets)
  {
    return load_three_part_motion(
      protest_motion_directory_,
      "邦布M2-U1-I0-E1渐入动画0~50帧.bvh",
      "邦布M2-U1-I0-E1循环动画50~86帧.bvh",
      "邦布M2-U1-I0-E1渐出动画86~115帧.bvh",
      expressive_loop_count_, targets);
  }

  bool load_happy_motion(std::vector<MotionTarget> & targets)
  {
    return load_three_part_motion(
      happy_motion_directory_,
      "邦布M2-U0-I1-E1动画0~20帧.bvh",
      "邦布M2-U0-I1-E1动画20~72帧.bvh",
      "邦布M2-U0-I1-E1动画72~91帧.bvh",
      expressive_loop_count_, targets);
  }

  double lerp(double a, double b, double ratio) const
  {
    return a + (b - a) * ratio;
  }

  BodyTarget interpolate_body_target(const BodyTarget & a, const BodyTarget & b, double ratio) const
  {
    return clamp_target({
        lerp(a.yaw, b.yaw, ratio),
        lerp(a.roll, b.roll, ratio),
        lerp(a.pitch, b.pitch, ratio)});
  }

  EarTarget interpolate_ear_target(const EarTarget & a, const EarTarget & b, double ratio) const
  {
    return clamp_ear_target({
        lerp(a.left_roll, b.left_roll, ratio),
        lerp(a.left_pitch, b.left_pitch, ratio),
        lerp(a.right_roll, b.right_roll, ratio),
        lerp(a.right_pitch, b.right_pitch, ratio)});
  }

  MotionTarget interpolate(const KeyPoint & a, const KeyPoint & b, double time) const
  {
    const auto span = std::max(1e-6, b.time - a.time);
    const auto ratio = std::clamp((time - a.time) / span, 0.0, 1.0);
    return MotionTarget{
      interpolate_body_target(a.target.body, b.target.body, ratio),
      interpolate_ear_target(a.target.ears, b.target.ears, ratio)};
  }

  void resample_motion_targets(
    const std::vector<KeyPoint> & keypoints, std::vector<MotionTarget> & targets) const
  {
    if (keypoints.empty()) {
      return;
    }
    if (keypoints.size() == 1U) {
      targets.push_back(keypoints.front().target);
      return;
    }

    const double output_dt = 1.0 / std::max(1.0, playback_rate_hz_);
    const double start_time = keypoints.front().time;
    const double end_time = keypoints.back().time;
    const double duration = std::max(0.0, end_time - start_time);
    const auto output_count = static_cast<size_t>(std::floor(duration / output_dt)) + 1U;

    size_t left_index = 0;
    for (size_t out_index = 0; out_index < output_count; ++out_index) {
      const double t = std::min(end_time, start_time + static_cast<double>(out_index) * output_dt);
      while (left_index + 1U < keypoints.size() && keypoints[left_index + 1U].time < t) {
        ++left_index;
      }
      if (left_index + 1U >= keypoints.size()) {
        targets.push_back(keypoints.back().target);
        break;
      }
      targets.push_back(interpolate(keypoints[left_index], keypoints[left_index + 1U], t));
    }

    const double last_output_time = start_time + static_cast<double>(output_count - 1U) * output_dt;
    if (targets.empty() || end_time - last_output_time > output_dt * 0.5) {
      targets.push_back(keypoints.back().target);
    }
  }

  void make_fallback_calibration(std::vector<MotionTarget> & targets)
  {
    const std::vector<KeyPoint> points = {
      {0.00, {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {0.42, {{-0.7, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {0.83, {{0.7, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {1.25, {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {1.67, {{0.0, 0.0, 0.5}, {0.0, 0.0, 0.0, 0.0}}},
      {2.08, {{0.0, 0.0, -0.4}, {0.0, 0.0, 0.0, 0.0}}},
      {2.50, {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {2.92, {{0.0, 0.54, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {3.33, {{0.0, -0.54, 0.0}, {0.0, 0.0, 0.0, 0.0}}},
      {3.75, {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}}};

    const double dt = 1.0 / std::max(1.0, playback_rate_hz_);
    for (double t = 0.0; t <= points.back().time + 1e-6; t += dt) {
      for (size_t i = 1; i < points.size(); ++i) {
        if (t <= points[i].time) {
          targets.push_back(interpolate(points[i - 1], points[i], t));
          break;
        }
      }
    }
  }

  int motion_file_start_frame(const fs::path & path) const
  {
    const std::regex range("([0-9]+)~[0-9]+");
    const std::string name = path.filename().string();
    int start = 0;
    for (std::sregex_iterator it(name.begin(), name.end(), range), end; it != end; ++it) {
      start = std::stoi((*it)[1].str());
    }
    return start;
  }

  bool load_action_motion(const std::string & requested_code, std::vector<MotionTarget> & targets)
  {
    if (motion_root_.empty() || !fs::is_directory(motion_root_)) {return false;}
    std::string code = requested_code;
    const std::regex code_pattern("M([1-4])U([01])I([01])E([01])"); std::smatch match;
    if (!std::regex_match(code, match, code_pattern)) {return false;}
    const std::string prefix = "M" + match[1].str() + "-U" + match[2].str() + "-I" +
      match[3].str() + "-E" + match[4].str();
    fs::path directory;
    for (const auto & entry : fs::directory_iterator(motion_root_)) {
      if (entry.is_directory() && entry.path().filename().string().rfind(prefix, 0) == 0) {
        directory = entry.path(); break;
      }
    }
    if (directory.empty()) {return false;}
    std::vector<fs::path> files;
    for (const auto & entry : fs::directory_iterator(directory)) {
      if (entry.is_regular_file() && entry.path().extension() == ".bvh") {
        files.push_back(entry.path());
      }
    }
    std::sort(files.begin(), files.end(), [this](const fs::path & a, const fs::path & b) {
        return motion_file_start_frame(a) < motion_file_start_frame(b);
      });
    std::vector<KeyPoint> keypoints; double next_time = 0.0; bool ok = !files.empty();
    for (const auto & file : files) {
      ok = load_bvh_keypoints(file.string(), keypoints, next_time, !keypoints.empty()) && ok;
    }
    resample_motion_targets(keypoints, targets); return ok && !targets.empty();
  }

  void start_action_motion(const std::string & code)
  {
    std::vector<MotionTarget> targets;
    if (!load_action_motion(code, targets)) {
      RCLCPP_ERROR(get_logger(), "failed to load action BVH: %s root=%s", code.c_str(),
          motion_root_.c_str()); return;
    }
    RCLCPP_WARN(get_logger(), "loaded action %s: %zu motor target frames", code.c_str(),
        targets.size());
    start_motion(std::move(targets), code);
  }

  void start_motion(std::vector<MotionTarget> targets, const std::string & motion_name)
  {
    if (targets.empty()) {
      RCLCPP_ERROR(get_logger(), "%s motion is empty", motion_name.c_str());
      return;
    }

    active_motion_name_ = motion_name;
    motion_frames_ = std::move(targets);
    playback_index_ = 0;
    playing_ = true;
    publish_body_control_command("mit_on");
    publish_target(motion_frames_.front());
  }

  void start_calibration()
  {
    std::vector<MotionTarget> targets;
    if (load_bvh_calibration(targets)) {
      RCLCPP_WARN(get_logger(), "loaded body calibration from BVH: %zu frames", targets.size());
    } else {
      make_fallback_calibration(targets);
      RCLCPP_WARN(get_logger(), "use built-in body calibration fallback: %zu frames",
          targets.size());
    }
    start_motion(std::move(targets), "calibration");
  }

  void start_idle_motion()
  {
    std::vector<MotionTarget> targets;
    if (!load_idle_motion(targets)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "idle motion directory is empty or invalid; hold current body target");
      return;
    }
    RCLCPP_WARN(
      get_logger(), "loaded idle motion: %zu frames intro + %d loop(s) + outro",
      targets.size(), std::max(1, idle_loop_count_));
    start_motion(std::move(targets), "idle");
  }

  void start_sleepy_motion()
  {
    std::vector<MotionTarget> targets;
    if (!load_sleepy_motion(targets)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "sleepy motion directory is empty or invalid; hold current body target");
      return;
    }
    RCLCPP_WARN(get_logger(), "loaded sleepy motion: %zu frames", targets.size());
    start_motion(std::move(targets), "sleepy");
  }

  void start_alert_motion()
  {
    std::vector<MotionTarget> targets;
    if (!load_alert_motion(targets)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "alert motion directory is empty or invalid; hold current body target");
      return;
    }
    RCLCPP_WARN(get_logger(), "loaded alert motion: %zu frames", targets.size());
    start_motion(std::move(targets), "alert");
  }

  void start_protest_motion()
  {
    std::vector<MotionTarget> targets;
    if (!load_protest_motion(targets)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "protest motion directory is empty or invalid; hold current body target");
      return;
    }
    RCLCPP_WARN(get_logger(), "loaded protest motion: %zu frames", targets.size());
    start_motion(std::move(targets), "protest");
  }

  void start_happy_motion()
  {
    std::vector<MotionTarget> targets;
    if (!load_happy_motion(targets)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "happy motion directory is empty or invalid; hold current body target");
      return;
    }
    RCLCPP_WARN(get_logger(), "loaded happy motion: %zu frames", targets.size());
    start_motion(std::move(targets), "happy");
  }


  void reset_zero()
  {
    playing_ = false;
    playback_index_ = 0;
    publish_body_control_command("mit_on");
    publish_body_control_command("reset_zero");
    current_target_ = {0.0, 0.0, 0.0};
    current_ear_target_ = {0.0, 0.0, 0.0, 0.0};
    publish_ear_target();
    active_motion_name_ = "idle";
    RCLCPP_WARN(get_logger(), "reset body target to yaw=0 roll=0 pitch=0");
  }

  void stop_motion()
  {
    playing_ = false;
    playback_index_ = 0;
    publish_body_control_command("mit_off");
    active_motion_name_ = "idle";
    RCLCPP_WARN(get_logger(), "stop body motion and switch body control to STOP");
  }

  void handle_motion_command(const std::string & command)
  {
    const auto normalized = lower_copy(command);
    if (std::regex_match(normalized, std::regex("m[1-4]u[01]i[01]e[01]"))) {
      std::string code = normalized;
      std::transform(code.begin(), code.end(), code.begin(), [](unsigned char c) {
          return static_cast<char>(std::toupper(c));
      });
      start_action_motion(code);
      return;
    }
    if (normalized == "r" || normalized == "reset" || normalized == "reset_zero") {
      reset_zero();
      return;
    }
    if (normalized == "0" || normalized == "calibrate" || normalized == "calibration") {
      start_calibration();
      return;
    }
    if (normalized == "1" || normalized == "idle" || normalized == "standby") {
      start_idle_motion();
      return;
    }
    if (normalized == "2" || normalized == "sleepy") {
      start_sleepy_motion();
      return;
    }
    if (normalized == "3" || normalized == "alert") {
      start_alert_motion();
      return;
    }
    if (normalized == "4" || normalized == "protest" || normalized == "angry") {
      start_protest_motion();
      return;
    }
    if (normalized == "5" || normalized == "happy" || normalized == "welcome") {
      start_happy_motion();
      return;
    }
    if (normalized == "stop" || command == " ") {
      stop_motion();
      return;
    }
    RCLCPP_WARN(get_logger(), "unknown body motion command: %s", command.c_str());
  }

  void update_playback()
  {
    if (!playing_) {
      return;
    }
    if (playback_index_ >= motion_frames_.size()) {
      playing_ = false;
      publish_zero_target();
      RCLCPP_WARN(get_logger(), "body %s motion finished; hold zero target",
          active_motion_name_.c_str());
      return;
    }

    publish_target(motion_frames_[playback_index_]);
    ++playback_index_;
  }

  void publish_status()
  {
    std_msgs::msg::String msg;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "mode=" << (playing_ ? active_motion_name_ : std::string("idle"))
        << " frame=" << playback_index_ << "/" << motion_frames_.size()
        << " target_yaw=" << current_target_.yaw
        << " target_roll=" << current_target_.roll
        << " target_pitch=" << current_target_.pitch
        << " left_ear_roll_deg=" << current_ear_target_.left_roll
        << " left_ear_pitch_deg=" << current_ear_target_.left_pitch
        << " right_ear_roll_deg=" << current_ear_target_.right_roll
        << " right_ear_pitch_deg=" << current_ear_target_.right_pitch
        << " yaw_pos=" << feedback_[0].position << " yaw_state=" << feedback_[0].state
        << " roll_pos=" << feedback_[1].position << " roll_state=" << feedback_[1].state
        << " pitch_pos=" << feedback_[2].position << " pitch_state=" << feedback_[2].state;
    msg.data = oss.str();
    status_pub_->publish(msg);
  }

  std::string control_topic_;
  std::string command_topic_;
  std::string status_topic_;
  std::string ear_target_topic_;
  std::string yaw_feedback_topic_;
  std::string roll_feedback_topic_;
  std::string pitch_feedback_topic_;
  std::string bvh_path_;
  std::string motion_root_;
  std::string idle_motion_directory_;
  std::string sleepy_motion_directory_;
  std::string alert_motion_directory_;
  std::string protest_motion_directory_;
  std::string happy_motion_directory_;
  std::string active_motion_name_{"idle"};
  bool open_control_terminal_{true};
  int idle_loop_count_{3};
  int expressive_loop_count_{1};
  double playback_rate_hz_{24.0};
  int status_period_ms_{100};
  double yaw_min_{-0.7};
  double yaw_max_{0.7};
  double roll_min_{-0.54};
  double roll_max_{0.54};
  double pitch_min_{-0.4};
  double pitch_max_{0.5};
  double yaw_scale_{1.0};
  double roll_scale_{1.0};
  double pitch_scale_{1.0};
  int left_ear_pitch_channel_{11};
  int left_ear_roll_channel_{10};
  int right_ear_pitch_channel_{20};
  int right_ear_roll_channel_{19};
  double left_ear_pitch_scale_{1.0};
  double left_ear_roll_scale_{1.0};
  double right_ear_pitch_scale_{1.0};
  double right_ear_roll_scale_{1.0};
  double left_ear_pitch_offset_{0.0};
  double left_ear_roll_offset_{0.0};
  double right_ear_pitch_offset_{0.0};
  double right_ear_roll_offset_{0.0};
  double ear_pitch_min_{-90.0};
  double ear_pitch_max_{90.0};
  double ear_roll_min_{-90.0};
  double ear_roll_max_{90.0};
  bool playing_{false};
  size_t playback_index_{0};
  BodyTarget current_target_;
  EarTarget current_ear_target_;
  std::vector<MotionTarget> motion_frames_;
  std::array<AxisFeedback, 3> feedback_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr body_control_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr ear_target_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr command_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr yaw_feedback_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr roll_feedback_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr pitch_feedback_sub_;
  rclcpp::TimerBase::SharedPtr playback_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::BodyMotionNode>());
  } catch (const std::exception & ex) {
    std::cerr << "body_motion_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
