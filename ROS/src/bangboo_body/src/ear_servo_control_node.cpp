// Copyright 2026 zero

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

namespace bangboo_body
{
namespace
{
constexpr uint8_t kRead = 0x02;
constexpr uint8_t kWrite = 0x03;
constexpr uint8_t kModeAddress = 33;
constexpr uint8_t kCurrentMode = 2;
constexpr uint8_t kPositionMode = 0;
constexpr uint8_t kTorqueEnableAddress = 40;
constexpr uint8_t kGoalCurrentAddress = 44;
constexpr uint8_t kPresentPositionAddress = 56;
constexpr uint8_t kPresentCurrentAddress = 69;
constexpr double kSpeedUnitDegPerSecond = 0.732 * 6.0;

struct AxisConfig
{
  std::string name;
  int servo_id{0};
  double min_deg{0.0};
  double max_deg{0.0};
  int min_position{0};
  int max_position{0};
  double kp{0.0};
  double kd{0.0};
  int current_sign{-1};
};

struct ServoState
{
  int position{0};
  double angle_deg{0.0};
  double speed_deg_s{0.0};
  int present_current{0};
};

struct Setpoint
{
  double angle_deg{0.0};
  double speed_deg_s{0.0};
  double acceleration_deg_s2{0.0};
};

double clamp(double value, double low, double high)
{
  return std::max(low, std::min(high, value));
}
double lerp(double value, double in_low, double in_high, double out_low, double out_high)
{
  return out_low + (value - in_low) * (out_high - out_low) / (in_high - in_low);
}

int decode_signed_15(uint16_t value)
{
  return (value & 0x8000U) != 0U ? -static_cast<int>(value & 0x7FFFU) :
         static_cast<int>(value);
}

uint16_t encode_signed_15(int value)
{
  return value < 0 ? static_cast<uint16_t>((-value) | 0x8000) :
         static_cast<uint16_t>(value);
}

std::string shell_quote(const std::string & text)
{
  std::string quoted = "'";
  for (const char character : text) {
    quoted += character == '\'' ? "'\\''" : std::string(1, character);
  }
  return quoted + "'";
}

class HlsSerialBus
{
public:
  HlsSerialBus(std::string port, int baud_rate, int timeout_ms)
  : port_(std::move(port)), baud_rate_(baud_rate), timeout_ms_(timeout_ms) {}

  ~HlsSerialBus() {close_port();}

  void open_port()
  {
    if (baud_rate_ != 1000000) {
      throw std::runtime_error("the embedded HLS driver supports baud_rate=1000000");
    }
    fd_ = ::open(port_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
      throw std::runtime_error("cannot open " + port_ + ": " + std::strerror(errno));
    }
    termios options{};
    if (tcgetattr(fd_, &options) != 0) {
      throw_system_error("tcgetattr");
    }
    cfmakeraw(&options);
    cfsetispeed(&options, B1000000);
    cfsetospeed(&options, B1000000);
    options.c_cflag |= CLOCAL | CREAD;
    options.c_cflag &= ~CRTSCTS;
    options.c_cc[VMIN] = 0;
    options.c_cc[VTIME] = 0;
    if (tcsetattr(fd_, TCSANOW, &options) != 0) {
      throw_system_error("tcsetattr");
    }
    tcflush(fd_, TCIOFLUSH);
  }

  void close_port()
  {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  std::vector<uint8_t> read_register(int id, uint8_t address, uint8_t length)
  {
    return transact(id, kRead, {address, length}, length);
  }

  void write_byte(int id, uint8_t address, uint8_t value)
  {
    transact(id, kWrite, {address, value}, 0);
  }

  void write_word(int id, uint8_t address, uint16_t value)
  {
    transact(
      id, kWrite,
      {address, static_cast<uint8_t>(value & 0xFFU),
        static_cast<uint8_t>((value >> 8) & 0xFFU)}, 0);
  }

private:
  [[noreturn]] void throw_system_error(const std::string & operation)
  {
    const auto message = operation + " failed: " + std::strerror(errno);
    close_port();
    throw std::runtime_error(message);
  }

  std::vector<uint8_t> transact(
    int id, uint8_t instruction, const std::vector<uint8_t> & parameters,
    std::size_t expected_parameters)
  {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (fd_ < 0) {
      throw std::runtime_error("servo serial port is closed");
    }
    std::vector<uint8_t> packet(parameters.size() + 6, 0);
    packet[0] = 0xFF;
    packet[1] = 0xFF;
    packet[2] = static_cast<uint8_t>(id);
    packet[3] = static_cast<uint8_t>(parameters.size() + 2);
    packet[4] = instruction;
    std::copy(parameters.begin(), parameters.end(), packet.begin() + 5);
    unsigned int checksum = 0;
    for (std::size_t i = 2; i + 1 < packet.size(); ++i) {
      checksum += packet[i];
    }
    packet.back() = static_cast<uint8_t>(~checksum & 0xFFU);

    tcflush(fd_, TCIFLUSH);
    std::size_t sent = 0;
    while (sent < packet.size()) {
      const auto count = ::write(fd_, packet.data() + sent, packet.size() - sent);
      if (count > 0) {
        sent += static_cast<std::size_t>(count);
      } else if (count < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
        throw std::runtime_error("serial write failed: " + std::string(std::strerror(errno)));
      }
    }
    tcdrain(fd_);
    auto response = receive_packet(expected_parameters + 6);
    if (response[2] != static_cast<uint8_t>(id)) {
      throw std::runtime_error("received a response from an unexpected servo ID");
    }
    if (response[4] != 0) {
      std::ostringstream stream;
      stream << "ID" << id << " servo error 0x" << std::hex << static_cast<int>(response[4]);
      throw std::runtime_error(stream.str());
    }
    return {response.begin() + 5, response.end() - 1};
  }

  std::vector<uint8_t> receive_packet(std::size_t expected_minimum)
  {
    std::vector<uint8_t> data;
    std::size_t expected = expected_minimum;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
    while (std::chrono::steady_clock::now() < deadline) {
      pollfd descriptor{fd_, POLLIN, 0};
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now()).count();
      const auto ready = poll(&descriptor, 1, static_cast<int>(std::max<int64_t>(1, remaining)));
      if (ready < 0 && errno != EINTR) {
        throw std::runtime_error("serial poll failed: " + std::string(std::strerror(errno)));
      }
      if (ready <= 0) {
        continue;
      }
      std::array<uint8_t, 128> chunk{};
      const auto count = ::read(fd_, chunk.data(), chunk.size());
      if (count > 0) {
        data.insert(data.end(), chunk.begin(), chunk.begin() + count);
      }
      while (data.size() >= 2 && !(data[0] == 0xFF && data[1] == 0xFF)) {
        data.erase(data.begin());
      }
      if (data.size() >= 4) {
        expected = static_cast<std::size_t>(data[3]) + 4;
      }
      if (expected >= 6 && data.size() >= expected) {
        data.resize(expected);
        unsigned int checksum = 0;
        for (std::size_t i = 2; i + 1 < data.size(); ++i) {
          checksum += data[i];
        }
        if (data.back() != static_cast<uint8_t>(~checksum & 0xFFU)) {
          throw std::runtime_error("servo response checksum mismatch");
        }
        return data;
      }
    }
    throw std::runtime_error("servo response timeout on " + port_);
  }

  std::string port_;
  int baud_rate_{1000000};
  int timeout_ms_{20};
  int fd_{-1};
  std::mutex io_mutex_;
};
}  // namespace

class EarServoControlNode : public rclcpp::Node
{
public:
  EarServoControlNode()
  : Node("ear_servo_control_node")
  {
    port_ = declare_parameter<std::string>("port", "auto");
    baud_rate_ = declare_parameter<int>("baud_rate", 1000000);
    serial_timeout_ms_ = declare_parameter<int>("serial_timeout_ms", 50);
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 50.0);
    transition_seconds_ = declare_parameter<double>("transition_seconds", 1.0);
    max_setpoint_velocity_deg_s_ = std::max(1.0,
      declare_parameter<double>("max_setpoint_velocity_deg_s", 120.0));
    max_setpoint_acceleration_deg_s2_ = std::max(1.0,
      declare_parameter<double>("max_setpoint_acceleration_deg_s2", 600.0));
    limit_margin_deg_ = declare_parameter<double>("limit_margin_deg", 3.0);
    position_slack_ = declare_parameter<int>("position_slack", 0);
    enable_position_limit_protection_ = declare_parameter<bool>(
      "enable_position_limit_protection", true);
    print_positions_ = declare_parameter<bool>("print_positions", true);
    print_torque_feedback_ = declare_parameter<bool>("print_torque_feedback", true);
    torque_report_period_ms_ = declare_parameter<int>("torque_report_period_ms", 1000);
    torque_report_period_ms_ = std::max(100, torque_report_period_ms_);
    restore_position_mode_ = declare_parameter<bool>("restore_position_mode", true);
    max_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("max_current_raw", 150), 1, 2047));
    startup_home_max_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("startup_home_max_current_raw", 30), 1,
      max_current_raw_));
    command_timeout_seconds_ = std::max(0.1,
      declare_parameter<double>("command_timeout_seconds", 1.5));
    open_control_terminal_ = declare_parameter<bool>("open_control_terminal", true);
    target_topic_ = declare_parameter<std::string>("target_topic", "ear_servo/target");
    command_topic_ = declare_parameter<std::string>("command_topic", "ear_servo/keyboard");
    status_topic_ = declare_parameter<std::string>("status_topic", "ear_servo/status");
    status_period_ms_ = declare_parameter<int>("status_period_ms", 200);
    startup_home_on_start_ = declare_parameter<bool>("startup_home_on_start", false);
    startup_home_duration_seconds_ = std::max(0.05,
      declare_parameter<double>("startup_home_duration_seconds", 1.0));
    startup_home_timeout_seconds_ = std::max(startup_home_duration_seconds_,
      declare_parameter<double>("startup_home_timeout_seconds", 5.0));
    startup_neutral_targets_ = {
      declare_parameter<double>("left_roll.neutral_deg", 0.0),
      declare_parameter<double>("left_pitch.neutral_deg", 0.0),
      declare_parameter<double>("right_roll.neutral_deg", 0.0),
      declare_parameter<double>("right_pitch.neutral_deg", 0.0)};
    load_axes();

    port_ = resolve_port(port_);
    bus_ = std::make_unique<HlsSerialBus>(port_, baud_rate_, serial_timeout_ms_);
    bus_->open_port();
    read_initial_states();

    target_sub_ = create_subscription<std_msgs::msg::String>(
      target_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr message) {
        handle_target(message->data);
      });
    command_sub_ = create_subscription<std_msgs::msg::String>(
      command_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr message) {
        handle_command(message->data);
      });
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(10));
    status_timer_ = create_wall_timer(
      std::chrono::milliseconds(status_period_ms_), [this]() {publish_status();});
    torque_timer_ = create_wall_timer(
      std::chrono::milliseconds(torque_report_period_ms_),
      [this]() {print_torque_feedback();});
    control_thread_ = std::thread([this]() {control_loop();});
    if (startup_home_on_start_) {
      try {
        RCLCPP_WARN(
          get_logger(),
          "startup homing armed: LRoll=%.2f LPitch=%.2f RRoll=%.2f RPitch=%.2f duration=%.2f",
          startup_neutral_targets_[0], startup_neutral_targets_[1],
          startup_neutral_targets_[2], startup_neutral_targets_[3],
          startup_home_duration_seconds_);
        startup_homing_.store(true);
        startup_home_until_ = std::chrono::steady_clock::now() +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(startup_home_timeout_seconds_));
        accept_target(startup_neutral_targets_, startup_home_duration_seconds_);
      } catch (const std::exception & error) {
        safe_stop();
        RCLCPP_ERROR(get_logger(), "startup homing refused: %s", error.what());
      }
    }
    if (open_control_terminal_) {
      start_keyboard_fifo();
    }
    RCLCPP_INFO(
      get_logger(), "four-servo controller ready. port=%s baud=%d target=/%s",
      port_.c_str(), baud_rate_, target_topic_.c_str());
  }

  ~EarServoControlNode() override
  {
    running_.store(false);
    // Disable torque before waiting for worker teardown. A blocked join must not
    // leave the servos holding their last current command.
    safe_stop();
    unblock_keyboard_fifo();
    if (keyboard_thread_.joinable()) {
      keyboard_thread_.join();
    }
    if (control_thread_.joinable()) {
      control_thread_.join();
    }
    safe_stop();
    if (!fifo_path_.empty()) {
      unlink(fifo_path_.c_str());
    }
  }

private:
  void load_axes()
  {
    configure_axis(0, "left_roll", 3, -18.0, 12.0, 2040, 2423, 14.0, 0.80, -1);
    configure_axis(1, "left_pitch", 2, -50.0, 35.0, 2994, 2040, 14.0, 0.80, 1);
    configure_axis(2, "right_roll", 0, -12.0, 18.0, 1673, 2060, 14.0, 0.80, -1);
    configure_axis(3, "right_pitch", 1, -50.0, 35.0, 1085, 2060, 14.0, 0.80, -1);
    std::array<int, 4> ids{};
    std::transform(axes_.begin(), axes_.end(), ids.begin(), [](const AxisConfig & axis) {
      return axis.servo_id;
    });
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
      throw std::runtime_error("servo IDs must be unique");
    }
  }

  void configure_axis(
    std::size_t index, const std::string & name, int id, double min_deg, double max_deg,
    int min_position, int max_position, double kp, double kd, int current_sign)
  {
    const auto prefix = name + ".";
    auto & axis = axes_[index];
    axis.name = name;
    axis.servo_id = declare_parameter<int>(prefix + "servo_id", id);
    axis.min_deg = declare_parameter<double>(prefix + "min_deg", min_deg);
    axis.max_deg = declare_parameter<double>(prefix + "max_deg", max_deg);
    axis.min_position = declare_parameter<int>(prefix + "min_position", min_position);
    axis.max_position = declare_parameter<int>(prefix + "max_position", max_position);
    axis.kp = declare_parameter<double>(prefix + "kp", kp);
    axis.kd = declare_parameter<double>(prefix + "kd", kd);
    axis.current_sign = declare_parameter<int>(prefix + "current_sign", current_sign);
    if (axis.current_sign != -1 && axis.current_sign != 1) {
      throw std::runtime_error(prefix + "current_sign must be -1 or 1");
    }
  }

  std::string resolve_port(const std::string & configured) const
  {
    if (configured != "auto") {
      return configured;
    }
    std::vector<std::string> matches;
    const std::filesystem::path directory("/dev/serial/by-id");
    if (std::filesystem::is_directory(directory)) {
      for (const auto & entry : std::filesystem::directory_iterator(directory)) {
        auto name = entry.path().filename().string();
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });
        if (name.find("usb_single_serial") != std::string::npos ||
          name.find("1a86") != std::string::npos || name.find("feetech") != std::string::npos)
        {
          matches.push_back(entry.path().string());
        }
      }
    }
    if (matches.size() != 1) {
      throw std::runtime_error(
              matches.empty() ? "servo signal board not found under /dev/serial/by-id" :
              "multiple servo signal boards found; set port explicitly");
    }
    return matches.front();
  }

  ServoState read_servo(const AxisConfig & axis)
  {
    const auto position_speed = bus_->read_register(axis.servo_id, kPresentPositionAddress, 4);
    const auto current_bytes = bus_->read_register(axis.servo_id, kPresentCurrentAddress, 2);
    const auto position_raw = static_cast<uint16_t>(position_speed[0] | (position_speed[1] << 8));
    const auto speed_raw = static_cast<uint16_t>(position_speed[2] | (position_speed[3] << 8));
    const auto current_raw = static_cast<uint16_t>(current_bytes[0] | (current_bytes[1] << 8));
    const int position = decode_signed_15(position_raw);
    const int low = std::min(axis.min_position, axis.max_position) - position_slack_;
    const int high = std::max(axis.min_position, axis.max_position) + position_slack_;
    if (enable_position_limit_protection_ && (position < low || position > high)) {
      std::ostringstream message;
      message << "ID" << axis.servo_id << " " << axis.name << " position " << position <<
        " outside " << low << ".." << high;
      throw std::runtime_error(message.str());
    }
    // Servo speed is reported in the raw encoder direction. Convert it to the
    // configured logical-angle direction as well. This matters for mirrored
    // axes such as left_pitch, whose raw position decreases as its logical
    // angle increases; otherwise the D term becomes positive feedback.
    const double feedback_direction = axis.max_position >= axis.min_position ? 1.0 : -1.0;
    return {
      position,
      lerp(position, axis.min_position, axis.max_position, axis.min_deg, axis.max_deg),
      decode_signed_15(speed_raw) * kSpeedUnitDegPerSecond * feedback_direction,
      decode_signed_15(current_raw)};
  }

  std::array<ServoState, 4> read_all()
  {
    std::array<ServoState, 4> states{};
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      states[i] = read_servo(axes_[i]);
    }
    return states;
  }

  void read_initial_states()
  {
    const auto states = read_all();
    std::lock_guard<std::mutex> lock(state_mutex_);
    states_ = states;
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      setpoints_[i].angle_deg = clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg);
      trajectory_start_[i] = setpoints_[i];
      trajectory_goal_[i] = setpoints_[i];
    }
  }

  void arm()
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    if (armed_.load()) {
      return;
    }
    for (const auto & axis : axes_) {
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 0);
      bus_->write_byte(axis.servo_id, kModeAddress, kCurrentMode);
      bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(0));
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 1);
    }
    armed_.store(true);
    std::lock_guard<std::mutex> lock(state_mutex_);
    mode_ = "TRACKING";
  }

  void safe_stop()
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    armed_.store(false);
    startup_homing_.store(false);
    if (!bus_) {
      return;
    }
    for (const auto & axis : axes_) {
      try {bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(0));} catch (...) {}
    }
    for (const auto & axis : axes_) {
      try {
        bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 0);
        if (restore_position_mode_) {
          bus_->write_byte(axis.servo_id, kModeAddress, kPositionMode);
        }
      } catch (...) {}
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (mode_ != "ERROR") {mode_ = "IDLE";}
  }

  std::array<Setpoint, 4> sample_setpoints(std::chrono::steady_clock::time_point now)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const double duration = std::max(0.05, trajectory_duration_);
    const double dt = clamp(
      std::chrono::duration<double>(now - last_setpoint_update_at_).count(), 0.0, 0.1);
    last_setpoint_update_at_ = now;
    std::array<Setpoint, 4> output{};
    for (std::size_t i = 0; i < output.size(); ++i) {
      const double error = trajectory_goal_[i].angle_deg - setpoints_[i].angle_deg;
      const double desired_velocity = clamp(
        error / duration, -max_setpoint_velocity_deg_s_, max_setpoint_velocity_deg_s_);
      const double maximum_velocity_change = max_setpoint_acceleration_deg_s2_ * dt;
      const double velocity_change = clamp(
        desired_velocity - setpoints_[i].speed_deg_s,
        -maximum_velocity_change, maximum_velocity_change);
      double velocity = setpoints_[i].speed_deg_s + velocity_change;
      double position = setpoints_[i].angle_deg + velocity * dt;
      if ((error > 0.0 && position >= trajectory_goal_[i].angle_deg) ||
        (error < 0.0 && position <= trajectory_goal_[i].angle_deg) ||
        std::abs(error) < 1e-6)
      {
        position = trajectory_goal_[i].angle_deg;
        velocity = 0.0;
      }
      output[i] = {position, velocity, dt > 0.0 ? velocity_change / dt : 0.0};
    }
    return output;
  }

  int apply_margin(const AxisConfig & axis, const ServoState & state, int current) const
  {
    const int effort = current * axis.current_sign;
    if (state.angle_deg <= axis.min_deg + limit_margin_deg_ && effort < 0) {
      return 0;
    }
    if (state.angle_deg >= axis.max_deg - limit_margin_deg_ && effort > 0) {
      return 0;
    }
    return current;
  }

  void control_step()
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    if (!armed_.load()) {return;}
    const auto states = read_all();
    const auto setpoints = sample_setpoints(std::chrono::steady_clock::now());
    std::array<int, 4> currents{};
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      const auto & axis = axes_[i];
      const double effort = axis.kp * (setpoints[i].angle_deg - states[i].angle_deg) +
        axis.kd * (setpoints[i].speed_deg_s - states[i].speed_deg_s);
      int current = static_cast<int>(std::lround(effort * axis.current_sign));
      if (enable_position_limit_protection_) {
        current = apply_margin(axis, states[i], current);
      }
      const int current_limit = startup_homing_.load() ?
        startup_home_max_current_raw_ : max_current_raw_;
      current = std::clamp(current, -current_limit, current_limit);
      bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(current));
      currents[i] = current;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    states_ = states;
    setpoints_ = setpoints;
    currents_ = currents;
  }

  void control_loop()
  {
    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, control_rate_hz_));
    auto next = std::chrono::steady_clock::now();
    while (running_.load()) {
      try {
        if (armed_.load()) {
          const double command_age = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - last_target_at_).count();
          const auto now = std::chrono::steady_clock::now();
          if (startup_homing_.load() && now >= startup_home_until_) {
            RCLCPP_WARN(get_logger(),
              "startup homing safety window ended after %.3fs; disabling all servos",
              startup_home_timeout_seconds_);
            safe_stop();
          } else if (!startup_homing_.load() && command_age > command_timeout_seconds_) {
            RCLCPP_ERROR(get_logger(),
              "ear target watchdog expired after %.3fs; disabling all servos", command_age);
            safe_stop();
          } else {
            control_step();
          }
        }
      } catch (const std::exception & error) {
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          last_error_ = error.what();
          mode_ = "ERROR";
        }
        RCLCPP_ERROR(get_logger(), "servo control stopped: %s", error.what());
        safe_stop();
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          mode_ = "ERROR";
        }
      }
      next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      std::this_thread::sleep_until(next);
      if (std::chrono::steady_clock::now() > next + period) {
        next = std::chrono::steady_clock::now();
      }
    }
  }

  std::pair<std::array<double, 4>, double> parse_target(const std::string & text) const
  {
    std::string normalized = text;
    std::replace(normalized.begin(), normalized.end(), ',', ' ');
    std::istringstream stream(normalized);
    std::string first;
    stream >> first;
    if (first == "target" || first == "servo_target") {
      stream >> first;
    }
    std::array<double, 4> values{};
    try {values[0] = std::stod(first);} catch (...) {
      throw std::runtime_error("expected: left_roll left_pitch right_roll right_pitch [seconds]");
    }
    if (!(stream >> values[1] >> values[2] >> values[3])) {
      throw std::runtime_error("expected: left_roll left_pitch right_roll right_pitch [seconds]");
    }
    double duration = transition_seconds_;
    stream >> duration;
    return {values, std::max(0.05, duration)};
  }

  void accept_target(const std::array<double, 4> & values, double duration)
  {
    const bool needs_arm = !armed_.load();
    std::array<ServoState, 4> states{};
    if (needs_arm) {
      // Streaming Agent targets only replace the goal. The 50 Hz control loop
      // owns serial feedback and preserves setpoint position and velocity.
      std::lock_guard<std::mutex> operation_lock(operation_mutex_);
      states = read_all();
    }
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (needs_arm) {
        states_ = states;
      }
      for (std::size_t i = 0; i < axes_.size(); ++i) {
        trajectory_goal_[i].angle_deg =
          clamp(values[i], axes_[i].min_deg, axes_[i].max_deg);
        if (needs_arm) {
          setpoints_[i] = {
            clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg),
            0.0,
            0.0};
        }
      }
      trajectory_started_at_ = std::chrono::steady_clock::now();
      last_target_at_ = trajectory_started_at_;
      if (needs_arm) {
        last_setpoint_update_at_ = trajectory_started_at_;
      }
      trajectory_duration_ = duration;
      last_error_.clear();
    }
    if (needs_arm) {
      arm();
    }
  }

  void handle_target(const std::string & text)
  {
    if (startup_homing_.load()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore Agent ear targets until startup homing safety window ends");
      return;
    }
    try {
      const auto [values, duration] = parse_target(text);
      accept_target(values, duration);
      RCLCPP_INFO(
        get_logger(), "target LRoll=%.2f LPitch=%.2f RRoll=%.2f RPitch=%.2f duration=%.2f",
        values[0], values[1], values[2], values[3], duration);
    } catch (const std::exception & error) {
      RCLCPP_WARN(get_logger(), "target rejected: %s", error.what());
    }
  }

  void handle_command(const std::string & text)
  {
    if (text == "stop" || text == "off") {
      safe_stop();
    } else if (text == "hold" || text == "on" || text == "start") {
      try {
        const auto states = read_all();
        std::array<double, 4> values{};
        for (std::size_t i = 0; i < values.size(); ++i) {values[i] = states[i].angle_deg;}
        accept_target(values, 0.05);
      } catch (const std::exception & error) {
        RCLCPP_ERROR(get_logger(), "hold failed: %s", error.what());
      }
    } else if (text == "status") {
      publish_status();
    } else {
      handle_target(text);
    }
  }

  void print_torque_feedback()
  {
    if (!print_torque_feedback_) {
      return;
    }
    std::ostringstream stream;
    int feedback_abs_sum = 0;
    std::lock_guard<std::mutex> lock(state_mutex_);
    stream << "[servo-torque] mode=" << mode_ << " armed=" <<
      (armed_.load() ? "true" : "false") << " feedback_current_raw";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=" << states_[i].present_current;
      feedback_abs_sum += std::abs(states_[i].present_current);
    }
    stream << " command_current_raw";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=" << currents_[i];
    }
    stream << " feedback_abs_sum=" << feedback_abs_sum;
    std::cout << stream.str() << std::endl;
  }

  void publish_status()
  {
    if (!armed_.load()) {
      try {
        std::lock_guard<std::mutex> operation_lock(operation_mutex_);
        const auto latest_states = read_all();
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        states_ = latest_states;
      } catch (const std::exception & error) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000, "servo feedback read failed: %s", error.what());
      }
    }
    std_msgs::msg::String message;
    std::ostringstream stream;
    std::lock_guard<std::mutex> lock(state_mutex_);
    stream << std::fixed << std::setprecision(2) << "mode=" << mode_ << " port=" << port_ <<
      " armed=" << (armed_.load() ? "true" : "false");
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "_target=" << setpoints_[i].angle_deg <<
        " " << axes_[i].name << "_position=" << states_[i].angle_deg <<
        " " << axes_[i].name << "_current=" << currents_[i];
    }
    if (!last_error_.empty()) {stream << " error=" << last_error_;}
    message.data = stream.str();
    status_pub_->publish(message);
    if (print_positions_) {
      RCLCPP_INFO(
        get_logger(),
        "positions: LRoll=%.2fdeg(raw=%d) LPitch=%.2fdeg(raw=%d) "
        "RRoll=%.2fdeg(raw=%d) RPitch=%.2fdeg(raw=%d)",
        states_[0].angle_deg, states_[0].position, states_[1].angle_deg, states_[1].position,
        states_[2].angle_deg, states_[2].position, states_[3].angle_deg, states_[3].position);
    }
  }

  void start_keyboard_fifo()
  {
    fifo_path_ = "/tmp/bangboo_ear_servo_" + std::to_string(getpid()) + ".fifo";
    unlink(fifo_path_.c_str());
    if (mkfifo(fifo_path_.c_str(), 0600) != 0) {
      RCLCPP_WARN(get_logger(), "cannot create keyboard FIFO: %s", std::strerror(errno));
      return;
    }
    keyboard_thread_ = std::thread([this]() {keyboard_fifo_loop();});
    const std::string prompt =
      "echo 'Bangboo ear servo control (degrees)'; "
      "echo 'Order: left_roll left_pitch right_roll right_pitch [seconds]'; "
      "echo 'Commands: hold, on, stop, status, q'; "
      "exec 3>" + shell_quote(fifo_path_) + "; "
      "while true; do printf 'ears> '; IFS= read -r line || break; "
      "case \"$line\" in q|quit|exit) break;; *) printf '%s\\n' \"$line\" >&3;; esac; done";
    const std::string shell = "bash -lc " + shell_quote(prompt);
    const std::array<std::pair<std::string, std::string>, 4> terminals = {
      std::make_pair("gnome-terminal", "gnome-terminal -- " + shell + " >/dev/null 2>&1 &"),
      std::make_pair("konsole", "konsole -e " + shell + " >/dev/null 2>&1 &"),
      std::make_pair("xfce4-terminal", "xfce4-terminal -e \"" + shell + "\" >/dev/null 2>&1 &"),
      std::make_pair("xterm", "xterm -e " + shell + " >/dev/null 2>&1 &")};
    for (const auto & [executable, launch] : terminals) {
      if (std::system(("command -v " + executable + " >/dev/null 2>&1").c_str()) == 0 &&
        std::system(launch.c_str()) == 0)
      {
        return;
      }
    }
    RCLCPP_WARN(get_logger(), "no terminal found; keyboard FIFO: %s", fifo_path_.c_str());
  }

  void keyboard_fifo_loop()
  {
    while (running_.load()) {
      std::ifstream input(fifo_path_);
      std::string line;
      while (running_.load() && std::getline(input, line)) {
        if (!line.empty()) {handle_command(line);}
      }
    }
  }

  void unblock_keyboard_fifo()
  {
    if (fifo_path_.empty()) {return;}
    const int descriptor = ::open(fifo_path_.c_str(), O_WRONLY | O_NONBLOCK);
    if (descriptor >= 0) {
      const char newline = '\n';
      ::write(descriptor, &newline, 1);
      ::close(descriptor);
    }
  }

  std::array<AxisConfig, 4> axes_;
  std::string port_;
  int baud_rate_{1000000};
  int serial_timeout_ms_{50};
  double control_rate_hz_{50.0};
  double transition_seconds_{1.0};
  double max_setpoint_velocity_deg_s_{120.0};
  double max_setpoint_acceleration_deg_s2_{600.0};
  double limit_margin_deg_{3.0};
  int position_slack_{0};
  bool enable_position_limit_protection_{true};
  bool print_positions_{true};
  bool print_torque_feedback_{true};
  int torque_report_period_ms_{1000};
  bool restore_position_mode_{true};
  int max_current_raw_{150};
  int startup_home_max_current_raw_{30};
  double command_timeout_seconds_{1.5};
  bool open_control_terminal_{true};
  std::string target_topic_;
  std::string command_topic_;
  std::string status_topic_;
  int status_period_ms_{200};
  bool startup_home_on_start_{false};
  double startup_home_duration_seconds_{1.0};
  double startup_home_timeout_seconds_{5.0};
  std::atomic<bool> startup_homing_{false};
  std::chrono::steady_clock::time_point startup_home_until_{std::chrono::steady_clock::now()};
  std::array<double, 4> startup_neutral_targets_{};
  std::unique_ptr<HlsSerialBus> bus_;
  std::atomic<bool> running_{true};
  std::atomic<bool> armed_{false};
  std::thread control_thread_;
  std::thread keyboard_thread_;
  std::string fifo_path_;
  std::mutex operation_mutex_;
  std::mutex state_mutex_;
  std::string mode_{"IDLE"};
  std::string last_error_;
  std::array<ServoState, 4> states_{};
  std::array<Setpoint, 4> setpoints_{};
  std::array<Setpoint, 4> trajectory_start_{};
  std::array<Setpoint, 4> trajectory_goal_{};
  std::chrono::steady_clock::time_point trajectory_started_at_{std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point last_setpoint_update_at_{
    std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point last_target_at_{std::chrono::steady_clock::now()};
  double trajectory_duration_{1.0};
  std::array<int, 4> currents_{};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr target_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr command_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  rclcpp::TimerBase::SharedPtr torque_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::EarServoControlNode>());
  } catch (const std::exception & error) {
    std::cerr << "ear_servo_control_node failed: " << error.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
