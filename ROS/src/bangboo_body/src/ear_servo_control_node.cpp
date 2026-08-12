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
#include <tuple>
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
constexpr uint8_t kSyncRead = 0x82;
constexpr uint8_t kSyncWrite = 0x83;
constexpr uint8_t kBroadcastId = 0xFE;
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
  bool enabled{true};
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

struct TargetCommand
{
  std::array<double, 4> positions{};
  std::array<double, 4> velocities{};
  std::array<double, 4> accelerations{};
  std::array<double, 4> raw_positions{};
  double duration{0.05};
  bool streaming{false};
  uint64_t sequence{0};
  uint64_t source_timestamp_ns{0};
  std::string action{"NONE"};
  std::string phase{"none"};
  int frame{0};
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

  std::vector<std::vector<uint8_t>> sync_read_register(
    const std::vector<int> & ids, uint8_t address, uint8_t length)
  {
    if (ids.empty()) {
      return {};
    }
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (fd_ < 0) {
      throw std::runtime_error("servo serial port is closed");
    }
    std::vector<uint8_t> parameters{address, length};
    for (const int id : ids) {
      if (id < 0 || id >= kBroadcastId) {
        throw std::runtime_error("invalid servo ID in sync read");
      }
      parameters.push_back(static_cast<uint8_t>(id));
    }
    send_packet(kBroadcastId, kSyncRead, parameters);
    try {
      return receive_sync_packets(ids, address, length);
    } catch (...) {
      recover_input();
      throw;
    }
  }

  void sync_write_words(
    uint8_t address, const std::vector<std::pair<int, uint16_t>> & values)
  {
    if (values.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (fd_ < 0) {
      throw std::runtime_error("servo serial port is closed");
    }
    std::vector<uint8_t> parameters{address, 2};
    for (const auto & [id, value] : values) {
      if (id < 0 || id >= kBroadcastId) {
        throw std::runtime_error("invalid servo ID in sync write");
      }
      parameters.push_back(static_cast<uint8_t>(id));
      parameters.push_back(static_cast<uint8_t>(value & 0xFFU));
      parameters.push_back(static_cast<uint8_t>((value >> 8) & 0xFFU));
    }
    // Broadcast SYNC WRITE intentionally has no status response.
    send_packet(kBroadcastId, kSyncWrite, parameters);
  }

private:
  static std::string hex_bytes(const std::vector<uint8_t> & bytes)
  {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      if (i != 0) {
        stream << ' ';
      }
      stream << std::setw(2) << static_cast<unsigned int>(bytes[i]);
    }
    return stream.str();
  }

  static const char * instruction_name(uint8_t instruction)
  {
    if (instruction == kRead) {
      return "READ";
    }
    if (instruction == kWrite) {
      return "WRITE";
    }
    return "UNKNOWN";
  }

  [[noreturn]] void throw_system_error(const std::string & operation)
  {
    const auto message = operation + " failed: " + std::strerror(errno);
    close_port();
    throw std::runtime_error(message);
  }

  void send_packet(
    uint8_t id, uint8_t instruction, const std::vector<uint8_t> & parameters)
  {
    std::vector<uint8_t> packet(parameters.size() + 6, 0);
    packet[0] = 0xFF;
    packet[1] = 0xFF;
    packet[2] = id;
    packet[3] = static_cast<uint8_t>(parameters.size() + 2);
    packet[4] = instruction;
    std::copy(parameters.begin(), parameters.end(), packet.begin() + 5);
    unsigned int checksum = 0;
    for (std::size_t i = 2; i + 1 < packet.size(); ++i) {
      checksum += packet[i];
    }
    packet.back() = static_cast<uint8_t>(~checksum & 0xFFU);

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
  }

  std::vector<std::vector<uint8_t>> receive_sync_packets(
    const std::vector<int> & ids, uint8_t address, uint8_t parameter_count)
  {
    std::vector<std::vector<uint8_t>> results(ids.size());
    std::vector<bool> received(ids.size(), false);
    std::size_t received_count = 0;
    std::size_t discarded_frames = 0;
    std::vector<uint8_t> last_bad_frame;
    const auto deadline = std::chrono::steady_clock::now() +
      std::chrono::milliseconds(timeout_ms_);
    while (std::chrono::steady_clock::now() < deadline && received_count < ids.size()) {
      while (received_count < ids.size()) {
        while (rx_buffer_.size() >= 2 &&
          !(rx_buffer_[0] == 0xFF && rx_buffer_[1] == 0xFF))
        {
          rx_buffer_.erase(rx_buffer_.begin());
        }
        if (rx_buffer_.size() < 4) {
          break;
        }
        const std::size_t packet_size = static_cast<std::size_t>(rx_buffer_[3]) + 4;
        const std::size_t expected_size = static_cast<std::size_t>(parameter_count) + 6;
        if (packet_size != expected_size) {
          ++discarded_frames;
          rx_buffer_.erase(rx_buffer_.begin());
          continue;
        }
        if (rx_buffer_.size() < packet_size) {
          break;
        }
        std::vector<uint8_t> response(
          rx_buffer_.begin(), rx_buffer_.begin() + packet_size);
        unsigned int checksum = 0;
        for (std::size_t i = 2; i + 1 < response.size(); ++i) {
          checksum += response[i];
        }
        if (response.back() != static_cast<uint8_t>(~checksum & 0xFFU)) {
          ++discarded_frames;
          last_bad_frame = response;
          // Drop only one byte. A valid header may already exist inside the
          // damaged candidate, so scan again instead of discarding the frame.
          rx_buffer_.erase(rx_buffer_.begin());
          continue;
        }
        rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + packet_size);
        const auto id_it = std::find(ids.begin(), ids.end(), static_cast<int>(response[2]));
        if (id_it == ids.end()) {
          ++discarded_frames;
          continue;
        }
        const auto result_index = static_cast<std::size_t>(std::distance(ids.begin(), id_it));
        if (received[result_index]) {
          ++discarded_frames;
          continue;
        }
        if (response[4] != 0) {
          std::ostringstream message;
          message << "ID" << static_cast<unsigned int>(response[2]) <<
            " sync read status error=0x" << std::hex <<
            static_cast<unsigned int>(response[4]) << " address=0x" <<
            static_cast<unsigned int>(address);
          throw std::runtime_error(message.str());
        }
        results[result_index] = {
          response.begin() + 5, response.end() - 1};
        received[result_index] = true;
        ++received_count;
      }
      if (received_count == ids.size()) {
        return results;
      }

      pollfd descriptor{fd_, POLLIN, 0};
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now()).count();
      const auto ready = poll(
        &descriptor, 1, static_cast<int>(std::max<int64_t>(1, remaining)));
      if (ready < 0 && errno != EINTR) {
        throw std::runtime_error("serial poll failed: " + std::string(std::strerror(errno)));
      }
      if (ready <= 0) {
        continue;
      }
      std::array<uint8_t, 256> chunk{};
      const auto count = ::read(fd_, chunk.data(), chunk.size());
      if (count > 0) {
        rx_buffer_.insert(rx_buffer_.end(), chunk.begin(), chunk.begin() + count);
      }
    }
    std::ostringstream message;
    message << "sync servo response timeout on " << port_ << " address=0x" << std::hex <<
      static_cast<unsigned int>(address) << " received=" << std::dec << received_count <<
      "/" << ids.size() << " missing_ids=";
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (!received[i]) {
        message << ids[i] << ",";
      }
    }
    message << " discarded_frames=" << discarded_frames;
    if (!last_bad_frame.empty()) {
      message << " last_bad_frame=[" << hex_bytes(last_bad_frame) << "]";
    }
    throw std::runtime_error(message.str());
  }

  void recover_input()
  {
    rx_buffer_.clear();
    tcflush(fd_, TCIFLUSH);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
    std::array<uint8_t, 256> discarded{};
    while (std::chrono::steady_clock::now() < deadline) {
      pollfd descriptor{fd_, POLLIN, 0};
      const int ready = poll(&descriptor, 1, 2);
      if (ready <= 0) {
        break;
      }
      while (::read(fd_, discarded.data(), discarded.size()) > 0) {}
    }
    tcflush(fd_, TCIFLUSH);
  }

  std::vector<uint8_t> transact(
    int id, uint8_t instruction, const std::vector<uint8_t> & parameters,
    std::size_t expected_parameters)
  {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (fd_ < 0) {
      throw std::runtime_error("servo serial port is closed");
    }
    send_packet(static_cast<uint8_t>(id), instruction, parameters);
    std::vector<uint8_t> response;
    try {
      response = receive_packet(expected_parameters + 6);
    } catch (const std::exception & error) {
      std::ostringstream stream;
      stream << "ID" << id << " servo transaction failed instruction=" <<
        instruction_name(instruction) << " address=0x" << std::hex << std::setw(2) <<
        std::setfill('0') << static_cast<unsigned int>(parameters.empty() ? 0 : parameters[0]) <<
        ": " << error.what();
      throw std::runtime_error(stream.str());
    }
    if (response[2] != static_cast<uint8_t>(id)) {
      std::ostringstream stream;
      stream << "servo response ID mismatch: requested_id=" << id <<
        " received_id=" << static_cast<unsigned int>(response[2]) <<
        " instruction=" << instruction_name(instruction) << "(0x" <<
        std::hex << std::setw(2) << std::setfill('0') <<
        static_cast<unsigned int>(instruction) << ") address=0x" <<
        std::setw(2) << static_cast<unsigned int>(parameters.empty() ? 0 : parameters[0]) <<
        " request_params=[" << hex_bytes(parameters) << "] response=[" <<
        hex_bytes(response) << "]";
      throw std::runtime_error(stream.str());
    }
    if (response[4] != 0) {
      std::ostringstream stream;
      stream << "ID" << id << " servo status error=0x" << std::hex <<
        std::setw(2) << std::setfill('0') << static_cast<unsigned int>(response[4]) <<
        " instruction=" << instruction_name(instruction) << "(0x" << std::setw(2) <<
        static_cast<unsigned int>(instruction) << ") address=0x" << std::setw(2) <<
        static_cast<unsigned int>(parameters.empty() ? 0 : parameters[0]) <<
        " request_params=[" << hex_bytes(parameters) << "] response=[" <<
        hex_bytes(response) << "]";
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
  std::vector<uint8_t> rx_buffer_;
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
    serial_timeout_ms_ = declare_parameter<int>("serial_timeout_ms", 15);
    serial_loss_disable_seconds_ = std::max(
      0.1, declare_parameter<double>("serial_loss_disable_seconds", 5.0));
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 50.0);
    transition_seconds_ = declare_parameter<double>("transition_seconds", 0.05);
    agent_target_amplitude_scale_ = std::clamp(declare_parameter<double>(
      "agent_target_amplitude_scale", 1.0), 0.1, 2.0);
    max_setpoint_velocity_deg_s_ = std::max(1.0,
      declare_parameter<double>("max_setpoint_velocity_deg_s", 120.0));
    max_setpoint_acceleration_deg_s2_ = std::max(1.0,
      declare_parameter<double>("max_setpoint_acceleration_deg_s2", 600.0));
    stream_correction_tau_seconds_ = std::max(
      0.005, declare_parameter<double>("stream_correction_tau_seconds", 0.05));
    limit_margin_deg_ = declare_parameter<double>("limit_margin_deg", 3.0);
    position_slack_ = declare_parameter<int>("position_slack", 0);
    enable_position_limit_protection_ = declare_parameter<bool>(
      "enable_position_limit_protection", true);
    print_positions_ = declare_parameter<bool>("print_positions", true);
    print_torque_feedback_ = declare_parameter<bool>("print_torque_feedback", true);
    torque_report_period_ms_ = declare_parameter<int>("torque_report_period_ms", 1000);
    torque_report_period_ms_ = std::max(100, torque_report_period_ms_);
    target_log_period_ms_ = declare_parameter<int>("target_log_period_ms", 500);
    target_log_period_ms_ = std::max(100, target_log_period_ms_);
    restore_position_mode_ = declare_parameter<bool>("restore_position_mode", true);
    max_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("max_current_raw", 900), 1, 2047));
    enable_overcurrent_protection_ = declare_parameter<bool>(
      "enable_overcurrent_protection", true);
    overcurrent_threshold_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("overcurrent_threshold_raw", 350), 1, 2047));
    overcurrent_duration_seconds_ = std::max(
      0.1, declare_parameter<double>("overcurrent_duration_seconds", 1.0));
    overcurrent_limit_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("overcurrent_limit_raw", 350), 1, max_current_raw_));
    startup_home_max_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("startup_home_max_current_raw", 900), 1,
      max_current_raw_));
    startup_home_retry_max_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("startup_home_retry_max_current_raw", 900), 1,
      startup_home_max_current_raw_));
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
    startup_home_position_tolerance_deg_ = std::max(0.1,
      declare_parameter<double>("startup_home_position_tolerance_deg", 2.0));
    startup_home_speed_tolerance_deg_s_ = std::max(0.1,
      declare_parameter<double>("startup_home_speed_tolerance_deg_s", 10.0));
    startup_sync_required_ = declare_parameter<bool>("startup_sync_required", true);
    startup_home_complete_.store(!startup_sync_required_);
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
      start_startup_home(startup_home_duration_seconds_);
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
    axis.enabled = declare_parameter<bool>(prefix + "enabled", true);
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
          name.find("1a86") != std::string::npos ||
          name.find("feetech") != std::string::npos ||
          name.find("ftdi_ft232r_usb_uart") != std::string::npos)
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

  ServoState decode_servo_state(
    const AxisConfig & axis, const std::vector<uint8_t> & position_speed,
    const std::vector<uint8_t> & current_bytes) const
  {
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
    std::vector<std::size_t> enabled_indices;
    std::vector<int> enabled_ids;
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (axes_[i].enabled) {
        enabled_indices.push_back(i);
        enabled_ids.push_back(axes_[i].servo_id);
      }
    }
    if (enabled_ids.empty()) {
      return states;
    }

    const auto position_speed = bus_->sync_read_register(
      enabled_ids, kPresentPositionAddress, 4);
    const auto currents = bus_->sync_read_register(enabled_ids, kPresentCurrentAddress, 2);
    for (std::size_t response_index = 0; response_index < enabled_indices.size();
      ++response_index)
    {
      const auto axis_index = enabled_indices[response_index];
      states[axis_index] = decode_servo_state(
        axes_[axis_index], position_speed[response_index], currents[response_index]);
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
      if (!axis.enabled) {
        continue;
      }
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 0);
      bus_->write_byte(axis.servo_id, kModeAddress, kCurrentMode);
      bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(0));
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 1);
    }
    overcurrent_condition_active_.fill(false);
    current_limit_active_.fill(false);
    serial_recovery_hold_active_.store(false);
    serial_hold_resume_startup_home_.store(false);
    armed_.store(true);
    std::lock_guard<std::mutex> lock(state_mutex_);
    current_limit_active_status_.fill(false);
    mode_ = "TRACKING";
  }

  void safe_stop()
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    armed_.store(false);
    startup_homing_.store(false);
    serial_recovery_hold_active_.store(false);
    serial_hold_resume_startup_home_.store(false);
    overcurrent_condition_active_.fill(false);
    current_limit_active_.fill(false);
    if (!bus_) {
      return;
    }
    for (const auto & axis : axes_) {
      if (!axis.enabled) {
        continue;
      }
      try {
        bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(0));
      } catch (...) {}
    }
    for (const auto & axis : axes_) {
      if (!axis.enabled) {
        continue;
      }
      try {
        bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 0);
        if (restore_position_mode_) {
          bus_->write_byte(axis.servo_id, kModeAddress, kPositionMode);
        }
      } catch (...) {}
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    current_limit_active_status_.fill(false);
    if (mode_ != "ERROR") {mode_ = "IDLE";}
  }

  void latch_fault(const std::string & message)
  {
    fault_latched_.store(true);
    startup_homing_.store(false);
    safe_stop();
    std::lock_guard<std::mutex> lock(state_mutex_);
    last_error_ = message;
    mode_ = "ERROR";
  }

  void start_startup_home(double duration, bool is_retry = false)
  {
    if (fault_latched_.load()) {
      throw std::runtime_error("ear fault is latched; send reset before startup_home");
    }
    duration = std::max(0.05, duration);
    live_agent_target_received_.store(false);
    if (!is_retry) {
      startup_home_retry_count_.store(0);
      startup_home_retry_active_.store(false);
    }
    RCLCPP_WARN(
      get_logger(),
      "synchronized startup homing armed: LRoll=%.2f LPitch=%.2f RRoll=%.2f "
      "RPitch=%.2f duration=%.2f",
      startup_neutral_targets_[0], startup_neutral_targets_[1],
      startup_neutral_targets_[2], startup_neutral_targets_[3], duration);
    startup_home_complete_.store(false);
    startup_homing_.store(true);
    const auto now = std::chrono::steady_clock::now();
    startup_home_complete_at_ = now +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(duration));
    startup_home_until_ = now +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(startup_home_timeout_seconds_, duration + 1.0)));
    try {
      accept_target(startup_neutral_targets_, duration);
    } catch (const std::exception & error) {
      latch_fault(error.what());
      throw;
    }
  }

  std::array<Setpoint, 4> sample_setpoints(std::chrono::steady_clock::time_point now)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const double duration = std::max(0.05, trajectory_duration_);
    if (startup_homing_.load()) {
      const double elapsed = std::chrono::duration<double>(
        now - trajectory_started_at_).count();
      const double u = clamp(elapsed / duration, 0.0, 1.0);
      const double u2 = u * u;
      const double u3 = u2 * u;
      const double blend = u3 * (10.0 + u * (-15.0 + 6.0 * u));
      const double blend_velocity =
        (30.0 * u2 - 60.0 * u3 + 30.0 * u3 * u) / duration;
      const double blend_acceleration =
        (60.0 * u - 180.0 * u2 + 120.0 * u3) / (duration * duration);
      std::array<Setpoint, 4> output{};
      for (std::size_t i = 0; i < output.size(); ++i) {
        const double distance =
          trajectory_goal_[i].angle_deg - trajectory_start_[i].angle_deg;
        output[i] = {
          trajectory_start_[i].angle_deg + blend * distance,
          blend_velocity * distance,
          blend_acceleration * distance};
      }
      return output;
    }
    const double dt = clamp(
      std::chrono::duration<double>(now - last_setpoint_update_at_).count(), 0.0, 0.1);
    last_setpoint_update_at_ = now;
    std::array<Setpoint, 4> output{};
    for (std::size_t i = 0; i < output.size(); ++i) {
      const double error = trajectory_goal_[i].angle_deg - setpoints_[i].angle_deg;
      const double desired_velocity = clamp(
        streaming_target_active_ ?
        trajectory_goal_[i].speed_deg_s + error / stream_correction_tau_seconds_ :
        error / duration,
        -max_setpoint_velocity_deg_s_, max_setpoint_velocity_deg_s_);
      const double maximum_velocity_change = max_setpoint_acceleration_deg_s2_ * dt;
      const double velocity_change = clamp(
        desired_velocity - setpoints_[i].speed_deg_s,
        -maximum_velocity_change, maximum_velocity_change);
      double velocity = setpoints_[i].speed_deg_s + velocity_change;
      double position = setpoints_[i].angle_deg + velocity * dt;
      if (!streaming_target_active_ &&
        ((error > 0.0 && position >= trajectory_goal_[i].angle_deg) ||
        (error < 0.0 && position <= trajectory_goal_[i].angle_deg) ||
        std::abs(error) < 1e-6))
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

  void update_overcurrent_protection(
    const std::array<ServoState, 4> & states,
    std::chrono::steady_clock::time_point now)
  {
    if (!enable_overcurrent_protection_) {
      overcurrent_condition_active_.fill(false);
      current_limit_active_.fill(false);
      return;
    }
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled) {
        overcurrent_condition_active_[i] = false;
        current_limit_active_[i] = false;
        continue;
      }
      if (current_limit_active_[i]) {
        continue;
      }
      const bool overcurrent =
        std::abs(states[i].present_current) > overcurrent_threshold_raw_;
      if (!overcurrent) {
        overcurrent_condition_active_[i] = false;
        continue;
      }
      if (!overcurrent_condition_active_[i]) {
        overcurrent_condition_active_[i] = true;
        overcurrent_condition_since_[i] = now;
        continue;
      }
      const double overcurrent_seconds = std::chrono::duration<double>(
        now - overcurrent_condition_since_[i]).count();
      if (overcurrent_seconds >= overcurrent_duration_seconds_) {
        current_limit_active_[i] = true;
        overcurrent_condition_active_[i] = false;
        RCLCPP_WARN(
          get_logger(),
          "sustained overcurrent protection activated: axis=%s feedback_current=%dmA "
          "duration=%.2fs command_current_limit=%dmA; torque remains enabled",
          axes_[i].name.c_str(), states[i].present_current, overcurrent_seconds,
          overcurrent_limit_raw_);
      }
    }
  }

  bool control_step()
  {
    std::lock_guard<std::mutex> operation_lock(operation_mutex_);
    if (!armed_.load()) {return false;}
    const auto states = read_all();
    const auto now = std::chrono::steady_clock::now();
    const auto setpoints = sample_setpoints(now);
    update_overcurrent_protection(states, now);
    std::array<int, 4> currents{};
    std::vector<std::pair<int, uint16_t>> goal_currents;
    goal_currents.reserve(axes_.size());
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      const auto & axis = axes_[i];
      if (!axis.enabled) {
        continue;
      }
      const double effort = axis.kp * (setpoints[i].angle_deg - states[i].angle_deg) +
        axis.kd * (setpoints[i].speed_deg_s - states[i].speed_deg_s);
      int current = static_cast<int>(std::lround(effort * axis.current_sign));
      if (enable_position_limit_protection_) {
        current = apply_margin(axis, states[i], current);
      }
      int current_limit = startup_homing_.load() ?
        (startup_home_retry_active_.load() ? startup_home_retry_max_current_raw_ :
        startup_home_max_current_raw_) : max_current_raw_;
      if (current_limit_active_[i]) {
        current_limit = std::min(current_limit, overcurrent_limit_raw_);
      }
      current = std::clamp(current, -current_limit, current_limit);
      goal_currents.emplace_back(axis.servo_id, encode_signed_15(current));
      currents[i] = current;
    }
    bus_->sync_write_words(kGoalCurrentAddress, goal_currents);
    std::lock_guard<std::mutex> lock(state_mutex_);
    states_ = states;
    setpoints_ = setpoints;
    currents_ = currents;
    current_limit_active_status_ = current_limit_active_;
    return true;
  }

  bool startup_home_settled()
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled) {
        continue;
      }
      if (std::abs(states_[i].angle_deg - startup_neutral_targets_[i]) >
        startup_home_position_tolerance_deg_ ||
        std::abs(states_[i].speed_deg_s) > startup_home_speed_tolerance_deg_s_)
      {
        return false;
      }
    }
    return true;
  }

  void log_startup_home_diagnostics(const char * reason)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled) {
        continue;
      }
      const double error_deg = startup_neutral_targets_[i] - states_[i].angle_deg;
      RCLCPP_ERROR(
        get_logger(),
        "startup_home %s: axis=%s target=%.2fdeg position=%.2fdeg error=%.2fdeg "
        "speed=%.2fdeg/s command_current_raw=%d feedback_current_raw=%d",
        reason, axes_[i].name.c_str(), startup_neutral_targets_[i], states_[i].angle_deg,
        error_deg, states_[i].speed_deg_s, currents_[i], states_[i].present_current);
    }
  }

  void enter_serial_recovery_hold(
    const std::string & message, std::chrono::steady_clock::time_point now)
  {
    bool expected = false;
    if (!serial_recovery_hold_active_.compare_exchange_strong(expected, true)) {
      return;
    }

    serial_hold_resume_startup_home_.store(startup_homing_.exchange(false));
    overcurrent_condition_active_.fill(false);
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      const Setpoint hold{
        clamp(states_[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg), 0.0, 0.0};
      setpoints_[i] = hold;
      trajectory_start_[i] = hold;
      trajectory_goal_[i] = hold;
    }
    trajectory_started_at_ = now;
    last_setpoint_update_at_ = now;
    trajectory_duration_ = transition_seconds_;
    streaming_target_active_ = false;
    stream_timeout_decelerating_ = false;
    last_error_ = message;
    mode_ = "SERIAL_HOLD";
  }

  void finish_serial_recovery_hold(int failed_cycles, double outage_seconds)
  {
    const auto now = std::chrono::steady_clock::now();
    const bool resume_startup_home = serial_hold_resume_startup_home_.exchange(false);
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      last_setpoint_update_at_ = now;
      last_target_at_ = now;
      last_error_.clear();
      mode_ = "TRACKING";
    }
    overcurrent_condition_active_.fill(false);
    serial_recovery_hold_active_.store(false);
    RCLCPP_WARN(
      get_logger(),
      "servo serial communication recovered after %.3fs and %d failed cycle(s); "
      "holding the last reliable position until a fresh target arrives",
      outage_seconds, failed_cycles);
    if (resume_startup_home) {
      RCLCPP_WARN(
        get_logger(), "serial recovery interrupted startup_home; restarting homing from hold");
      start_startup_home(
        startup_home_duration_seconds_, startup_home_retry_active_.load());
    }
  }

  void control_loop()
  {
    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, control_rate_hz_));
    auto next = std::chrono::steady_clock::now();
    int consecutive_serial_failures = 0;
    auto first_serial_failure_at = std::chrono::steady_clock::now();
    while (running_.load()) {
      if (consecutive_serial_failures > 0 && !serial_recovery_hold_active_.load()) {
        consecutive_serial_failures = 0;
      }
      bool serial_exchange_succeeded = false;
      try {
        if (armed_.load()) {
          const double command_age = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - last_target_at_).count();
          const auto now = std::chrono::steady_clock::now();
          const bool stream_expired = !startup_homing_.load() &&
            live_agent_target_received_.load() && command_age > command_timeout_seconds_;
          if (serial_recovery_hold_active_.load()) {
            // Ignore command and homing watchdogs while the bus is unavailable.
            // The frozen setpoints are based on the last complete feedback cycle.
            serial_exchange_succeeded = control_step();
          } else if (startup_homing_.load()) {
            if (now >= startup_home_until_) {
              log_startup_home_diagnostics("timeout");
              if (startup_home_retry_count_.load() == 0) {
                safe_stop();
                startup_home_retry_count_.store(1);
                startup_home_retry_active_.store(true);
                RCLCPP_WARN(
                  get_logger(),
                  "startup_home timed out; servos stopped, retrying once with current limit=%d",
                  startup_home_retry_max_current_raw_);
                start_startup_home(startup_home_duration_seconds_, true);
                continue;
              }
              throw std::runtime_error(
                      "synchronized startup homing safety timeout after automatic retry");
            }
            serial_exchange_succeeded = control_step();
            if (now >= startup_home_complete_at_ && startup_home_settled()) {
              startup_homing_.store(false);
              startup_home_complete_.store(true);
              startup_home_retry_active_.store(false);
              last_target_at_ = now;
              RCLCPP_WARN(get_logger(),
                "synchronized ear neutral settled; hold neutral until first Agent target");
            }
          } else if (stream_expired) {
            if (!stream_timeout_decelerating_) {
              {
                std::lock_guard<std::mutex> lock(state_mutex_);
                for (std::size_t i = 0; i < axes_.size(); ++i) {
                  trajectory_goal_[i].angle_deg = setpoints_[i].angle_deg;
                  trajectory_goal_[i].speed_deg_s = 0.0;
                }
                streaming_target_active_ = true;
              }
              stream_timeout_decelerating_ = true;
              stream_timeout_started_at_ = now;
              RCLCPP_ERROR(
                get_logger(),
                "ear target watchdog expired after %.3fs; decelerating before torque release",
                command_age);
            }
            serial_exchange_succeeded = control_step();
            if (std::chrono::duration<double>(now - stream_timeout_started_at_).count() >= 0.5) {
              RCLCPP_ERROR(get_logger(), "ear target stream remained stale; disabling all servos");
              safe_stop();
            }
          } else {
            stream_timeout_decelerating_ = false;
            serial_exchange_succeeded = control_step();
          }
        }
        if (serial_exchange_succeeded && consecutive_serial_failures > 0) {
          const double outage_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - first_serial_failure_at).count();
          const int failed_cycles = consecutive_serial_failures;
          consecutive_serial_failures = 0;
          finish_serial_recovery_hold(failed_cycles, outage_seconds);
        }
      } catch (const std::exception & error) {
        const std::string message = error.what();
        const bool transient_serial_error =
          message.find("servo response timeout") != std::string::npos ||
          message.find("servo response ID mismatch") != std::string::npos ||
          message.find("servo response checksum mismatch") != std::string::npos ||
          message.find("servo response length mismatch") != std::string::npos;
        if (transient_serial_error && armed_.load()) {
          const auto failed_at = std::chrono::steady_clock::now();
          if (consecutive_serial_failures == 0) {
            first_serial_failure_at = failed_at;
            enter_serial_recovery_hold(message, failed_at);
          }
          ++consecutive_serial_failures;
          const double failure_age = std::chrono::duration<double>(
            failed_at - first_serial_failure_at).count();
          if (failure_age < serial_loss_disable_seconds_) {
            if (consecutive_serial_failures == 1) {
              RCLCPP_WARN(
                get_logger(),
                "servo communication lost; freeze at the last reliable position and wait "
                "up to %.3fs for recovery: %s",
                serial_loss_disable_seconds_, message.c_str());
            } else {
              RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 1000,
                "waiting for servo communication recovery: failures=%d age=%.3fs/%.3fs "
                "last_error=%s",
                consecutive_serial_failures, failure_age, serial_loss_disable_seconds_,
                message.c_str());
            }
          } else {
            std::ostringstream fault;
            fault << std::fixed << std::setprecision(3) <<
              "servo communication absent for " << failure_age << "s (" <<
              consecutive_serial_failures << " failed cycles); serial-loss protection disabled " <<
              "all servos; last_error=" << message;
            RCLCPP_ERROR(
              get_logger(),
              "servo communication remained unavailable for %.3fs; disabling all servos",
              failure_age);
            latch_fault(fault.str());
          }
        } else {
          RCLCPP_ERROR(get_logger(), "servo control stopped: %s", message.c_str());
          latch_fault(message);
        }
      }
      next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      std::this_thread::sleep_until(next);
      if (std::chrono::steady_clock::now() > next + period) {
        next = std::chrono::steady_clock::now();
      }
    }
  }

  TargetCommand parse_target(const std::string & text) const
  {
    std::string normalized = text;
    std::replace(normalized.begin(), normalized.end(), ',', ' ');
    std::istringstream stream(normalized);
    TargetCommand command;
    command.duration = transition_seconds_;
    std::string first;
    stream >> first;
    if (first == "stream") {
      command.streaming = true;
      if (!(stream >> command.sequence >> command.source_timestamp_ns >>
        command.action >> command.phase >> command.frame))
      {
        throw std::runtime_error(
                "expected: stream sequence timestamp action phase frame q1 q2 q3 q4 v1 v2 v3 v4");
      }
      for (double & value : command.positions) {
        if (!(stream >> value)) {
          throw std::runtime_error("stream target is missing a position");
        }
      }
      for (double & value : command.velocities) {
        if (!(stream >> value)) {
          throw std::runtime_error("stream target is missing a velocity");
        }
      }
      std::vector<double> optional_values;
      double optional_value = 0.0;
      while (stream >> optional_value) {
        optional_values.push_back(optional_value);
      }
      if (!stream.eof() || (optional_values.size() != 0 && optional_values.size() != 4 &&
        optional_values.size() != 8))
      {
        throw std::runtime_error(
                "stream target optional fields must be four accelerations and four raw positions");
      }
      if (optional_values.size() >= 4) {
        std::copy_n(optional_values.begin(), 4, command.accelerations.begin());
      }
      if (optional_values.size() == 8) {
        std::copy_n(optional_values.begin() + 4, 4, command.raw_positions.begin());
      } else {
        command.raw_positions = command.positions;
      }
      const auto all_finite = [](const std::array<double, 4> & values) {
          return std::all_of(values.begin(), values.end(), [](double value) {
                     return std::isfinite(value);
            });
        };
      if (!all_finite(command.positions) || !all_finite(command.velocities) ||
        !all_finite(command.accelerations) || !all_finite(command.raw_positions))
      {
        throw std::runtime_error("stream target contains a non-finite value");
      }
      command.duration = 1.0 / std::max(1.0, control_rate_hz_);
      return command;
    }
    if (first == "target" || first == "servo_target") {
      stream >> first;
    }
    try {command.positions[0] = std::stod(first);} catch (...) {
      throw std::runtime_error("expected: left_roll left_pitch right_roll right_pitch [seconds]");
    }
    if (!(stream >> command.positions[1] >> command.positions[2] >> command.positions[3])) {
      throw std::runtime_error("expected: left_roll left_pitch right_roll right_pitch [seconds]");
    }
    stream >> command.duration;
    command.duration = std::max(0.02, command.duration);
    return command;
  }

  std::array<double, 4> scale_and_limit_agent_target(
    const std::array<double, 4> & values) const
  {
    std::array<double, 4> result{};
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      const auto & axis = axes_[i];
      const double safe_min = axis.min_deg + limit_margin_deg_;
      const double safe_max = axis.max_deg - limit_margin_deg_;
      const double scaled = startup_neutral_targets_[i] +
        agent_target_amplitude_scale_ * (values[i] - startup_neutral_targets_[i]);
      result[i] = clamp(scaled, safe_min, safe_max);
    }
    return result;
  }

  void accept_target(
    const std::array<double, 4> & values, double duration,
    const std::array<double, 4> & velocities = {}, bool streaming = false)
  {
    if (fault_latched_.load()) {
      throw std::runtime_error("ear fault is latched; send reset before enabling torque");
    }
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
        if (needs_arm) {
          setpoints_[i] = {
            clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg),
            0.0,
            0.0};
        }
        if (!streaming || needs_arm || startup_homing_.load()) {
          trajectory_start_[i] = setpoints_[i];
        }
        trajectory_goal_[i].angle_deg =
          clamp(values[i], axes_[i].min_deg, axes_[i].max_deg);
        trajectory_goal_[i].speed_deg_s = streaming ? clamp(
          velocities[i], -max_setpoint_velocity_deg_s_, max_setpoint_velocity_deg_s_) : 0.0;
      }
      const auto accepted_at = std::chrono::steady_clock::now();
      if (!streaming || needs_arm || startup_homing_.load()) {
        trajectory_started_at_ = accepted_at;
      }
      last_target_at_ = accepted_at;
      if (needs_arm) {
        last_setpoint_update_at_ = accepted_at;
      }
      trajectory_duration_ = duration;
      streaming_target_active_ = streaming;
      stream_timeout_decelerating_ = false;
      last_error_.clear();
    }
    if (needs_arm) {
      arm();
    }
  }

  void handle_target(const std::string & text)
  {
    if (fault_latched_.load()) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore Agent ear target while fault is latched; send reset after inspection");
      return;
    }
    if (serial_recovery_hold_active_.load()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore Agent ear targets while serial recovery hold is active");
      return;
    }
    if (startup_sync_required_ && !startup_home_complete_.load()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore Agent ear targets until synchronized startup_home completes");
      return;
    }
    if (startup_homing_.load()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore Agent ear targets until startup homing safety window ends");
      return;
    }
    TargetCommand command;
    try {
      command = parse_target(text);
    } catch (const std::exception & error) {
      RCLCPP_WARN(get_logger(), "target rejected: %s", error.what());
      return;
    }
    try {
      const double previous_target_age = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - last_target_at_).count();
      const bool new_stream_epoch = command.streaming && stream_sequence_received_ &&
        command.sequence <= last_stream_sequence_ &&
        command.source_timestamp_ns > last_stream_source_timestamp_ns_ &&
        previous_target_age > 0.1;
      if (command.streaming && stream_sequence_received_ &&
        command.sequence <= last_stream_sequence_ && !new_stream_epoch)
      {
        RCLCPP_WARN_STREAM_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "ignore stale ear stream sequence=" << command.sequence <<
            " last=" << last_stream_sequence_);
        return;
      }
      if (new_stream_epoch) {
        RCLCPP_WARN_STREAM(
          get_logger(), "ear target stream restarted; accepting new sequence epoch=" <<
            command.sequence);
      }
      const auto scaled_values = scale_and_limit_agent_target(command.positions);
      auto scaled_velocities = command.velocities;
      for (double & velocity : scaled_velocities) {
        velocity *= agent_target_amplitude_scale_;
      }
      accept_target(
        scaled_values, command.duration, scaled_velocities, command.streaming);
      if (command.streaming) {
        last_stream_sequence_ = command.sequence;
        last_stream_source_timestamp_ns_ = command.source_timestamp_ns;
        stream_sequence_received_ = true;
        last_stream_action_ = command.action;
        last_stream_phase_ = command.phase;
        last_stream_frame_ = command.frame;
      }
      const bool first_live_target = !live_agent_target_received_.exchange(true);
      if (first_live_target) {
        RCLCPP_WARN(get_logger(), "first live Agent ear target received; watchdog enabled");
      }
      RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), target_log_period_ms_,
        "target LRoll=%.2f LPitch=%.2f RRoll=%.2f RPitch=%.2f duration=%.2f "
        "raw_LRoll=%.2f raw_LPitch=%.2f raw_RRoll=%.2f raw_RPitch=%.2f",
        scaled_values[0], scaled_values[1], scaled_values[2], scaled_values[3], command.duration,
        command.positions[0], command.positions[1], command.positions[2], command.positions[3]);
    } catch (const std::exception & error) {
      latch_fault(error.what());
      RCLCPP_ERROR(get_logger(), "target activation failed and fault latched: %s", error.what());
    }
  }

  void handle_command(const std::string & text)
  {
    if (text == "stop" || text == "off") {
      safe_stop();
    } else if (text == "reset") {
      safe_stop();
      try {
        std::lock_guard<std::mutex> operation_lock(operation_mutex_);
        const auto states = read_all();
        {
          std::lock_guard<std::mutex> state_lock(state_mutex_);
          states_ = states;
          last_error_.clear();
          mode_ = "IDLE";
        }
        fault_latched_.store(false);
        startup_home_complete_.store(!startup_sync_required_);
        startup_home_retry_count_.store(0);
        startup_home_retry_active_.store(false);
        live_agent_target_received_.store(false);
        RCLCPP_WARN(get_logger(), "ear fault reset; waiting for explicit startup_home");
      } catch (const std::exception & error) {
        latch_fault(error.what());
        RCLCPP_ERROR(get_logger(), "ear fault reset refused: %s", error.what());
      }
    } else if (text.rfind("startup_home", 0) == 0) {
      std::istringstream stream(text);
      std::string operation;
      double duration = startup_home_duration_seconds_;
      stream >> operation >> duration;
      try {
        start_startup_home(duration);
      } catch (const std::exception & error) {
        RCLCPP_ERROR(get_logger(), "startup_home refused: %s", error.what());
      }
    } else if (text == "hold" || text == "on" || text == "start") {
      if (fault_latched_.load() ||
        (startup_sync_required_ && !startup_home_complete_.load()))
      {
        RCLCPP_ERROR(get_logger(),
          "hold refused until fault is reset and synchronized startup_home completes");
        return;
      }
      try {
        const auto states = read_all();
        std::array<double, 4> values{};
        for (std::size_t i = 0; i < values.size(); ++i) {values[i] = states[i].angle_deg;}
        accept_target(values, 0.05);
      } catch (const std::exception & error) {
        latch_fault(error.what());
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
      stream << " " << axes_[i].name << "=";
      if (axes_[i].enabled) {
        stream << states_[i].present_current;
        feedback_abs_sum += std::abs(states_[i].present_current);
      } else {
        stream << "disabled";
      }
    }
    stream << " command_current_raw";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=";
      if (axes_[i].enabled) {
        stream << currents_[i];
      } else {
        stream << "disabled";
      }
    }
    stream << " current_limited";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=" <<
        (current_limit_active_status_[i] ? "true" : "false");
    }
    stream << " feedback_abs_sum=" << feedback_abs_sum;
    std::cout << stream.str() << std::endl;
  }

  void publish_status()
  {
    std_msgs::msg::String message;
    std::ostringstream stream;
    std::lock_guard<std::mutex> lock(state_mutex_);
    const auto steady_timestamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
    stream << std::fixed << std::setprecision(2) << "mode=" << mode_ << " port=" << port_ <<
      " armed=" << (armed_.load() ? "true" : "false") <<
      " fault_latched=" << (fault_latched_.load() ? "true" : "false") <<
      " serial_recovery_hold=" <<
      (serial_recovery_hold_active_.load() ? "true" : "false") <<
      " startup_home_complete=" << (startup_home_complete_.load() ? "true" : "false") <<
      " steady_timestamp_ns=" << steady_timestamp_ns <<
      " stream_sequence=" << last_stream_sequence_ <<
      " source_timestamp_ns=" << last_stream_source_timestamp_ns_ <<
      " action=" << last_stream_action_ << " phase=" << last_stream_phase_ <<
      " frame=" << last_stream_frame_;
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (axes_[i].enabled) {
        stream << " " << axes_[i].name << "_target=" << setpoints_[i].angle_deg <<
          " " << axes_[i].name << "_target_velocity=" << setpoints_[i].speed_deg_s <<
          " " << axes_[i].name << "_target_acceleration=" <<
          setpoints_[i].acceleration_deg_s2 <<
          " " << axes_[i].name << "_position=" << states_[i].angle_deg <<
          " " << axes_[i].name << "_current=" << currents_[i] <<
          " " << axes_[i].name << "_current_limited=" <<
          (current_limit_active_status_[i] ? "true" : "false");
      } else {
        stream << " " << axes_[i].name << "=disabled";
      }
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
  int serial_timeout_ms_{15};
  double serial_loss_disable_seconds_{5.0};
  double control_rate_hz_{50.0};
  double transition_seconds_{0.05};
  double agent_target_amplitude_scale_{1.0};
  double max_setpoint_velocity_deg_s_{120.0};
  double max_setpoint_acceleration_deg_s2_{600.0};
  double stream_correction_tau_seconds_{0.05};
  double limit_margin_deg_{3.0};
  int position_slack_{0};
  bool enable_position_limit_protection_{true};
  bool print_positions_{true};
  bool print_torque_feedback_{true};
  int torque_report_period_ms_{1000};
  int target_log_period_ms_{500};
  bool restore_position_mode_{true};
  int max_current_raw_{900};
  bool enable_overcurrent_protection_{true};
  int overcurrent_threshold_raw_{350};
  double overcurrent_duration_seconds_{1.0};
  int overcurrent_limit_raw_{350};
  int startup_home_max_current_raw_{900};
  int startup_home_retry_max_current_raw_{900};
  double command_timeout_seconds_{1.5};
  bool open_control_terminal_{true};
  std::string target_topic_;
  std::string command_topic_;
  std::string status_topic_;
  int status_period_ms_{200};
  bool startup_home_on_start_{false};
  double startup_home_duration_seconds_{1.0};
  double startup_home_timeout_seconds_{5.0};
  double startup_home_position_tolerance_deg_{2.0};
  double startup_home_speed_tolerance_deg_s_{10.0};
  bool startup_sync_required_{true};
  std::atomic<bool> startup_homing_{false};
  std::atomic<bool> startup_home_complete_{false};
  std::atomic<int> startup_home_retry_count_{0};
  std::atomic<bool> startup_home_retry_active_{false};
  std::atomic<bool> fault_latched_{false};
  std::atomic<bool> live_agent_target_received_{false};
  std::atomic<bool> serial_recovery_hold_active_{false};
  std::atomic<bool> serial_hold_resume_startup_home_{false};
  std::chrono::steady_clock::time_point startup_home_complete_at_{
    std::chrono::steady_clock::now()};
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
  std::array<bool, 4> overcurrent_condition_active_{};
  std::array<std::chrono::steady_clock::time_point, 4> overcurrent_condition_since_{};
  std::array<bool, 4> current_limit_active_{};
  std::array<bool, 4> current_limit_active_status_{};
  std::chrono::steady_clock::time_point trajectory_started_at_{std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point last_setpoint_update_at_{
    std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point last_target_at_{std::chrono::steady_clock::now()};
  double trajectory_duration_{1.0};
  bool streaming_target_active_{false};
  bool stream_timeout_decelerating_{false};
  bool stream_sequence_received_{false};
  uint64_t last_stream_sequence_{0};
  uint64_t last_stream_source_timestamp_ns_{0};
  std::string last_stream_action_{"NONE"};
  std::string last_stream_phase_{"none"};
  int last_stream_frame_{0};
  std::chrono::steady_clock::time_point stream_timeout_started_at_{
    std::chrono::steady_clock::now()};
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
