// Copyright 2026 zero

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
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
#include "bangboo_body/msg/body_motor_state.hpp"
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
constexpr uint8_t kPresentTemperatureAddress = 63;
constexpr double kSpeedUnitDegPerSecond = 0.732 * 6.0;
constexpr std::size_t kMailboxCapacity = 128;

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
  double current_feedforward_raw{0.0};
  int current_sign{-1};
};

struct ServoState
{
  int position{0};
  double angle_deg{0.0};
  double speed_deg_s{0.0};
  int present_current{0};
  int temperature_c{0};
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

using SteadyTimePoint = std::chrono::steady_clock::time_point;

enum class MailboxCommandType
{
  kTarget,
  kStop,
  kReset,
  kStartupHome,
  kHold,
};

struct MailboxCommand
{
  MailboxCommandType type{MailboxCommandType::kTarget};
  TargetCommand target{};
  double duration{0.0};
  SteadyTimePoint received_at{};
};

struct DmHealthSnapshot
{
  bool received{false};
  SteadyTimePoint received_at{};
  std::array<bool, 3> online{};
  std::array<uint8_t, 3> state{};
  std::array<int64_t, 3> feedback_stamp_ns{};
  std::array<SteadyTimePoint, 3> feedback_advanced_at{};
};

struct SyncReadTiming
{
  SteadyTimePoint request_started{};
  SteadyTimePoint request_sent{};
  SteadyTimePoint first_response_byte{};
  SteadyTimePoint responses_complete{};
};

struct ControlCycleTiming
{
  uint64_t sequence{0};
  SteadyTimePoint scheduled_at{};
  SteadyTimePoint loop_woke_at{};
  SyncReadTiming sync_read{};
  SteadyTimePoint compute_complete{};
  SteadyTimePoint current_write_started{};
  SteadyTimePoint current_write_complete{};
  SteadyTimePoint step_complete{};
  int64_t target_received_ns{0};
  bool startup_homing{false};
  bool success{false};
  std::string error;
};

struct EarStatusSnapshot
{
  int64_t steady_timestamp_ns{0};
  uint64_t feedback_sequence{0};
  std::string mode;
  std::string last_error;
  std::array<ServoState, 4> states{};
  std::array<Setpoint, 4> setpoints{};
  std::array<int, 4> currents{};
  std::array<bool, 4> current_limited{};
  std::array<std::string, 4> protection{};
  std::array<bool, 4> faulted{};
  std::array<std::string, 4> fault_reason{};
  bool armed{false};
  bool fault_latched{false};
  bool auto_recovery_pending{false};
  bool auto_recovery_homing{false};
  int auto_recovery_attempts{0};
  bool serial_recovery_hold{false};
  bool startup_home_complete{false};
  uint64_t stream_sequence{0};
  uint64_t source_timestamp_ns{0};
  std::string action;
  std::string phase;
  int frame{0};
  uint64_t mailbox_commands_applied{0};
  uint64_t mailbox_commands_dropped{0};
  uint64_t status_snapshots_dropped{0};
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
    const std::vector<int> & ids, uint8_t address, uint8_t length,
    SyncReadTiming * timing = nullptr, int timeout_ms_override = -1)
  {
    if (ids.empty()) {
      return {};
    }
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
    if (timing != nullptr) {
      timing->request_started = std::chrono::steady_clock::now();
    }
    send_packet(kBroadcastId, kSyncRead, parameters);
    if (timing != nullptr) {
      timing->request_sent = std::chrono::steady_clock::now();
    }
    try {
      return receive_sync_packets(
        ids, address, length, timing,
        timeout_ms_override > 0 ? timeout_ms_override : timeout_ms_);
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
    const std::vector<int> & ids, uint8_t address, uint8_t parameter_count,
    SyncReadTiming * timing, int timeout_ms)
  {
    std::vector<std::vector<uint8_t>> results(ids.size());
    std::vector<bool> received(ids.size(), false);
    std::size_t received_count = 0;
    std::size_t discarded_frames = 0;
    std::vector<uint8_t> last_bad_frame;
    const auto deadline = std::chrono::steady_clock::now() +
      std::chrono::milliseconds(timeout_ms);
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
        if (timing != nullptr) {
          timing->responses_complete = std::chrono::steady_clock::now();
        }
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
        if (timing != nullptr &&
          timing->first_response_byte == SteadyTimePoint{})
        {
          timing->first_response_byte = std::chrono::steady_clock::now();
        }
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
    serial_timeout_ms_ = static_cast<int>(std::max<int64_t>(
      1, declare_parameter<int64_t>("serial_timeout_ms", 15)));
    runtime_feedback_timeout_ms_ = static_cast<int>(std::max<int64_t>(
      1, declare_parameter<int64_t>("runtime_feedback_timeout_ms", 10)));
    serial_zero_current_after_failures_ = static_cast<int>(std::max<int64_t>(
      1, declare_parameter<int64_t>("serial_zero_current_after_failures", 2)));
    serial_loss_disable_seconds_ = std::max(
      0.1, declare_parameter<double>("serial_loss_disable_seconds", 5.0));
    auto_recovery_enabled_ = declare_parameter<bool>("auto_recovery_enabled", true);
    auto_recovery_retry_seconds_ = std::max(
      0.1, declare_parameter<double>("auto_recovery_retry_seconds", 2.0));
    auto_recovery_home_duration_seconds_ = std::max(
      0.05, declare_parameter<double>("auto_recovery_home_duration_seconds", 3.0));
    dm_state_topic_ = declare_parameter<std::string>(
      "dm_state_topic", "/body_motors/state");
    dm_feedback_timeout_seconds_ = std::max(
      0.1, declare_parameter<double>("dm_feedback_timeout_seconds", 1.0));
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 50.0);
    control_fifo_priority_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("control_fifo_priority", 60), 1, 99));
    realtime_cpu_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("realtime_cpu", 1), 0, CPU_SETSIZE - 1));
    transition_seconds_ = declare_parameter<double>("transition_seconds", 0.05);
    agent_target_amplitude_scale_ = std::clamp(declare_parameter<double>(
      "agent_target_amplitude_scale", 1.0), 0.1, 2.0);
    setpoint_velocity_limit_enabled_ = declare_parameter<bool>(
      "setpoint_velocity_limit_enabled", false);
    setpoint_acceleration_limit_enabled_ = declare_parameter<bool>(
      "setpoint_acceleration_limit_enabled", false);
    max_setpoint_velocity_deg_s_ = std::max(1.0,
      declare_parameter<double>("max_setpoint_velocity_deg_s", 120.0));
    max_setpoint_acceleration_deg_s2_ = std::max(1.0,
      declare_parameter<double>("max_setpoint_acceleration_deg_s2", 600.0));
    stream_correction_tau_seconds_ = std::max(
      0.005, declare_parameter<double>("stream_correction_tau_seconds", 0.05));
    limit_margin_deg_ = declare_parameter<double>("limit_margin_deg", 3.0);
    position_slack_ = declare_parameter<int>("position_slack", 0);
    limit_recovery_margin_deg_ = std::max(0.1,
      declare_parameter<double>("limit_recovery_margin_deg", 3.0));
    limit_recovery_timeout_seconds_ = std::max(0.1,
      declare_parameter<double>("limit_recovery_timeout_seconds", 0.7));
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
    enable_hard_overcurrent_protection_ = declare_parameter<bool>(
      "enable_hard_overcurrent_protection", true);
    hard_overcurrent_threshold_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("hard_overcurrent_threshold_raw", 700),
      overcurrent_threshold_raw_ + 1, 2047));
    hard_overcurrent_duration_seconds_ = std::max(0.05,
      declare_parameter<double>("hard_overcurrent_duration_seconds", 0.25));
    limit_recovery_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("limit_recovery_current_raw", 250), 1,
      max_current_raw_));
    enable_temperature_protection_ = declare_parameter<bool>(
      "enable_temperature_protection", true);
    temperature_derate_c_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("temperature_derate_c", 70), 1, 100));
    temperature_derate_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("temperature_derate_current_raw", 350), 1,
      max_current_raw_));
    temperature_hold_c_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("temperature_hold_c", 75), temperature_derate_c_ + 1, 110));
    temperature_hold_current_raw_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("temperature_hold_current_raw", 200), 1,
      temperature_derate_current_raw_));
    temperature_disable_c_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("temperature_disable_c", 78), temperature_hold_c_ + 1, 120));
    temperature_resume_c_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("temperature_resume_c", 65), 0, temperature_derate_c_ - 1));
    temperature_resume_hold_seconds_ = std::max(0.0,
      declare_parameter<double>("temperature_resume_hold_seconds", 30.0));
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
    latency_recording_enabled_ = declare_parameter<bool>("latency_recording_enabled", false);
    latency_csv_path_ = declare_parameter<std::string>(
      "latency_csv_path", "/tmp/ear_servo_latency.csv");
    latency_max_samples_ = static_cast<std::size_t>(std::max<int64_t>(
      1000, declare_parameter<int64_t>("latency_max_samples", 200000)));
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
    axis_protection_status_.fill("NORMAL");
    if (latency_recording_enabled_) {
      latency_samples_.reserve(latency_max_samples_);
      RCLCPP_INFO(
        get_logger(),
        "ear latency recording enabled: samples are buffered in memory and will be written "
        "on normal shutdown; path=%s max_samples=%zu",
        latency_csv_path_.c_str(), latency_max_samples_);
    }

    port_ = resolve_port(port_);
    bus_ = std::make_unique<HlsSerialBus>(port_, baud_rate_, serial_timeout_ms_);
    bus_->open_port();
    read_initial_states();
    if (startup_home_on_start_) {
      // Initialization still runs on the future real-time owner thread. Once
      // control_thread_ starts, callbacks may only submit mailbox commands.
      start_startup_home(startup_home_duration_seconds_);
    }
    initialize_status_buffers();

    target_sub_ = create_subscription<std_msgs::msg::String>(
      target_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr message) {
        handle_target(message->data);
      });
    command_sub_ = create_subscription<std_msgs::msg::String>(
      command_topic_, rclcpp::QoS(10), [this](const std_msgs::msg::String::SharedPtr message) {
        handle_command(message->data);
      });
    dm_state_sub_ = create_subscription<msg::BodyMotorState>(
      dm_state_topic_, rclcpp::SensorDataQoS(),
      [this](msg::BodyMotorState::ConstSharedPtr message) {handle_dm_state(*message);});
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(10));
    status_timer_ = create_wall_timer(
      std::chrono::milliseconds(status_period_ms_), [this]() {publish_status();});
    torque_timer_ = create_wall_timer(
      std::chrono::milliseconds(torque_report_period_ms_),
      [this]() {print_torque_feedback();});
    control_thread_ = std::thread([this]() {control_loop();});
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
    unblock_keyboard_fifo();
    if (keyboard_thread_.joinable()) {
      keyboard_thread_.join();
    }
    if (control_thread_.joinable()) {
      control_thread_.join();
    }
    write_latency_csv();
    // Normal serial ownership belongs exclusively to control_thread_. Shutdown
    // takes ownership only after that thread has stopped (at most one bounded
    // feedback timeout/control period), so no operation mutex is needed.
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
    // This signed feedforward is expressed in the calibrated axis direction.
    // Apply current_sign only when converting the logical effort to the servo's
    // electrical current direction.
    axis.current_feedforward_raw = std::clamp(
      declare_parameter<double>(prefix + "current_feedforward_raw", 0.0),
      -static_cast<double>(max_current_raw_), static_cast<double>(max_current_raw_));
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
    const AxisConfig & axis, const std::vector<uint8_t> & telemetry) const
  {
    if (telemetry.size() != 15) {
      throw std::runtime_error("unexpected HLS telemetry block length");
    }
    const auto position_raw = static_cast<uint16_t>(telemetry[0] | (telemetry[1] << 8));
    const auto speed_raw = static_cast<uint16_t>(telemetry[2] | (telemetry[3] << 8));
    const auto current_raw = static_cast<uint16_t>(telemetry[13] | (telemetry[14] << 8));
    const int position = decode_signed_15(position_raw);
    // Servo speed is reported in the raw encoder direction. Convert it to the
    // configured logical-angle direction as well. This matters for mirrored
    // axes such as left_pitch, whose raw position decreases as its logical
    // angle increases; otherwise the D term becomes positive feedback.
    const double feedback_direction = axis.max_position >= axis.min_position ? 1.0 : -1.0;
    return {
      position,
      lerp(position, axis.min_position, axis.max_position, axis.min_deg, axis.max_deg),
      decode_signed_15(speed_raw) * kSpeedUnitDegPerSecond * feedback_direction,
      decode_signed_15(current_raw),
      static_cast<int>(telemetry[kPresentTemperatureAddress - kPresentPositionAddress])};
  }

  std::array<ServoState, 4> read_all(
    SyncReadTiming * timing = nullptr, int timeout_ms_override = -1)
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

    // One HLS block contains position, speed, temperature, and present current.
    // Reading it atomically avoids using a temperature/current sample from a
    // different bus cycle than the position safety decision.
    const auto telemetry = bus_->sync_read_register(
      enabled_ids, kPresentPositionAddress, 15, timing, timeout_ms_override);
    for (std::size_t response_index = 0; response_index < enabled_indices.size();
      ++response_index)
    {
      const auto axis_index = enabled_indices[response_index];
      states[axis_index] = decode_servo_state(axes_[axis_index], telemetry[response_index]);
    }
    return states;
  }

  void read_initial_states()
  {
    const auto states = read_all();
    states_ = states;
    ++feedback_sequence_;
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      setpoints_[i].angle_deg = clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg);
      trajectory_start_[i] = setpoints_[i];
      trajectory_goal_[i] = setpoints_[i];
    }
  }

  // Called only by the serial/control owner. A servo power or signal-board reset
  // clears volatile mode/torque registers even when the port itself recovers.
  void enable_torque_in_current_mode()
  {
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      const auto & axis = axes_[i];
      if (!axis.enabled || axis_faulted_[i].load()) {
        continue;
      }
      // Always start from zero current so recovering hardware cannot apply a
      // stale goal while its operating mode and torque state are restored.
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 0);
      bus_->write_byte(axis.servo_id, kModeAddress, kCurrentMode);
      bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(0));
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 1);
    }
  }

  void arm()
  {
    if (armed_.load()) {
      return;
    }
    enable_torque_in_current_mode();
    overcurrent_condition_active_.fill(false);
    hard_overcurrent_condition_active_.fill(false);
    current_limit_active_.fill(false);
    overcurrent_hold_active_.fill(false);
    limit_recovery_active_.fill(false);
    serial_recovery_hold_active_.store(false);
    serial_hold_resume_startup_home_.store(false);
    armed_.store(true);
    current_limit_active_status_.fill(false);
    mode_ = "TRACKING";
  }

  void safe_stop()
  {
    armed_.store(false);
    startup_homing_.store(false);
    serial_recovery_hold_active_.store(false);
    serial_hold_resume_startup_home_.store(false);
    overcurrent_condition_active_.fill(false);
    hard_overcurrent_condition_active_.fill(false);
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
    current_limit_active_status_.fill(false);
    currents_.fill(0);
    if (mode_ != "ERROR") {mode_ = "IDLE";}
  }

  // Called only by the serial/control owner. Unlike safe_stop(), this isolates a
  // mechanical or thermal failure to one axis and leaves the others tracking.
  void safe_stop_axis_locked(std::size_t index)
  {
    if (!bus_ || !axes_[index].enabled) {
      return;
    }
    const auto & axis = axes_[index];
    try {
      bus_->write_word(axis.servo_id, kGoalCurrentAddress, encode_signed_15(0));
    } catch (...) {}
    try {
      bus_->write_byte(axis.servo_id, kTorqueEnableAddress, 0);
      if (restore_position_mode_) {
        bus_->write_byte(axis.servo_id, kModeAddress, kPositionMode);
      }
    } catch (...) {}
  }

  void latch_axis_fault_locked(std::size_t index, const std::string & reason)
  {
    if (axis_faulted_[index].exchange(true)) {
      return;
    }
    limit_recovery_active_[index] = false;
    overcurrent_hold_active_[index] = false;
    thermal_hold_active_[index] = false;
    thermal_derated_[index] = false;
    current_limit_active_[index] = false;
    safe_stop_axis_locked(index);
    axis_protection_status_[index] = "FAULT";
    axis_fault_reason_[index] = reason;
    RCLCPP_ERROR(get_logger(), "ear axis safety disable: axis=%s reason=%s",
      axes_[index].name.c_str(), reason.c_str());
  }

  void clear_axis_protections()
  {
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      axis_faulted_[i].store(false);
    }
    limit_recovery_active_.fill(false);
    overcurrent_hold_active_.fill(false);
    thermal_hold_active_.fill(false);
    thermal_derated_.fill(false);
    overcurrent_condition_active_.fill(false);
    hard_overcurrent_condition_active_.fill(false);
    current_limit_active_.fill(false);
    axis_protection_status_.fill("NORMAL");
    axis_fault_reason_.fill("");
    current_limit_active_status_.fill(false);
  }

  std::string axis_protection_name(std::size_t index) const
  {
    if (axis_faulted_[index].load()) {return "FAULT";}
    if (limit_recovery_active_[index]) {return "LIMIT_RECOVERY";}
    if (thermal_hold_active_[index]) {return "THERMAL_HOLD";}
    if (overcurrent_hold_active_[index]) {return "OVERCURRENT_HOLD";}
    if (thermal_derated_[index]) {return "THERMAL_DERATE";}
    return "NORMAL";
  }

  static int64_t steady_time_ns(std::chrono::steady_clock::time_point time)
  {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      time.time_since_epoch()).count();
  }

  static int64_t elapsed_us(SteadyTimePoint end, SteadyTimePoint start)
  {
    if (end == SteadyTimePoint{} || start == SteadyTimePoint{}) {
      return -1;
    }
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  }

  static std::string csv_quote(const std::string & value)
  {
    std::string quoted{"\""};
    for (const char character : value) {
      quoted += character == '\"' ? "\"\"" : std::string(1, character);
    }
    return quoted + "\"";
  }

  void record_latency_sample(ControlCycleTiming timing) noexcept
  {
    if (!latency_recording_enabled_) {
      return;
    }
    try {
      if (latency_samples_.size() < latency_max_samples_) {
        latency_samples_.push_back(std::move(timing));
      } else {
        ++latency_dropped_samples_;
      }
    } catch (...) {
      ++latency_dropped_samples_;
    }
  }

  void write_latency_csv() noexcept
  {
    if (!latency_recording_enabled_ || latency_samples_.empty()) {
      return;
    }
    try {
      const std::filesystem::path output_path(latency_csv_path_);
      if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path());
      }
      std::ofstream output(output_path, std::ios::trunc);
      if (!output) {
        RCLCPP_ERROR(
          get_logger(), "cannot write ear latency CSV: %s", latency_csv_path_.c_str());
        return;
      }
      output <<
        "sequence,success,startup_homing,t0_ns,t1_ns,t2_ns,t3_ns,t4_ns,t5_ns,t6_ns,"
        "t7_ns,t8_ns,t9_ns,wake_jitter_us,read_tx_us,first_byte_wait_us,"
        "response_collection_us,feedback_wait_us,read_total_us,compute_us,current_write_us,"
        "feedback_to_write_us,cycle_us,deadline_slack_us,target_age_at_write_us,error\n";
      const int64_t period_us = static_cast<int64_t>(
        std::llround(1000000.0 / std::max(1.0, control_rate_hz_)));
      for (const auto & sample : latency_samples_) {
        const auto & read = sample.sync_read;
        const int64_t cycle_from_schedule_us = elapsed_us(
          sample.step_complete, sample.scheduled_at);
        int64_t target_age_us = -1;
        if (sample.current_write_complete != SteadyTimePoint{} &&
          sample.target_received_ns > 0)
        {
          target_age_us =
            (steady_time_ns(sample.current_write_complete) - sample.target_received_ns) / 1000;
        }
        output << sample.sequence << ',' << (sample.success ? 1 : 0) << ',' <<
          (sample.startup_homing ? 1 : 0) << ',' <<
          steady_time_ns(sample.scheduled_at) << ',' <<
          steady_time_ns(sample.loop_woke_at) << ',' <<
          steady_time_ns(read.request_started) << ',' <<
          steady_time_ns(read.request_sent) << ',' <<
          steady_time_ns(read.first_response_byte) << ',' <<
          steady_time_ns(read.responses_complete) << ',' <<
          steady_time_ns(sample.compute_complete) << ',' <<
          steady_time_ns(sample.current_write_started) << ',' <<
          steady_time_ns(sample.current_write_complete) << ',' <<
          steady_time_ns(sample.step_complete) << ',' <<
          elapsed_us(sample.loop_woke_at, sample.scheduled_at) << ',' <<
          elapsed_us(read.request_sent, read.request_started) << ',' <<
          elapsed_us(read.first_response_byte, read.request_sent) << ',' <<
          elapsed_us(read.responses_complete, read.first_response_byte) << ',' <<
          elapsed_us(read.responses_complete, read.request_sent) << ',' <<
          elapsed_us(read.responses_complete, read.request_started) << ',' <<
          elapsed_us(sample.compute_complete, read.responses_complete) << ',' <<
          elapsed_us(sample.current_write_complete, sample.current_write_started) << ',' <<
          elapsed_us(sample.current_write_complete, read.responses_complete) << ',' <<
          elapsed_us(sample.step_complete, sample.loop_woke_at) << ',' <<
          (cycle_from_schedule_us < 0 ? -1 : period_us - cycle_from_schedule_us) << ',' <<
          target_age_us << ',' << csv_quote(sample.error) << '\n';
      }
      output.close();
      RCLCPP_INFO(
        get_logger(), "ear latency CSV written: path=%s samples=%zu dropped=%zu",
        latency_csv_path_.c_str(), latency_samples_.size(), latency_dropped_samples_);
    } catch (const std::exception & error) {
      RCLCPP_ERROR(get_logger(), "failed to write ear latency CSV: %s", error.what());
    }
  }

  static bool is_serial_communication_error(const std::string & message)
  {
    return message.find("servo response timeout") != std::string::npos ||
           message.find("servo response ID mismatch") != std::string::npos ||
           message.find("servo response checksum mismatch") != std::string::npos ||
           message.find("servo response length mismatch") != std::string::npos ||
           message.find("servo serial port is closed") != std::string::npos ||
           message.find("cannot open ") != std::string::npos;
  }

  void handle_dm_state(const msg::BodyMotorState & message)
  {
    const auto received_at = std::chrono::steady_clock::now();
    dm_ingress_snapshot_.received = true;
    dm_ingress_snapshot_.received_at = received_at;
    for (std::size_t i = 0; i < dm_ingress_snapshot_.online.size(); ++i) {
      dm_ingress_snapshot_.online[i] = message.online[i];
      dm_ingress_snapshot_.state[i] = message.state[i];
      const int64_t stamp_ns =
        static_cast<int64_t>(message.feedback_stamp[i].sec) * 1000000000LL +
        static_cast<int64_t>(message.feedback_stamp[i].nanosec);
      if (stamp_ns > 0 && stamp_ns != dm_ingress_snapshot_.feedback_stamp_ns[i]) {
        dm_ingress_snapshot_.feedback_stamp_ns[i] = stamp_ns;
        dm_ingress_snapshot_.feedback_advanced_at[i] = received_at;
      }
    }
    const unsigned int published = published_dm_buffer_.load(std::memory_order_seq_cst);
    const unsigned int writable = 1U - published;
    if (dm_buffer_readers_[writable].load(std::memory_order_seq_cst) == 0U) {
      dm_buffers_[writable] = dm_ingress_snapshot_;
      published_dm_buffer_.store(writable, std::memory_order_seq_cst);
    }
  }

  bool dm_axes_running(std::string * reason = nullptr)
  {
    const auto now = std::chrono::steady_clock::now();
    const unsigned int published = published_dm_buffer_.load(std::memory_order_seq_cst);
    dm_buffer_readers_[published].fetch_add(1, std::memory_order_seq_cst);
    if (published == published_dm_buffer_.load(std::memory_order_seq_cst)) {
      control_dm_snapshot_ = dm_buffers_[published];
    }
    dm_buffer_readers_[published].fetch_sub(1, std::memory_order_seq_cst);
    const auto & dm = control_dm_snapshot_;
    if (!dm.received) {
      if (reason) {*reason = "no /body_motors/state message received";}
      return false;
    }
    const double state_age = std::chrono::duration<double>(now - dm.received_at).count();
    if (state_age > dm_feedback_timeout_seconds_) {
      if (reason) {
        std::ostringstream stream;
        stream << std::fixed << std::setprecision(3) <<
          "DM state message stale age=" << state_age << "s";
        *reason = stream.str();
      }
      return false;
    }
    static constexpr std::array<const char *, 3> names{"yaw", "roll", "pitch"};
    for (std::size_t i = 0; i < dm.online.size(); ++i) {
      if (!dm.online[i]) {
        if (reason) {*reason = std::string("DM axis offline: ") + names[i];}
        return false;
      }
      if (dm.state[i] != 1) {
        if (reason) {
          *reason = std::string("DM axis not enabled: ") + names[i] +
            " state=" + std::to_string(dm.state[i]);
        }
        return false;
      }
      if (dm.feedback_stamp_ns[i] <= 0) {
        if (reason) {*reason = std::string("DM axis has no feedback: ") + names[i];}
        return false;
      }
      const double feedback_age = std::chrono::duration<double>(
        now - dm.feedback_advanced_at[i]).count();
      if (feedback_age > dm_feedback_timeout_seconds_) {
        if (reason) {
          std::ostringstream stream;
          stream << std::fixed << std::setprecision(3) << "DM axis feedback stale: " <<
            names[i] << " age=" << feedback_age << "s";
          *reason = stream.str();
        }
        return false;
      }
    }
    return true;
  }

  void schedule_auto_recovery(const std::string & message)
  {
    fault_latched_.store(true);
    auto_recovery_homing_.store(false);
    auto_recovery_pending_.store(true);
    startup_home_complete_.store(false);
    const auto retry_at = std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(auto_recovery_retry_seconds_));
    next_auto_recovery_attempt_ns_.store(steady_time_ns(retry_at));
    last_error_ = message;
    mode_ = "AUTO_RECOVERY_WAIT";
  }

  void cancel_auto_recovery()
  {
    auto_recovery_pending_.store(false);
    auto_recovery_homing_.store(false);
    next_auto_recovery_attempt_ns_.store(0);
  }

  void latch_fault(const std::string & message, bool auto_recoverable = false)
  {
    fault_latched_.store(true);
    startup_homing_.store(false);
    auto_recovery_homing_.store(false);
    safe_stop();
    if (auto_recovery_enabled_ && auto_recoverable) {
      auto_recovery_attempt_count_.store(0);
      schedule_auto_recovery(message);
      RCLCPP_WARN(
        get_logger(),
        "ear safety disable is eligible for automatic recovery; checking all three DM "
        "axes and retrying every %.3fs",
        auto_recovery_retry_seconds_);
      return;
    }
    cancel_auto_recovery();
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
    // All trajectory state has one writer: control_thread_. ROS callbacks can
    // only submit immutable mailbox commands, so this path requires no lock.
    const double duration = std::max(0.05, trajectory_duration_);
    const bool startup_homing = startup_homing_.load();
    double dt = 0.0;
    if (!startup_homing) {
      dt = clamp(
        std::chrono::duration<double>(now - last_setpoint_update_at_).count(), 0.0, 0.1);
      last_setpoint_update_at_ = now;
    }

    if (startup_homing) {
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
    std::array<Setpoint, 4> output{};
    for (std::size_t i = 0; i < output.size(); ++i) {
      const double error = trajectory_goal_[i].angle_deg - setpoints_[i].angle_deg;
      if (streaming_target_active_) {
        // The Agent already publishes one constant-jerk q/v/a trajectory.
        // Consume that state directly instead of applying a second position
        // correction which would replace velocity at every target update.
        // A short timestamp extrapolation covers the normal callback-to-loop
        // handoff while preserving the authored 50 Hz stream rate.
        const double maximum_extrapolation = std::min(
          stream_correction_tau_seconds_,
          1.0 / std::max(1.0, control_rate_hz_));
        const double target_age = clamp(
          std::chrono::duration<double>(now - last_target_at_).count(),
          0.0, maximum_extrapolation);
        double acceleration = trajectory_goal_[i].acceleration_deg_s2;
        double velocity = trajectory_goal_[i].speed_deg_s +
          acceleration * target_age;
        if (setpoint_velocity_limit_enabled_) {
          velocity = clamp(
            velocity, -max_setpoint_velocity_deg_s_, max_setpoint_velocity_deg_s_);
        }
        const double position = trajectory_goal_[i].angle_deg +
          trajectory_goal_[i].speed_deg_s * target_age +
          0.5 * acceleration * target_age * target_age;
        output[i] = {position, velocity, acceleration};
        continue;
      }
      double desired_velocity =
        error / duration;
      if (setpoint_velocity_limit_enabled_) {
        desired_velocity = clamp(
          desired_velocity, -max_setpoint_velocity_deg_s_, max_setpoint_velocity_deg_s_);
      }
      const double maximum_velocity_change = max_setpoint_acceleration_deg_s2_ * dt;
      const double requested_velocity_change =
        desired_velocity - setpoints_[i].speed_deg_s;
      const double velocity_change = setpoint_acceleration_limit_enabled_ ? clamp(
        requested_velocity_change, -maximum_velocity_change, maximum_velocity_change) :
        requested_velocity_change;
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
    if (!enable_overcurrent_protection_ && !enable_hard_overcurrent_protection_) {
      overcurrent_condition_active_.fill(false);
      hard_overcurrent_condition_active_.fill(false);
      current_limit_active_.fill(false);
      return;
    }
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled || axis_faulted_[i].load()) {
        overcurrent_condition_active_[i] = false;
        hard_overcurrent_condition_active_[i] = false;
        current_limit_active_[i] = false;
        continue;
      }
      const int feedback_current = std::abs(states[i].present_current);
      if (enable_hard_overcurrent_protection_ &&
        feedback_current > hard_overcurrent_threshold_raw_)
      {
        if (!hard_overcurrent_condition_active_[i]) {
          hard_overcurrent_condition_active_[i] = true;
          hard_overcurrent_condition_since_[i] = now;
        } else {
          const double duration = std::chrono::duration<double>(
            now - hard_overcurrent_condition_since_[i]).count();
          if (duration >= hard_overcurrent_duration_seconds_) {
            std::ostringstream reason;
            reason << "hard overcurrent feedback_raw=" << states[i].present_current <<
              " threshold_raw=" << hard_overcurrent_threshold_raw_ <<
              " duration=" << std::fixed << std::setprecision(2) << duration << "s";
            latch_axis_fault_locked(i, reason.str());
            continue;
          }
        }
      } else {
        hard_overcurrent_condition_active_[i] = false;
      }
      if (!enable_overcurrent_protection_) {
        overcurrent_condition_active_[i] = false;
        current_limit_active_[i] = false;
        overcurrent_hold_active_[i] = false;
        continue;
      }
      if (current_limit_active_[i]) {
        continue;
      }
      const bool overcurrent = feedback_current > overcurrent_threshold_raw_;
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
        overcurrent_hold_active_[i] = true;
        overcurrent_hold_setpoints_[i] = {
          clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg), 0.0, 0.0};
        overcurrent_condition_active_[i] = false;
        RCLCPP_WARN(
          get_logger(),
          "sustained overcurrent protection holding one axis: axis=%s feedback_current_raw=%d "
          "duration=%.2fs command_current_limit_raw=%d",
          axes_[i].name.c_str(), states[i].present_current, overcurrent_seconds,
          overcurrent_limit_raw_);
      }
    }
  }

  void update_temperature_protection(
    const std::array<ServoState, 4> & states,
    std::chrono::steady_clock::time_point now)
  {
    if (!enable_temperature_protection_) {
      thermal_derated_.fill(false);
      thermal_hold_active_.fill(false);
      return;
    }
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled || axis_faulted_[i].load()) {
        continue;
      }
      const int temperature = states[i].temperature_c;
      if (temperature >= temperature_disable_c_) {
        std::ostringstream reason;
        reason << "overtemperature=" << temperature << "C disable_threshold=" <<
          temperature_disable_c_ << "C";
        latch_axis_fault_locked(i, reason.str());
        continue;
      }
      thermal_derated_[i] = temperature >= temperature_derate_c_;
      if (temperature >= temperature_hold_c_) {
        if (!thermal_hold_active_[i]) {
          thermal_hold_active_[i] = true;
          thermal_hold_setpoints_[i] = {
            clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg), 0.0, 0.0};
          RCLCPP_WARN(get_logger(),
            "ear thermal hold activated: axis=%s temperature=%dC hold_threshold=%dC",
            axes_[i].name.c_str(), temperature, temperature_hold_c_);
        }
        thermal_below_resume_since_[i] = {};
        continue;
      }
      if (!thermal_hold_active_[i]) {
        continue;
      }
      if (temperature > temperature_resume_c_) {
        thermal_below_resume_since_[i] = {};
        continue;
      }
      if (thermal_below_resume_since_[i] == std::chrono::steady_clock::time_point{}) {
        thermal_below_resume_since_[i] = now;
        continue;
      }
      if (std::chrono::duration<double>(now - thermal_below_resume_since_[i]).count() >=
        temperature_resume_hold_seconds_)
      {
        thermal_hold_active_[i] = false;
        thermal_below_resume_since_[i] = {};
        RCLCPP_INFO(get_logger(),
          "ear thermal hold cleared: axis=%s temperature=%dC below %dC for %.1fs",
          axes_[i].name.c_str(), temperature, temperature_resume_c_,
          temperature_resume_hold_seconds_);
      }
    }
  }

  // The failed SyncRead has already been drained by HlsSerialBus before this is
  // called. Keep the first missed-feedback cycle continuous by retransmitting
  // the last command that was computed from a complete, safety-checked sample.
  // A second consecutive miss (the default) releases current to zero.
  std::string write_serial_failure_fallback(int failure_number) noexcept
  {
    try {
      const bool hold_last = failure_number < serial_zero_current_after_failures_;
      std::array<int, 4> fallback_currents{};
      if (hold_last) {
        fallback_currents = currents_;
      }

      std::vector<std::pair<int, uint16_t>> goal_currents;
      goal_currents.reserve(axes_.size());
      for (std::size_t i = 0; i < axes_.size(); ++i) {
        if (!axes_[i].enabled || axis_faulted_[i].load()) {
          continue;
        }
        const int current = hold_last ?
          std::clamp(fallback_currents[i], -max_current_raw_, max_current_raw_) : 0;
        goal_currents.emplace_back(axes_[i].servo_id, encode_signed_15(current));
        fallback_currents[i] = current;
      }
      bus_->sync_write_words(kGoalCurrentAddress, goal_currents);
      if (!hold_last) {
        currents_.fill(0);
      }
      std::ostringstream result;
      result << "serial_fallback=" << (hold_last ? "hold_last_safe_current" : "zero_current") <<
        " failure=" << failure_number << "/" << serial_zero_current_after_failures_;
      return result.str();
    } catch (const std::exception & error) {
      return "serial_fallback_write_failed=" + std::string(error.what());
    } catch (...) {
      return "serial_fallback_write_failed=unknown_exception";
    }
  }

  bool control_step(
    SteadyTimePoint scheduled_at, SteadyTimePoint loop_woke_at,
    int preceding_serial_failures)
  {
    ControlCycleTiming timing;
    timing.sequence = ++latency_sequence_;
    timing.scheduled_at = scheduled_at;
    timing.loop_woke_at = loop_woke_at;
    timing.startup_homing = startup_homing_.load();
    if (!armed_.load()) {return false;}
    try {
      const auto states = read_all(&timing.sync_read, runtime_feedback_timeout_ms_);
      const auto now = std::chrono::steady_clock::now();
      const auto setpoints = sample_setpoints(now);
      const bool recovering_from_zero_current =
        preceding_serial_failures >= serial_zero_current_after_failures_;
      update_overcurrent_protection(states, now);
      update_temperature_protection(states, now);
      std::array<int, 4> currents{};
      std::vector<std::pair<int, uint16_t>> goal_currents;
      goal_currents.reserve(axes_.size());
      for (std::size_t i = 0; i < axes_.size(); ++i) {
        const auto & axis = axes_[i];
        if (!axis.enabled || axis_faulted_[i].load()) {
          continue;
        }
        Setpoint effective_setpoint = setpoints[i];
        if (thermal_hold_active_[i]) {
          effective_setpoint = thermal_hold_setpoints_[i];
        }
        if (overcurrent_hold_active_[i]) {
          effective_setpoint = overcurrent_hold_setpoints_[i];
        }
        if (enable_position_limit_protection_) {
          const int raw_low = std::min(axis.min_position, axis.max_position);
          const int raw_high = std::max(axis.min_position, axis.max_position);
          const bool outside_low = states[i].position < raw_low;
          const bool outside_high = states[i].position > raw_high;
          if (states[i].position < raw_low - position_slack_ ||
            states[i].position > raw_high + position_slack_)
          {
            std::ostringstream reason;
            reason << "position=" << states[i].position << " outside hard range=" <<
              raw_low - position_slack_ << ".." << raw_high + position_slack_;
            latch_axis_fault_locked(i, reason.str());
            continue;
          }
          if (outside_low || outside_high) {
            if (!limit_recovery_active_[i]) {
              limit_recovery_active_[i] = true;
              limit_recovery_since_[i] = now;
              limit_recovery_setpoints_[i] = {
                outside_low ?
                clamp(axis.min_deg + limit_recovery_margin_deg_, axis.min_deg, axis.max_deg) :
                clamp(axis.max_deg - limit_recovery_margin_deg_, axis.min_deg, axis.max_deg),
                0.0, 0.0};
              RCLCPP_WARN(get_logger(),
                "ear soft limit recovery activated: axis=%s raw_position=%d "
                "recovery_target=%.2fdeg",
                axis.name.c_str(), states[i].position, limit_recovery_setpoints_[i].angle_deg);
            }
            if (std::chrono::duration<double>(now - limit_recovery_since_[i]).count() >=
              limit_recovery_timeout_seconds_)
            {
              std::ostringstream reason;
              reason << "soft limit recovery timeout raw_position=" << states[i].position <<
                " timeout=" << std::fixed << std::setprecision(2) <<
                limit_recovery_timeout_seconds_ << "s";
              latch_axis_fault_locked(i, reason.str());
              continue;
            }
          }
          if (limit_recovery_active_[i]) {
            effective_setpoint = limit_recovery_setpoints_[i];
            if (std::abs(states[i].angle_deg - effective_setpoint.angle_deg) <= 0.5) {
              limit_recovery_active_[i] = false;
            }
          }
        }
        const double effort = axis.kp * (effective_setpoint.angle_deg - states[i].angle_deg) +
          axis.kd * (effective_setpoint.speed_deg_s - states[i].speed_deg_s) +
          axis.current_feedforward_raw;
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
        if (thermal_derated_[i]) {
          current_limit = std::min(current_limit, temperature_derate_current_raw_);
        }
        if (thermal_hold_active_[i]) {
          current_limit = std::min(current_limit, temperature_hold_current_raw_);
        }
        if (limit_recovery_active_[i]) {
          current_limit = std::min(current_limit, limit_recovery_current_raw_);
        }
        current = std::clamp(current, -current_limit, current_limit);
        // Once consecutive read failures have released current, do not insert
        // one nonzero command between the first recovered read and the mode/
        // torque reinitialization performed by finish_serial_recovery_hold().
        if (recovering_from_zero_current) {
          current = 0;
        }
        goal_currents.emplace_back(axis.servo_id, encode_signed_15(current));
        currents[i] = current;
      }
      timing.compute_complete = std::chrono::steady_clock::now();
      timing.current_write_started = timing.compute_complete;
      timing.target_received_ns = last_target_received_ns_.load();
      bus_->sync_write_words(kGoalCurrentAddress, goal_currents);
      timing.current_write_complete = std::chrono::steady_clock::now();
      states_ = states;
      ++feedback_sequence_;
      setpoints_ = setpoints;
      currents_ = currents;
      current_limit_active_status_ = current_limit_active_;
      for (std::size_t i = 0; i < axes_.size(); ++i) {
        axis_protection_status_[i] = axis_protection_name(i);
      }
      timing.step_complete = std::chrono::steady_clock::now();
      timing.success = true;
      record_latency_sample(std::move(timing));
      return true;
    } catch (const std::exception & error) {
      std::string fallback_result;
      if (is_serial_communication_error(error.what()) &&
        timing.sync_read.request_started != SteadyTimePoint{} &&
        timing.current_write_started == SteadyTimePoint{} && armed_.load())
      {
        timing.current_write_started = std::chrono::steady_clock::now();
        timing.target_received_ns = last_target_received_ns_.load();
        fallback_result = write_serial_failure_fallback(preceding_serial_failures + 1);
        timing.current_write_complete = std::chrono::steady_clock::now();
      }
      timing.step_complete = std::chrono::steady_clock::now();
      timing.error = error.what();
      if (!fallback_result.empty()) {
        timing.error += "; " + fallback_result;
      }
      const bool fallback_write_failed =
        fallback_result.find("serial_fallback_write_failed=") != std::string::npos;
      const std::string recorded_error = timing.error;
      record_latency_sample(std::move(timing));
      if (fallback_write_failed) {
        // Do not report continuity when the bus could not accept the fallback
        // command. Escalate the combined read/write failure to the outer safety
        // state machine, which will attempt a full safe stop.
        throw std::runtime_error(recorded_error);
      }
      throw;
    } catch (...) {
      timing.step_complete = std::chrono::steady_clock::now();
      timing.error = "unknown control-step exception";
      record_latency_sample(std::move(timing));
      throw;
    }
  }

  bool startup_home_settled()
  {
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled) {
        continue;
      }
      if (axis_faulted_[i].load()) {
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
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (!axes_[i].enabled || axis_faulted_[i].load()) {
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
    const bool recovering_from_zero_current =
      failed_cycles >= serial_zero_current_after_failures_;
    bool resume_startup_home = false;
    if (!running_.load() || !armed_.load()) {
      return;
    }

    // Preserve continuity after one isolated dropped feedback frame: the
    // recovered control_step has already sent a command computed from fresh
    // feedback. After two or more misses, rebuild mode/torque at zero.
    if (recovering_from_zero_current) {
      enable_torque_in_current_mode();
    }
    resume_startup_home = serial_hold_resume_startup_home_.exchange(false);
    last_setpoint_update_at_ = now;
    last_target_at_ = now;
    last_target_applied_ns_.store(steady_time_ns(now));
    if (recovering_from_zero_current) {
      currents_.fill(0);
    }
    last_error_.clear();
    mode_ = "TRACKING";
    overcurrent_condition_active_.fill(false);
    serial_recovery_hold_active_.store(false);
    if (recovering_from_zero_current) {
      RCLCPP_WARN(
        get_logger(),
        "servo serial communication recovered after %.3fs and %d failed cycle(s); "
        "current mode and torque re-enabled at zero current; holding the last reliable "
        "position until a fresh target arrives",
        outage_seconds, failed_cycles);
    } else {
      RCLCPP_WARN(
        get_logger(),
        "servo serial communication recovered after one failed cycle (%.3fs); "
        "continued from fresh feedback without a zero-current discontinuity",
        outage_seconds);
    }
    if (resume_startup_home) {
      RCLCPP_WARN(
        get_logger(), "serial recovery interrupted startup_home; restarting homing from hold");
      start_startup_home(
        startup_home_duration_seconds_, startup_home_retry_active_.load());
    }
  }

  void attempt_auto_recovery(std::chrono::steady_clock::time_point now)
  {
    if (!auto_recovery_pending_.load() ||
      steady_time_ns(now) < next_auto_recovery_attempt_ns_.load())
    {
      return;
    }

    const auto next_retry = now +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(auto_recovery_retry_seconds_));
    next_auto_recovery_attempt_ns_.store(steady_time_ns(next_retry));
    std::string dm_reason;
    if (!dm_axes_running(&dm_reason)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ear auto-recovery waiting: all three DM axes must remain online, enabled, and "
        "publishing fresh feedback; reason=%s",
        dm_reason.c_str());
      return;
    }

    const int attempt = auto_recovery_attempt_count_.fetch_add(1) + 1;
    RCLCPP_WARN(
      get_logger(),
      "ear auto-recovery attempt=%d: DM yaw/roll/pitch are running; reopen servo bus and "
      "move smoothly to neutral over %.3fs",
      attempt, auto_recovery_home_duration_seconds_);
    try {
      std::array<ServoState, 4> states{};
      if (!running_.load()) {
        return;
      }
      armed_.store(false);
      bus_->close_port();
      bus_->open_port();
      states = read_all();
      states_ = states;
      ++feedback_sequence_;
      currents_.fill(0);
      current_limit_active_status_.fill(false);
      for (std::size_t i = 0; i < axes_.size(); ++i) {
        const Setpoint measured{
          clamp(states[i].angle_deg, axes_[i].min_deg, axes_[i].max_deg), 0.0, 0.0};
        setpoints_[i] = measured;
        trajectory_start_[i] = measured;
        trajectory_goal_[i] = measured;
      }
      last_error_.clear();
      mode_ = "AUTO_RECOVERY_HOME";
      startup_home_complete_.store(false);
      startup_home_retry_count_.store(0);
      startup_home_retry_active_.store(false);
      live_agent_target_received_.store(false);
      fault_latched_.store(false);
      auto_recovery_pending_.store(false);
      auto_recovery_homing_.store(true);
      start_startup_home(auto_recovery_home_duration_seconds_);
      mode_ = "AUTO_RECOVERY_HOME";
    } catch (const std::exception & error) {
      const std::string message = error.what();
      if (is_serial_communication_error(message)) {
        safe_stop();
        schedule_auto_recovery(message);
        RCLCPP_WARN(
          get_logger(), "ear auto-recovery attempt=%d failed; retry in %.3fs: %s",
          attempt, auto_recovery_retry_seconds_, message.c_str());
      } else {
        latch_fault(message);
        RCLCPP_ERROR(
          get_logger(),
          "ear auto-recovery stopped by a non-communication safety fault; manual inspection "
          "and reset required: %s",
          message.c_str());
      }
    }
  }

  void control_loop()
  {
    pthread_setname_np(pthread_self(), "ear_control");
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(realtime_cpu_, &affinity);
    const int affinity_error = pthread_setaffinity_np(
      pthread_self(), sizeof(affinity), &affinity);
    if (affinity_error != 0) {
      RCLCPP_ERROR(
        get_logger(), "ear control could not pin to CPU%d: %s",
        realtime_cpu_, std::strerror(affinity_error));
    }
    sched_param scheduling{};
    scheduling.sched_priority = control_fifo_priority_;
    const int scheduling_error =
      pthread_setschedparam(pthread_self(), SCHED_FIFO, &scheduling);
    if (scheduling_error != 0) {
      RCLCPP_ERROR(
        get_logger(), "ear control could not enter SCHED_FIFO %d: %s",
        control_fifo_priority_, std::strerror(scheduling_error));
    } else {
      RCLCPP_INFO(
        get_logger(), "ear 50 Hz control uses SCHED_FIFO priority %d pinned_cpu=%d",
        control_fifo_priority_, realtime_cpu_);
    }
    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, control_rate_hz_));
    auto next = std::chrono::steady_clock::now();
    int consecutive_serial_failures = 0;
    auto first_serial_failure_at = std::chrono::steady_clock::now();
    while (running_.load()) {
      process_mailbox_commands();
      const auto loop_now = std::chrono::steady_clock::now();
      if (auto_recovery_pending_.load()) {
        attempt_auto_recovery(loop_now);
      }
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
            serial_exchange_succeeded = control_step(
              next, loop_now, consecutive_serial_failures);
          } else if (startup_homing_.load()) {
            if (auto_recovery_homing_.load()) {
              std::string dm_reason;
              if (!dm_axes_running(&dm_reason)) {
                const std::string message =
                  "DM health lost during automatic ear homing: " + dm_reason;
                RCLCPP_ERROR(get_logger(), "%s; stopping ears and waiting to retry",
                    message.c_str());
                safe_stop();
                schedule_auto_recovery(message);
                continue;
              }
            }
            if (now >= startup_home_until_) {
              log_startup_home_diagnostics("timeout");
              if (auto_recovery_homing_.load()) {
                const std::string message =
                  "automatic ear homing did not settle before the safety timeout";
                RCLCPP_ERROR(
                  get_logger(), "%s; stopping ears and retrying in %.3fs",
                  message.c_str(), auto_recovery_retry_seconds_);
                safe_stop();
                schedule_auto_recovery(message);
                continue;
              }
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
            serial_exchange_succeeded = control_step(
              next, loop_now, consecutive_serial_failures);
            if (now >= startup_home_complete_at_ && startup_home_settled()) {
              startup_homing_.store(false);
              startup_home_complete_.store(true);
              startup_home_retry_active_.store(false);
              const bool recovered_automatically = auto_recovery_homing_.exchange(false);
              auto_recovery_pending_.store(false);
              last_target_at_ = now;
              last_target_applied_ns_.store(steady_time_ns(now));
              if (recovered_automatically) {
                mode_ = "TRACKING";
                last_error_.clear();
              }
              RCLCPP_WARN(
                get_logger(),
                recovered_automatically ?
                "automatic ear recovery complete: neutral settled; resume live Agent commands" :
                "synchronized ear neutral settled; hold neutral until first Agent target");
            }
          } else if (stream_expired) {
            if (!stream_timeout_decelerating_) {
              for (std::size_t i = 0; i < axes_.size(); ++i) {
                trajectory_goal_[i].angle_deg = setpoints_[i].angle_deg;
                trajectory_goal_[i].speed_deg_s = 0.0;
                trajectory_goal_[i].acceleration_deg_s2 = 0.0;
              }
              streaming_target_active_ = true;
              stream_timeout_decelerating_ = true;
              stream_timeout_started_at_ = now;
              RCLCPP_ERROR(
                get_logger(),
                "ear target watchdog expired after %.3fs; decelerating before torque release",
                command_age);
            }
            serial_exchange_succeeded = control_step(
              next, loop_now, consecutive_serial_failures);
            if (std::chrono::duration<double>(now - stream_timeout_started_at_).count() >= 0.5) {
              RCLCPP_ERROR(get_logger(), "ear target stream remained stale; disabling all servos");
              safe_stop();
            }
          } else {
            stream_timeout_decelerating_ = false;
            serial_exchange_succeeded = control_step(
              next, loop_now, consecutive_serial_failures);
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
        const bool transient_serial_error = is_serial_communication_error(message);
        const bool fallback_write_failed =
          message.find("serial_fallback_write_failed=") != std::string::npos;
        if (fallback_write_failed) {
          RCLCPP_ERROR(
            get_logger(),
            "servo feedback failed and the continuity/safety current write also failed; "
            "disabling all servos: %s",
            message.c_str());
          latch_fault(message);
        } else if (transient_serial_error && armed_.load()) {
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
                "servo communication lost; froze the trajectory and retransmitted the last "
                "safe current for continuity; retrying feedback next control cycle and waiting "
                "up to %.3fs for recovery: %s",
                serial_loss_disable_seconds_, message.c_str());
            } else if (consecutive_serial_failures == serial_zero_current_after_failures_) {
              RCLCPP_WARN(
                get_logger(),
                "servo feedback failed for %d consecutive cycles; commanded zero current and "
                "will keep retrying feedback: %s",
                consecutive_serial_failures, message.c_str());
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
            latch_fault(fault.str(), true);
          }
        } else {
          RCLCPP_ERROR(get_logger(), "servo control stopped: %s", message.c_str());
          latch_fault(message);
        }
      }
      publish_realtime_status_snapshot();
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
    const std::array<double, 4> & velocities = {}, bool streaming = false,
    SteadyTimePoint received_at = SteadyTimePoint{},
    const std::array<double, 4> & accelerations = {})
  {
    if (fault_latched_.load()) {
      throw std::runtime_error("ear fault is latched; send reset before enabling torque");
    }
    const bool needs_arm = !armed_.load();
    std::array<ServoState, 4> states{};
    if (needs_arm) {
      states = read_all();
    }
    if (needs_arm) {
      states_ = states;
      ++feedback_sequence_;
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
      trajectory_goal_[i].speed_deg_s = streaming ?
        (setpoint_velocity_limit_enabled_ ? clamp(
          velocities[i], -max_setpoint_velocity_deg_s_, max_setpoint_velocity_deg_s_) :
        velocities[i]) : 0.0;
      trajectory_goal_[i].acceleration_deg_s2 = streaming ?
        (setpoint_acceleration_limit_enabled_ ? clamp(
          accelerations[i],
          -max_setpoint_acceleration_deg_s2_, max_setpoint_acceleration_deg_s2_) :
        accelerations[i]) : 0.0;
    }
    const auto accepted_at = std::chrono::steady_clock::now();
    if (!streaming || needs_arm || startup_homing_.load()) {
      trajectory_started_at_ = accepted_at;
    }
    last_target_at_ = accepted_at;
    last_target_applied_ns_.store(steady_time_ns(accepted_at));
    if (received_at == SteadyTimePoint{}) {
      received_at = accepted_at;
    }
    last_target_received_ns_.store(steady_time_ns(received_at));
    if (needs_arm) {
      last_setpoint_update_at_ = accepted_at;
    }
    trajectory_duration_ = duration;
    streaming_target_active_ = streaming;
    stream_timeout_decelerating_ = false;
    last_error_.clear();
    if (needs_arm) {
      arm();
    }
  }

  bool enqueue_mailbox_command_locked(MailboxCommand command)
  {
    const std::size_t head = mailbox_head_.load(std::memory_order_relaxed);
    const std::size_t next = (head + 1) % kMailboxCapacity;
    if (next == mailbox_tail_.load(std::memory_order_acquire)) {
      mailbox_commands_dropped_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    command_mailbox_[head] = std::move(command);
    mailbox_head_.store(next, std::memory_order_release);
    return true;
  }

  bool enqueue_control_command(MailboxCommand command)
  {
    std::lock_guard<std::mutex> producer_lock(command_mailbox_producer_mutex_);
    return enqueue_mailbox_command_locked(std::move(command));
  }

  bool dequeue_mailbox_command(MailboxCommand & command)
  {
    const std::size_t tail = mailbox_tail_.load(std::memory_order_relaxed);
    if (tail == mailbox_head_.load(std::memory_order_acquire)) {
      return false;
    }
    command = std::move(command_mailbox_[tail]);
    mailbox_tail_.store((tail + 1) % kMailboxCapacity, std::memory_order_release);
    return true;
  }

  void apply_target_command(const MailboxCommand & mailbox_command)
  {
    const auto & command = mailbox_command.target;
    if (auto_recovery_pending_.load() || fault_latched_.load() ||
      serial_recovery_hold_active_.load() ||
      (startup_sync_required_ && !startup_home_complete_.load()) ||
      startup_homing_.load())
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "discard queued ear target because a safety/recovery state currently owns control");
      return;
    }
    accept_target(
      command.positions, command.duration, command.velocities, command.streaming,
      mailbox_command.received_at, command.accelerations);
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
      RCLCPP_WARN(get_logger(), "first live Agent ear target applied; watchdog enabled");
    }
  }

  void execute_reset_command()
  {
    cancel_auto_recovery();
    safe_stop();
    const auto states = read_all();
    clear_axis_protections();
    states_ = states;
    ++feedback_sequence_;
    last_error_.clear();
    mode_ = "IDLE";
    fault_latched_.store(false);
    auto_recovery_attempt_count_.store(0);
    startup_home_complete_.store(!startup_sync_required_);
    startup_home_retry_count_.store(0);
    startup_home_retry_active_.store(false);
    live_agent_target_received_.store(false);
    RCLCPP_WARN(get_logger(), "ear fault reset; waiting for explicit startup_home");
  }

  void execute_hold_command()
  {
    if (fault_latched_.load() ||
      (startup_sync_required_ && !startup_home_complete_.load()))
    {
      RCLCPP_ERROR(
        get_logger(), "hold refused until fault is reset and startup_home completes");
      return;
    }
    const auto states = read_all();
    std::array<double, 4> values{};
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = states[i].angle_deg;
    }
    accept_target(values, 0.05);
  }

  void process_mailbox_commands()
  {
    if (mailbox_overflow_stop_requested_.exchange(false)) {
      mailbox_tail_.store(
        mailbox_head_.load(std::memory_order_acquire), std::memory_order_release);
      cancel_auto_recovery();
      safe_stop();
      last_error_ = "control command mailbox overflow; servos stopped";
      mode_ = "ERROR";
      fault_latched_.store(true);
      RCLCPP_ERROR(get_logger(), "%s", last_error_.c_str());
    }

    MailboxCommand command;
    std::size_t processed = 0;
    while (processed < kMailboxCapacity && dequeue_mailbox_command(command)) {
      try {
        switch (command.type) {
          case MailboxCommandType::kTarget:
            apply_target_command(command);
            break;
          case MailboxCommandType::kStop:
            cancel_auto_recovery();
            safe_stop();
            break;
          case MailboxCommandType::kReset:
            execute_reset_command();
            break;
          case MailboxCommandType::kStartupHome:
            start_startup_home(command.duration);
            break;
          case MailboxCommandType::kHold:
            execute_hold_command();
            break;
        }
        mailbox_commands_applied_.fetch_add(1, std::memory_order_relaxed);
      } catch (const std::exception & error) {
        latch_fault(error.what());
        RCLCPP_ERROR(
          get_logger(), "mailbox command failed and fault latched: %s", error.what());
      }
      ++processed;
    }
  }

  void handle_target(const std::string & text)
  {
    if (auto_recovery_pending_.load()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ignore Agent ear targets while automatic recovery is waiting for DM health and "
        "servo communication");
      return;
    }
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
    const auto raw_values = command.positions;
    command.positions = scale_and_limit_agent_target(command.positions);
    for (double & velocity : command.velocities) {
      velocity *= agent_target_amplitude_scale_;
    }
    const auto received_at = std::chrono::steady_clock::now();
    bool new_stream_epoch = false;
    {
      // Multiple non-real-time producers (ROS executor and optional keyboard)
      // serialize only with each other. control_thread_ never takes this mutex.
      std::lock_guard<std::mutex> producer_lock(command_mailbox_producer_mutex_);
      const double previous_target_age = std::chrono::duration<double>(
        received_at - last_ingress_target_at_).count();
      new_stream_epoch = command.streaming && ingress_stream_sequence_received_ &&
        command.sequence <= ingress_stream_sequence_ &&
        command.source_timestamp_ns > ingress_stream_source_timestamp_ns_ &&
        previous_target_age > 0.1;
      if (command.streaming && ingress_stream_sequence_received_ &&
        command.sequence <= ingress_stream_sequence_ && !new_stream_epoch)
      {
        RCLCPP_WARN_STREAM_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "ignore stale ear stream sequence=" << command.sequence <<
            " last_ingress=" << ingress_stream_sequence_);
        return;
      }
      MailboxCommand mailbox_command;
      mailbox_command.type = MailboxCommandType::kTarget;
      mailbox_command.target = command;
      mailbox_command.received_at = received_at;
      if (!enqueue_mailbox_command_locked(std::move(mailbox_command))) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "ear target mailbox full; newest target dropped without blocking control thread");
        return;
      }
      last_ingress_target_at_ = received_at;
      if (command.streaming) {
        ingress_stream_sequence_received_ = true;
        ingress_stream_sequence_ = command.sequence;
        ingress_stream_source_timestamp_ns_ = command.source_timestamp_ns;
      }
    }
    if (new_stream_epoch) {
      RCLCPP_WARN_STREAM(
        get_logger(), "ear target stream restarted; queued new sequence epoch=" <<
          command.sequence);
    }
    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), target_log_period_ms_,
      "queued target LRoll=%.2f LPitch=%.2f RRoll=%.2f RPitch=%.2f duration=%.2f "
      "raw_LRoll=%.2f raw_LPitch=%.2f raw_RRoll=%.2f raw_RPitch=%.2f",
      command.positions[0], command.positions[1], command.positions[2], command.positions[3],
      command.duration, raw_values[0], raw_values[1], raw_values[2], raw_values[3]);
  }

  void handle_command(const std::string & text)
  {
    if (text == "status") {
      publish_status();
      return;
    }
    if (text != "stop" && text != "off" && text != "reset" &&
      text.rfind("startup_home", 0) != 0 && text != "hold" && text != "on" &&
      text != "start")
    {
      handle_target(text);
      return;
    }

    MailboxCommand command;
    command.received_at = std::chrono::steady_clock::now();
    if (text == "stop" || text == "off") {
      command.type = MailboxCommandType::kStop;
    } else if (text == "reset") {
      command.type = MailboxCommandType::kReset;
    } else if (text.rfind("startup_home", 0) == 0) {
      std::istringstream stream(text);
      std::string operation;
      command.duration = startup_home_duration_seconds_;
      stream >> operation >> command.duration;
      command.type = MailboxCommandType::kStartupHome;
    } else {
      command.type = MailboxCommandType::kHold;
    }
    if (!enqueue_control_command(std::move(command))) {
      // Losing a discrete safety/state transition is unsafe. Request a stop via
      // an independent atomic path that the control owner checks next cycle.
      mailbox_overflow_stop_requested_.store(true);
      RCLCPP_ERROR(
        get_logger(), "ear control mailbox full; requested fail-safe stop");
    }
  }

  EarStatusSnapshot make_realtime_status_snapshot() const
  {
    EarStatusSnapshot snapshot;
    snapshot.steady_timestamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
    snapshot.feedback_sequence = feedback_sequence_;
    snapshot.mode = mode_;
    snapshot.last_error = last_error_;
    snapshot.states = states_;
    snapshot.setpoints = setpoints_;
    snapshot.currents = currents_;
    snapshot.current_limited = current_limit_active_status_;
    snapshot.protection = axis_protection_status_;
    snapshot.fault_reason = axis_fault_reason_;
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      snapshot.faulted[i] = axis_faulted_[i].load();
    }
    snapshot.armed = armed_.load();
    snapshot.fault_latched = fault_latched_.load();
    snapshot.auto_recovery_pending = auto_recovery_pending_.load();
    snapshot.auto_recovery_homing = auto_recovery_homing_.load();
    snapshot.auto_recovery_attempts = auto_recovery_attempt_count_.load();
    snapshot.serial_recovery_hold = serial_recovery_hold_active_.load();
    snapshot.startup_home_complete = startup_home_complete_.load();
    snapshot.stream_sequence = last_stream_sequence_;
    snapshot.source_timestamp_ns = last_stream_source_timestamp_ns_;
    snapshot.action = last_stream_action_;
    snapshot.phase = last_stream_phase_;
    snapshot.frame = last_stream_frame_;
    snapshot.mailbox_commands_applied =
      mailbox_commands_applied_.load(std::memory_order_relaxed);
    snapshot.mailbox_commands_dropped =
      mailbox_commands_dropped_.load(std::memory_order_relaxed);
    snapshot.status_snapshots_dropped =
      status_snapshots_dropped_.load(std::memory_order_relaxed);
    return snapshot;
  }

  void initialize_status_buffers()
  {
    const auto snapshot = make_realtime_status_snapshot();
    status_buffers_[0] = snapshot;
    status_buffers_[1] = snapshot;
    published_status_buffer_.store(0, std::memory_order_seq_cst);
  }

  void publish_realtime_status_snapshot()
  {
    const unsigned int published =
      published_status_buffer_.load(std::memory_order_seq_cst);
    const unsigned int writable = 1U - published;
    if (status_buffer_readers_[writable].load(std::memory_order_seq_cst) != 0U) {
      // A non-real-time reader is late. Keep the previous public snapshot and
      // never wait in the control thread.
      status_snapshots_dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    status_buffers_[writable] = make_realtime_status_snapshot();
    published_status_buffer_.store(writable, std::memory_order_seq_cst);
  }

  EarStatusSnapshot capture_status_snapshot()
  {
    for (;;) {
      const unsigned int published =
        published_status_buffer_.load(std::memory_order_seq_cst);
      status_buffer_readers_[published].fetch_add(1, std::memory_order_seq_cst);
      if (published == published_status_buffer_.load(std::memory_order_seq_cst)) {
        EarStatusSnapshot snapshot = status_buffers_[published];
        status_buffer_readers_[published].fetch_sub(1, std::memory_order_seq_cst);
        return snapshot;
      }
      status_buffer_readers_[published].fetch_sub(1, std::memory_order_seq_cst);
    }
  }

  void print_torque_feedback()
  {
    if (!print_torque_feedback_) {
      return;
    }
    const auto snapshot = capture_status_snapshot();
    std::ostringstream stream;
    int feedback_abs_sum = 0;
    stream << "[servo-torque] mode=" << snapshot.mode << " armed=" <<
      (snapshot.armed ? "true" : "false") << " feedback_current_raw";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=";
      if (axes_[i].enabled) {
        stream << snapshot.states[i].present_current;
        feedback_abs_sum += std::abs(snapshot.states[i].present_current);
      } else {
        stream << "disabled";
      }
    }
    stream << " command_current_raw";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=";
      if (axes_[i].enabled) {
        stream << snapshot.currents[i];
      } else {
        stream << "disabled";
      }
    }
    stream << " temperature_c";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=";
      if (axes_[i].enabled) {
        stream << snapshot.states[i].temperature_c;
      } else {
        stream << "disabled";
      }
    }
    stream << " protection";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=" << snapshot.protection[i];
    }
    stream << " current_limited";
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      stream << " " << axes_[i].name << "=" <<
        (snapshot.current_limited[i] ? "true" : "false");
    }
    stream << " feedback_abs_sum=" << feedback_abs_sum;
    std::cout << stream.str() << std::endl;
  }

  void publish_status()
  {
    const auto snapshot = capture_status_snapshot();
    std_msgs::msg::String message;
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(2) << "mode=" << snapshot.mode <<
      " port=" << port_ <<
      " armed=" << (snapshot.armed ? "true" : "false") <<
      " fault_latched=" << (snapshot.fault_latched ? "true" : "false") <<
      " auto_recovery_pending=" <<
      (snapshot.auto_recovery_pending ? "true" : "false") <<
      " auto_recovery_homing=" <<
      (snapshot.auto_recovery_homing ? "true" : "false") <<
      " auto_recovery_attempts=" << snapshot.auto_recovery_attempts <<
      " serial_recovery_hold=" <<
      (snapshot.serial_recovery_hold ? "true" : "false") <<
      " startup_home_complete=" << (snapshot.startup_home_complete ? "true" : "false") <<
      " steady_timestamp_ns=" << snapshot.steady_timestamp_ns <<
      " feedback_sequence=" << snapshot.feedback_sequence <<
      " stream_sequence=" << snapshot.stream_sequence <<
      " source_timestamp_ns=" << snapshot.source_timestamp_ns <<
      " action=" << snapshot.action << " phase=" << snapshot.phase <<
      " frame=" << snapshot.frame <<
      " mailbox_applied=" << snapshot.mailbox_commands_applied <<
      " mailbox_dropped=" << snapshot.mailbox_commands_dropped <<
      " status_snapshot_dropped=" << snapshot.status_snapshots_dropped;
    for (std::size_t i = 0; i < axes_.size(); ++i) {
      if (axes_[i].enabled) {
        stream << " " << axes_[i].name << "_target=" << snapshot.setpoints[i].angle_deg <<
          " " << axes_[i].name << "_target_velocity=" << snapshot.setpoints[i].speed_deg_s <<
          " " << axes_[i].name << "_target_acceleration=" <<
          snapshot.setpoints[i].acceleration_deg_s2 <<
          " " << axes_[i].name << "_position=" << snapshot.states[i].angle_deg <<
          " " << axes_[i].name << "_current=" << snapshot.currents[i] <<
          " " << axes_[i].name << "_command_current_ma=" << snapshot.currents[i] <<
          " " << axes_[i].name << "_feedback_current_ma=" <<
          snapshot.states[i].present_current <<
          " " << axes_[i].name << "_temperature_c=" << snapshot.states[i].temperature_c <<
          " " << axes_[i].name << "_current_limited=" <<
          (snapshot.current_limited[i] ? "true" : "false") <<
          " " << axes_[i].name << "_protection=" << snapshot.protection[i] <<
          " " << axes_[i].name << "_faulted=" <<
          (snapshot.faulted[i] ? "true" : "false");
        if (!snapshot.fault_reason[i].empty()) {
          stream << " " << axes_[i].name << "_fault_reason=" << snapshot.fault_reason[i];
        }
      } else {
        stream << " " << axes_[i].name << "=disabled";
      }
    }
    if (!snapshot.last_error.empty()) {stream << " error=" << snapshot.last_error;}
    message.data = stream.str();
    status_pub_->publish(message);
    if (print_positions_) {
      RCLCPP_INFO(
        get_logger(),
        "positions: LRoll=%.2fdeg(raw=%d) LPitch=%.2fdeg(raw=%d) "
        "RRoll=%.2fdeg(raw=%d) RPitch=%.2fdeg(raw=%d)",
        snapshot.states[0].angle_deg, snapshot.states[0].position,
        snapshot.states[1].angle_deg, snapshot.states[1].position,
        snapshot.states[2].angle_deg, snapshot.states[2].position,
        snapshot.states[3].angle_deg, snapshot.states[3].position);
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
  int runtime_feedback_timeout_ms_{10};
  int serial_zero_current_after_failures_{2};
  double serial_loss_disable_seconds_{5.0};
  bool auto_recovery_enabled_{true};
  double auto_recovery_retry_seconds_{2.0};
  double auto_recovery_home_duration_seconds_{3.0};
  std::string dm_state_topic_{"/body_motors/state"};
  double dm_feedback_timeout_seconds_{1.0};
  double control_rate_hz_{50.0};
  int control_fifo_priority_{60};
  int realtime_cpu_{1};
  double transition_seconds_{0.05};
  double agent_target_amplitude_scale_{1.0};
  double max_setpoint_velocity_deg_s_{120.0};
  double max_setpoint_acceleration_deg_s2_{600.0};
  bool setpoint_velocity_limit_enabled_{false};
  bool setpoint_acceleration_limit_enabled_{false};
  double stream_correction_tau_seconds_{0.05};
  double limit_margin_deg_{3.0};
  int position_slack_{0};
  double limit_recovery_margin_deg_{3.0};
  double limit_recovery_timeout_seconds_{0.7};
  int limit_recovery_current_raw_{250};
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
  bool enable_hard_overcurrent_protection_{true};
  int hard_overcurrent_threshold_raw_{700};
  double hard_overcurrent_duration_seconds_{0.25};
  bool enable_temperature_protection_{true};
  int temperature_derate_c_{70};
  int temperature_derate_current_raw_{350};
  int temperature_hold_c_{75};
  int temperature_hold_current_raw_{200};
  int temperature_disable_c_{78};
  int temperature_resume_c_{65};
  double temperature_resume_hold_seconds_{30.0};
  int startup_home_max_current_raw_{900};
  int startup_home_retry_max_current_raw_{900};
  double command_timeout_seconds_{1.5};
  bool open_control_terminal_{true};
  std::string target_topic_;
  std::string command_topic_;
  std::string status_topic_;
  int status_period_ms_{200};
  bool latency_recording_enabled_{false};
  std::string latency_csv_path_{"/tmp/ear_servo_latency.csv"};
  std::size_t latency_max_samples_{200000};
  std::vector<ControlCycleTiming> latency_samples_;
  std::size_t latency_dropped_samples_{0};
  uint64_t latency_sequence_{0};
  std::atomic<int64_t> last_target_received_ns_{0};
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
  std::atomic<bool> auto_recovery_pending_{false};
  std::atomic<bool> auto_recovery_homing_{false};
  std::atomic<int> auto_recovery_attempt_count_{0};
  std::atomic<int64_t> next_auto_recovery_attempt_ns_{0};
  std::atomic<bool> live_agent_target_received_{false};
  std::atomic<bool> serial_recovery_hold_active_{false};
  std::atomic<bool> serial_hold_resume_startup_home_{false};
  std::chrono::steady_clock::time_point startup_home_complete_at_{
    std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point startup_home_until_{std::chrono::steady_clock::now()};
  std::array<double, 4> startup_neutral_targets_{};
  std::unique_ptr<HlsSerialBus> bus_;
  rclcpp::Subscription<msg::BodyMotorState>::SharedPtr dm_state_sub_;
  DmHealthSnapshot dm_ingress_snapshot_{};
  DmHealthSnapshot control_dm_snapshot_{};
  std::array<DmHealthSnapshot, 2> dm_buffers_{};
  std::array<std::atomic<unsigned int>, 2> dm_buffer_readers_{};
  std::atomic<unsigned int> published_dm_buffer_{0};
  std::atomic<bool> running_{true};
  std::atomic<bool> armed_{false};
  std::thread control_thread_;
  std::thread keyboard_thread_;
  std::string fifo_path_;
  // ROS/keyboard producers serialize only with each other. The real-time
  // consumer reads this bounded SPSC view with atomic indices and no mutex.
  std::mutex command_mailbox_producer_mutex_;
  std::array<MailboxCommand, kMailboxCapacity> command_mailbox_{};
  std::atomic<std::size_t> mailbox_head_{0};
  std::atomic<std::size_t> mailbox_tail_{0};
  std::atomic<bool> mailbox_overflow_stop_requested_{false};
  std::atomic<uint64_t> mailbox_commands_applied_{0};
  std::atomic<uint64_t> mailbox_commands_dropped_{0};
  bool ingress_stream_sequence_received_{false};
  uint64_t ingress_stream_sequence_{0};
  uint64_t ingress_stream_source_timestamp_ns_{0};
  SteadyTimePoint last_ingress_target_at_{std::chrono::steady_clock::now()};
  // Real-time writer/non-real-time reader double buffer. A busy old buffer
  // causes a dropped monitoring snapshot, never a control-thread wait.
  std::array<EarStatusSnapshot, 2> status_buffers_{};
  std::array<std::atomic<unsigned int>, 2> status_buffer_readers_{};
  std::atomic<unsigned int> published_status_buffer_{0};
  std::atomic<uint64_t> status_snapshots_dropped_{0};
  std::string mode_{"IDLE"};
  std::string last_error_;
  std::array<ServoState, 4> states_{};
  std::array<Setpoint, 4> setpoints_{};
  std::array<Setpoint, 4> trajectory_start_{};
  std::array<Setpoint, 4> trajectory_goal_{};
  std::array<bool, 4> overcurrent_condition_active_{};
  std::array<std::chrono::steady_clock::time_point, 4> overcurrent_condition_since_{};
  std::array<bool, 4> hard_overcurrent_condition_active_{};
  std::array<std::chrono::steady_clock::time_point, 4> hard_overcurrent_condition_since_{};
  std::array<bool, 4> current_limit_active_{};
  std::array<bool, 4> current_limit_active_status_{};
  std::array<bool, 4> overcurrent_hold_active_{};
  std::array<Setpoint, 4> overcurrent_hold_setpoints_{};
  std::array<bool, 4> limit_recovery_active_{};
  std::array<std::chrono::steady_clock::time_point, 4> limit_recovery_since_{};
  std::array<Setpoint, 4> limit_recovery_setpoints_{};
  std::array<bool, 4> thermal_derated_{};
  std::array<bool, 4> thermal_hold_active_{};
  std::array<std::chrono::steady_clock::time_point, 4> thermal_below_resume_since_{};
  std::array<Setpoint, 4> thermal_hold_setpoints_{};
  std::array<std::atomic<bool>, 4> axis_faulted_{};
  std::array<std::string, 4> axis_protection_status_{};
  std::array<std::string, 4> axis_fault_reason_{};
  std::chrono::steady_clock::time_point trajectory_started_at_{std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point last_setpoint_update_at_{
    std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point last_target_at_{std::chrono::steady_clock::now()};
  std::atomic<int64_t> last_target_applied_ns_{0};
  double trajectory_duration_{1.0};
  bool streaming_target_active_{false};
  bool stream_timeout_decelerating_{false};
  bool stream_sequence_received_{false};
  uint64_t last_stream_sequence_{0};
  uint64_t feedback_sequence_{0};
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
