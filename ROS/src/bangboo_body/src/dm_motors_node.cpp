// Copyright 2026 zero
// Licensed under the Apache License, Version 2.0.

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/error.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include "bangboo_body/msg/body_motor_command.hpp"
#include "bangboo_body/msg/body_motor_control.hpp"
#include "bangboo_body/msg/body_motor_state.hpp"

namespace bangboo_body
{
namespace
{
struct MotorLimits
{
  float p_min, p_max, v_min, v_max, kp_min, kp_max, kd_min, kd_max, t_min, t_max;
};

struct MitCommand
{
  float position{0.0F}, velocity{0.0F}, kp{0.0F}, kd{0.0F}, torque{0.0F};
};

struct MotorFeedback
{
  uint8_t id{0}, state{0};
  float position{0.0F}, velocity{0.0F}, torque{0.0F};
  float mos_temperature{0.0F}, coil_temperature{0.0F};
};

const std::map<std::string, MotorLimits> & motor_limit_table()
{
  static const std::map<std::string, MotorLimits> limits = {
    {"DM4310", {-3.1451926F, 3.1415926F, -30.0F, 30.0F, 0.0F, 500.0F, 0.0F, 5.0F, -10.0F, 10.0F}},
    {"DM4340", {-3.1451926F, 3.1415926F, -10.0F, 10.0F, 0.0F, 500.0F, 0.0F, 5.0F, -28.0F, 28.0F}},
    {"DM8009", {-3.141593F, 3.141593F, -45.0F, 45.0F, 0.0F, 500.0F, 0.0F, 5.0F, -54.0F, 54.0F}},
    {"DM3507", {-12.566F, 12.566F, -100.0F, 100.0F, 0.0F, 500.0F, 0.0F, 5.0F, -5.0F, 5.0F}},
  };
  return limits;
}

uint16_t float_to_uint(float value, float min_value, float max_value, int bits)
{
  const auto clamped = std::clamp(value, min_value, max_value);
  return static_cast<uint16_t>(std::lround(
    (clamped - min_value) * static_cast<float>((1U << bits) - 1U) / (max_value - min_value)));
}

float uint_to_float(uint16_t value, float min_value, float max_value, int bits)
{
  return static_cast<float>(value) * (max_value - min_value) /
         static_cast<float>((1U << bits) - 1U) + min_value;
}

std::array<uint8_t, 8> pack_mit_frame(const MitCommand & command, const MotorLimits & limits)
{
  const auto p = float_to_uint(command.position, limits.p_min, limits.p_max, 16);
  const auto v = float_to_uint(command.velocity, limits.v_min, limits.v_max, 12);
  const auto kp = float_to_uint(command.kp, limits.kp_min, limits.kp_max, 12);
  const auto kd = float_to_uint(command.kd, limits.kd_min, limits.kd_max, 12);
  const auto t = float_to_uint(command.torque, limits.t_min, limits.t_max, 12);
  return {static_cast<uint8_t>(p >> 8), static_cast<uint8_t>(p), static_cast<uint8_t>(v >> 4),
    static_cast<uint8_t>(((v & 0x0F) << 4) | (kp >> 8)), static_cast<uint8_t>(kp),
    static_cast<uint8_t>(kd >> 4), static_cast<uint8_t>(((kd & 0x0F) << 4) | (t >> 8)),
    static_cast<uint8_t>(t)};
}

std::array<uint8_t, 8> special_frame(uint8_t command)
{
  return {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, command};
}

MotorFeedback unpack_feedback(const can_frame & frame, const MotorLimits & limits)
{
  MotorFeedback result;
  result.id = frame.data[0] & 0x0F;
  result.state = frame.data[0] >> 4;
  const auto p = static_cast<uint16_t>((frame.data[1] << 8) | frame.data[2]);
  const auto v = static_cast<uint16_t>((frame.data[3] << 4) | (frame.data[4] >> 4));
  const auto t = static_cast<uint16_t>(((frame.data[4] & 0x0F) << 8) | frame.data[5]);
  result.position = uint_to_float(p, limits.p_min, limits.p_max, 16);
  result.velocity = uint_to_float(v, limits.v_min, limits.v_max, 12);
  result.torque = uint_to_float(t, limits.t_min, limits.t_max, 12);
  result.mos_temperature = frame.data[6];
  result.coil_temperature = frame.data[7];
  return result;
}
}  // namespace

class DmMotorsNode : public rclcpp::Node
{
  struct Axis
  {
    std::string name, model;
    MotorLimits limits{};
    uint32_t motor_id{0}, master_id{0};
    MitCommand command;
    bool continuous{false};
    MotorFeedback feedback;
    rclcpp::Time feedback_stamp{0, 0, RCL_ROS_TIME};
    bool has_feedback{false};
    bool connected{false};
    std::mutex mutex;
  };

public:
  DmMotorsNode()
  : Node("dm_motors_node")
  {
    interface_name_ = declare_parameter<std::string>("can_interface", "can0");
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 150.0);
    can_rx_fifo_priority_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("can_rx_fifo_priority", 80), 1, 99));
    control_fifo_priority_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("control_fifo_priority", 70), 1, 99));
    socket_buffer_bytes_ = declare_parameter<int>("socket_buffer_bytes", 1048576);
    command_topic_ = declare_parameter<std::string>("command_topic", "/body_motors/command");
    control_topic_ = declare_parameter<std::string>("control_topic", "/body_motors/control");
    state_topic_ = declare_parameter<std::string>("state_topic", "/body_motors/state");
    feedback_timeout_ms_ = declare_parameter<int>("feedback_timeout_ms", 1000);
    startup_probe_wait_ms_ = declare_parameter<int>("startup_probe_wait_ms", 200);
    configure_axis(axes_[0], "yaw", 3, 19);
    configure_axis(axes_[1], "roll", 2, 18);
    configure_axis(axes_[2], "pitch", 1, 17);
    state_pub_ = create_publisher<msg::BodyMotorState>(state_topic_, rclcpp::SensorDataQoS());
    command_sub_ = create_subscription<msg::BodyMotorCommand>(command_topic_, rclcpp::QoS(10),
      [this](msg::BodyMotorCommand::ConstSharedPtr message) {handle_command(*message);});
    control_sub_ = create_subscription<msg::BodyMotorControl>(control_topic_, rclcpp::QoS(10),
      [this](msg::BodyMotorControl::ConstSharedPtr message) {handle_control(*message);});
    open_socket();
    running_.store(true);
    rx_thread_ = std::thread([this]() {receive_loop();});
    auto_initialize();
    control_thread_ = std::thread([this]() {control_loop();});
    RCLCPP_INFO(get_logger(),
      "unified DM motor node ready: interface=%s axes=3 control_rate=%.1fHz direct_socketcan=true",
      interface_name_.c_str(), control_rate_hz_);
  }

  ~DmMotorsNode() override
  {
    running_.store(false);
    if (control_thread_.joinable()) {
      control_thread_.join();
    }
    disable_all_motors();
    if (socket_fd_ >= 0) {
      shutdown(socket_fd_, SHUT_RDWR);
    }
    if (rx_thread_.joinable()) {
      rx_thread_.join();
    }
    if (socket_fd_ >= 0) {
      close(socket_fd_);
    }
  }

private:
  void auto_initialize()
  {
    RCLCPP_INFO(get_logger(),
      "probing configured DM motors: zero-gain MIT -> enable -> zero-gain MIT");
    const MitCommand probe{};
    for (auto & axis : axes_) {
      // Clear any MIT gains/torque retained by the drive before enabling it,
      // then overwrite them once more immediately after the enable frame.
      transmit(axis.motor_id, pack_mit_frame(probe, axis.limits));
      transmit(axis.motor_id, special_frame(0xFC));
      transmit(axis.motor_id, pack_mit_frame(probe, axis.limits));
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(startup_probe_wait_ms_));

    size_t online_count = 0;
    {
      std::lock_guard<std::mutex> command_lock(command_mutex_);
      for (auto & axis : axes_) {
        std::lock_guard<std::mutex> feedback_lock(axis.mutex);
        axis.connected = axis.has_feedback;
        axis.command = probe;
        axis.continuous = axis.connected;
        if (axis.connected) {
          ++online_count;
          RCLCPP_INFO(get_logger(), "motor %s id=%u is online and enabled", axis.name.c_str(),
            axis.motor_id);
        } else {
          RCLCPP_WARN(get_logger(), "motor %s id=%u did not respond and is masked offline",
            axis.name.c_str(), axis.motor_id);
        }
      }
    }
    RCLCPP_INFO(get_logger(), "DM motor initialization complete: %zu/%zu online",
      online_count, axes_.size());
  }

  void disable_all_motors()
  {
    if (socket_fd_ < 0) {
      return;
    }
    std::lock_guard<std::mutex> command_lock(command_mutex_);
    for (auto & axis : axes_) {
      bool connected = false;
      {
        std::lock_guard<std::mutex> feedback_lock(axis.mutex);
        connected = axis.connected;
      }
      axis.continuous = false;
      if (connected) {
        transmit(axis.motor_id, special_frame(0xFD));
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  void configure_axis(Axis & axis, const std::string & name, int motor_id, int master_id)
  {
    axis.name = name;
    axis.model = declare_parameter<std::string>(name + ".motor_model", "DM3507");
    const auto limits = motor_limit_table().find(axis.model);
    if (limits == motor_limit_table().end()) {
      throw std::invalid_argument("unsupported motor model: " + axis.model);
    }
    axis.limits = limits->second;
    axis.motor_id = declare_parameter<int>(name + ".motor_can_id", motor_id);
    axis.master_id = declare_parameter<int>(name + ".master_id", master_id);
  }

  void open_socket()
  {
    socket_fd_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (socket_fd_ < 0) {
      throw std::runtime_error("socket(PF_CAN): " + std::string(std::strerror(errno)));
    }
    if (setsockopt(socket_fd_, SOL_SOCKET, SO_SNDBUF, &socket_buffer_bytes_, sizeof(int)) < 0 ||
      setsockopt(socket_fd_, SOL_SOCKET, SO_RCVBUF, &socket_buffer_bytes_, sizeof(int)) < 0)
    {
      throw std::runtime_error("setsockopt CAN buffers: " + std::string(std::strerror(errno)));
    }
    const can_err_mask_t error_mask = CAN_ERR_MASK;
    if (setsockopt(
        socket_fd_, SOL_CAN_RAW, CAN_RAW_ERR_FILTER, &error_mask, sizeof(error_mask)) < 0)
    {
      throw std::runtime_error("setsockopt CAN error filter: " + std::string(std::strerror(errno)));
    }
    std::array<can_filter, 3> filters{};
    for (size_t i = 0; i < axes_.size(); ++i) {
      filters[i].can_id = axes_[i].master_id;
      filters[i].can_mask = CAN_SFF_MASK;
    }
    if (setsockopt(socket_fd_, SOL_CAN_RAW, CAN_RAW_FILTER, filters.data(), sizeof(filters)) < 0) {
      throw std::runtime_error("setsockopt CAN filters: " + std::string(std::strerror(errno)));
    }
    ifreq request{};
    std::strncpy(request.ifr_name, interface_name_.c_str(), IFNAMSIZ - 1);
    if (ioctl(socket_fd_, SIOCGIFINDEX, &request) < 0) {
      throw std::runtime_error("unknown CAN interface " + interface_name_);
    }
    sockaddr_can address{};
    address.can_family = AF_CAN;
    address.can_ifindex = request.ifr_ifindex;
    if (bind(socket_fd_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0) {
      throw std::runtime_error(
              "bind " + interface_name_ + ": " + std::string(std::strerror(errno)));
    }
    const int flags = fcntl(socket_fd_, F_GETFL, 0);
    if (flags < 0 || fcntl(socket_fd_, F_SETFL, flags | O_NONBLOCK) < 0) {
      throw std::runtime_error("set CAN socket nonblocking failed");
    }
  }

  void control_iteration()
  {
    std::array<MitCommand, 3> commands;
    std::array<bool, 3> continuous;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      for (size_t index = 0; index < axes_.size(); ++index) {
        commands[index] = axes_[index].command;
        continuous[index] = axes_[index].continuous;
      }
    }
    for (size_t index = 0; index < axes_.size(); ++index) {
      if (continuous[index]) {
        transmit(axes_[index].motor_id, pack_mit_frame(commands[index], axes_[index].limits));
      }
    }
    publish_state();
  }

  bool configure_realtime_thread(const char * name, int priority)
  {
    pthread_setname_np(pthread_self(), name);
    sched_param parameters{};
    parameters.sched_priority = priority;
    const int error = pthread_setschedparam(pthread_self(), SCHED_FIFO, &parameters);
    if (error != 0) {
      RCLCPP_ERROR(
        get_logger(), "%s could not enter SCHED_FIFO %d: %s",
        name, priority, std::strerror(error));
      return false;
    }
    RCLCPP_INFO(get_logger(), "%s uses SCHED_FIFO priority %d", name, priority);
    return true;
  }

  void control_loop()
  {
    configure_realtime_thread("dm_control", control_fifo_priority_);
    const auto period = std::chrono::duration<double>(
      1.0 / std::max(1.0, control_rate_hz_));
    auto next = std::chrono::steady_clock::now();
    while (running_.load()) {
      try {
        control_iteration();
      } catch (const std::exception & error) {
        RCLCPP_ERROR(get_logger(), "DM control iteration failed: %s", error.what());
      }
      next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      std::this_thread::sleep_until(next);
      if (std::chrono::steady_clock::now() > next + period) {
        next = std::chrono::steady_clock::now();
      }
    }
  }

  void transmit(uint32_t can_id, const std::array<uint8_t, 8> & data)
  {
    can_frame frame{};
    frame.can_id = can_id & CAN_SFF_MASK;
    frame.len = 8;
    std::copy(data.begin(), data.end(), frame.data);
    const auto written = write(socket_fd_, &frame, sizeof(frame));
    if (written == static_cast<ssize_t>(sizeof(frame))) {
      tx_count_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS) {
      const auto drops = tx_drop_count_.fetch_add(1, std::memory_order_relaxed) + 1;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "CAN TX full: dropped newest frame; total_drops=%lu", drops);
    } else {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
        "CAN write failed: %s", std::strerror(errno));
    }
  }

  void receive_loop()
  {
    configure_realtime_thread("dm_can_rx", can_rx_fifo_priority_);
    while (running_.load()) {
      pollfd descriptor{socket_fd_, POLLIN, 0};
      const int ready = poll(&descriptor, 1, 10);
      if (ready <= 0) {
        continue;
      }
      for (;;) {
        can_frame frame{};
        const auto length = read(socket_fd_, &frame, sizeof(frame));
        if (length < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
          break;
        }
        if (length != static_cast<ssize_t>(sizeof(frame))) {
          if (length < 0 && errno != EINTR) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
              "CAN read failed: %s", std::strerror(errno));
          }
          break;
        }
        if ((frame.can_id & CAN_ERR_FLAG) != 0) {
          const auto errors = can_error_count_.fetch_add(1, std::memory_order_relaxed) + 1;
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
            "CAN error frame id=0x%08X total=%lu", frame.can_id, errors);
          continue;
        }
        if (frame.len != 8 || (frame.can_id & (CAN_EFF_FLAG | CAN_RTR_FLAG)) != 0) {
          continue;
        }
        dispatch_feedback(frame);
      }
    }
  }

  void dispatch_feedback(const can_frame & frame)
  {
    const auto can_id = frame.can_id & CAN_SFF_MASK;
    for (auto & axis : axes_) {
      if (axis.master_id != can_id) {
        continue;
      }
      const auto feedback = unpack_feedback(frame, axis.limits);
      if (feedback.id != (axis.motor_id & 0x0F)) {
        return;
      }
      {
        std::lock_guard<std::mutex> lock(axis.mutex);
        axis.feedback = feedback;
        axis.feedback_stamp = now();
        axis.has_feedback = true;
        axis.connected = true;
      }
      rx_count_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }

  void handle_command(const msg::BodyMotorCommand & message)
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    for (size_t index = 0; index < axes_.size(); ++index) {
      if ((message.axis_mask & (1U << index)) == 0) {
        continue;
      }
      auto & axis = axes_[index];
      {
        std::lock_guard<std::mutex> feedback_lock(axis.mutex);
        if (!axis.connected) {
          continue;
        }
      }
      axis.command.position = static_cast<float>(message.position[index]);
      axis.command.velocity = static_cast<float>(message.velocity[index]);
      axis.command.kp = static_cast<float>(message.kp[index]);
      axis.command.kd = static_cast<float>(message.kd[index]);
      axis.command.torque = static_cast<float>(message.torque[index]);
      axis.continuous = true;
    }
    last_command_sequence_.store(message.sequence, std::memory_order_relaxed);
  }

  void handle_control(const msg::BodyMotorControl & message)
  {
    for (size_t index = 0; index < axes_.size(); ++index) {
      if ((message.axis_mask & (1U << index)) == 0) {
        continue;
      }
      auto & axis = axes_[index];
      {
        std::lock_guard<std::mutex> feedback_lock(axis.mutex);
        if (!axis.connected) {
          continue;
        }
      }
      if (message.command == msg::BodyMotorControl::ENABLE) {
        transmit(axis.motor_id, special_frame(0xFC));
      } else if (message.command == msg::BodyMotorControl::DISABLE) {
        {
          std::lock_guard<std::mutex> lock(command_mutex_);
          axis.continuous = false;
        }
        transmit(axis.motor_id, special_frame(0xFD));
      } else if (message.command == msg::BodyMotorControl::SAVE_ZERO) {
        transmit(axis.motor_id, special_frame(0xFE));
      } else if (message.command == msg::BodyMotorControl::CLEAR_ERROR) {
        transmit(axis.motor_id, special_frame(0xFB));
      } else {
        RCLCPP_WARN(get_logger(), "unknown motor control command: %u", message.command);
      }
    }
  }

  void publish_state()
  {
    msg::BodyMotorState message;
    message.header.stamp = now();
    message.sequence = state_sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
    const auto current_time = now();
    for (size_t index = 0; index < axes_.size(); ++index) {
      auto & axis = axes_[index];
      {
        std::lock_guard<std::mutex> lock(axis.mutex);
        message.online[index] = axis.has_feedback &&
          (current_time - axis.feedback_stamp).nanoseconds() <=
          static_cast<int64_t>(feedback_timeout_ms_) * 1000000LL;
        message.state[index] = axis.feedback.state;
        message.position[index] = axis.feedback.position;
        message.velocity[index] = axis.feedback.velocity;
        message.torque[index] = axis.feedback.torque;
        message.mos_temperature[index] = axis.feedback.mos_temperature;
        message.coil_temperature[index] = axis.feedback.coil_temperature;
        message.feedback_stamp[index] = axis.feedback_stamp;
      }
    }
    message.can_tx_count = tx_count_.load(std::memory_order_relaxed);
    message.can_rx_count = rx_count_.load(std::memory_order_relaxed);
    message.can_tx_drop_count = tx_drop_count_.load(std::memory_order_relaxed);
    message.can_error_count = can_error_count_.load(std::memory_order_relaxed);
    state_pub_->publish(message);
  }

  std::array<Axis, 3> axes_;
  std::mutex command_mutex_;
  std::string interface_name_;
  std::string command_topic_, control_topic_, state_topic_;
  double control_rate_hz_{150.0};
  int can_rx_fifo_priority_{80};
  int control_fifo_priority_{70};
  int socket_buffer_bytes_{1048576};
  int feedback_timeout_ms_{1000};
  int startup_probe_wait_ms_{200};
  int socket_fd_{-1};
  std::atomic_bool running_{false};
  std::atomic_uint64_t tx_count_{0}, rx_count_{0}, tx_drop_count_{0}, can_error_count_{0};
  std::atomic_uint64_t last_command_sequence_{0}, state_sequence_{0};
  std::thread rx_thread_;
  std::thread control_thread_;
  rclcpp::Publisher<msg::BodyMotorState>::SharedPtr state_pub_;
  rclcpp::Subscription<msg::BodyMotorCommand>::SharedPtr command_sub_;
  rclcpp::Subscription<msg::BodyMotorControl>::SharedPtr control_sub_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<bangboo_body::DmMotorsNode>();
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception & error) {
    std::cerr << "dm_motors_node failed: " << error.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
