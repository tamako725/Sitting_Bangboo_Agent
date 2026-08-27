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
#include <sys/mman.h>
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
  struct AxisFeedbackSnapshot
  {
    MotorFeedback feedback;
    int64_t feedback_stamp_ns{0};
    int64_t received_steady_ns{0};
    bool has_feedback{false};
  };

  struct FeedbackSnapshot
  {
    std::array<AxisFeedbackSnapshot, 3> axes{};
    std::array<uint64_t, 3> max_gap_ns{};
    std::array<uint64_t, 3> gap_over_50ms_count{};
    std::array<uint64_t, 3> gap_over_100ms_count{};
    std::array<uint64_t, 3> max_processing_delay_ns{};
    uint64_t generation{0};
  };

  struct CommandSnapshot
  {
    std::array<MitCommand, 3> commands{};
    std::array<bool, 3> continuous{};
    uint64_t generation{0};
  };

  struct Axis
  {
    std::string name, model;
    MotorLimits limits{};
    uint32_t motor_id{0}, master_id{0};
    std::atomic_bool connected{false};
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
      declare_parameter<int64_t>("control_fifo_priority", 79), 1, 99));
    realtime_cpu_ = static_cast<int>(declare_parameter<int64_t>("realtime_cpu", 0));
    lock_memory_ = declare_parameter<bool>("lock_memory", true);
    const int64_t online_cpus = static_cast<int64_t>(sysconf(_SC_NPROCESSORS_ONLN));
    if (realtime_cpu_ < 0 || online_cpus <= 0 || realtime_cpu_ >= online_cpus ||
      realtime_cpu_ >= CPU_SETSIZE)
    {
      throw std::runtime_error(
              "realtime_cpu must identify an online CPU; requested=" +
              std::to_string(realtime_cpu_) + " online=" + std::to_string(online_cpus));
    }
    socket_buffer_bytes_ = declare_parameter<int>("socket_buffer_bytes", 1048576);
    socket_priority_ = static_cast<int>(std::clamp<int64_t>(
      declare_parameter<int64_t>("socket_priority", 6), 0, 6));
    command_topic_ = declare_parameter<std::string>("command_topic", "/body_motors/command");
    control_topic_ = declare_parameter<std::string>("control_topic", "/body_motors/control");
    state_topic_ = declare_parameter<std::string>("state_topic", "/body_motors/state");
    feedback_timeout_ms_ = declare_parameter<int>("feedback_timeout_ms", 1000);
    startup_probe_wait_ms_ = declare_parameter<int>("startup_probe_wait_ms", 200);
    configure_axis(axes_[0], "yaw", 3, 19);
    configure_axis(axes_[1], "roll", 2, 18);
    configure_axis(axes_[2], "pitch", 1, 17);
    command_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    state_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions command_subscription_options;
    command_subscription_options.callback_group = command_callback_group_;
    state_pub_ = create_publisher<msg::BodyMotorState>(state_topic_, rclcpp::SensorDataQoS());
    command_sub_ = create_subscription<msg::BodyMotorCommand>(command_topic_, rclcpp::QoS(10),
      [this](msg::BodyMotorCommand::ConstSharedPtr message) {handle_command(*message);},
      command_subscription_options);
    control_sub_ = create_subscription<msg::BodyMotorControl>(control_topic_, rclcpp::QoS(10),
      [this](msg::BodyMotorControl::ConstSharedPtr message) {handle_control(*message);},
      command_subscription_options);
    initialize_realtime_buffers();
    const auto state_publish_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / std::max(1.0, control_rate_hz_)));
    state_timer_ = create_wall_timer(
      state_publish_period, [this]() {publish_state();}, state_callback_group_);
    open_socket();
    configure_memory_lock();
    running_.store(true);
    rx_thread_ = std::thread([this]() {receive_loop();});
    auto_initialize();
    control_thread_ = std::thread([this]() {control_loop();});
    RCLCPP_INFO(get_logger(),
      "unified DM motor node ready: interface=%s axes=3 control_rate=%.1fHz "
      "direct_socketcan=true socket_priority=%d",
      interface_name_.c_str(), control_rate_hz_, socket_priority_);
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
      std::lock_guard<std::mutex> producer_lock(command_producer_mutex_);
      for (size_t index = 0; index < axes_.size(); ++index) {
        auto & axis = axes_[index];
        command_ingress_.commands[index] = probe;
        command_ingress_.continuous[index] = axis.connected.load(std::memory_order_acquire);
        if (axis.connected.load(std::memory_order_acquire)) {
          ++online_count;
          RCLCPP_INFO(get_logger(), "motor %s id=%u is online and enabled", axis.name.c_str(),
            axis.motor_id);
        } else {
          RCLCPP_WARN(get_logger(), "motor %s id=%u did not respond and is masked offline",
            axis.name.c_str(), axis.motor_id);
        }
      }
      publish_command_snapshot_locked();
    }
    RCLCPP_INFO(get_logger(), "DM motor initialization complete: %zu/%zu online",
      online_count, axes_.size());
  }

  void disable_all_motors()
  {
    if (socket_fd_ < 0) {
      return;
    }
    {
      std::lock_guard<std::mutex> producer_lock(command_producer_mutex_);
      command_ingress_.continuous.fill(false);
      publish_command_snapshot_locked();
    }
    for (auto & axis : axes_) {
      if (axis.connected.load(std::memory_order_acquire)) {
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
    if (setsockopt(
        socket_fd_, SOL_SOCKET, SO_PRIORITY, &socket_priority_, sizeof(socket_priority_)) < 0)
    {
      throw std::runtime_error(
              "setsockopt CAN socket priority: " + std::string(std::strerror(errno)));
    }
    const int enabled = 1;
    if (setsockopt(socket_fd_, SOL_SOCKET, SO_TIMESTAMPNS, &enabled, sizeof(enabled)) < 0) {
      throw std::runtime_error(
              "setsockopt CAN kernel timestamps: " + std::string(std::strerror(errno)));
    }
    if (setsockopt(socket_fd_, SOL_SOCKET, SO_RXQ_OVFL, &enabled, sizeof(enabled)) < 0) {
      throw std::runtime_error(
              "setsockopt CAN RX overflow tracking: " + std::string(std::strerror(errno)));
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

  void initialize_realtime_buffers()
  {
    command_buffers_[0] = command_ingress_;
    command_buffers_[1] = command_ingress_;
    feedback_buffers_[0] = feedback_ingress_;
    feedback_buffers_[1] = feedback_ingress_;
    publisher_feedback_ = feedback_ingress_;
  }

  bool publish_command_snapshot_locked()
  {
    const unsigned int published =
      published_command_buffer_.load(std::memory_order_acquire);
    const unsigned int writable = 1U - published;
    if (command_buffer_readers_[writable].load(std::memory_order_acquire) != 0U) {
      command_snapshot_drop_count_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    ++command_ingress_.generation;
    command_buffers_[writable] = command_ingress_;
    published_command_buffer_.store(writable, std::memory_order_release);
    return true;
  }

  bool capture_command_snapshot(CommandSnapshot & snapshot)
  {
    for (int attempt = 0; attempt < 3; ++attempt) {
      const unsigned int published =
        published_command_buffer_.load(std::memory_order_acquire);
      command_buffer_readers_[published].fetch_add(1, std::memory_order_acq_rel);
      if (published == published_command_buffer_.load(std::memory_order_acquire)) {
        snapshot = command_buffers_[published];
        command_buffer_readers_[published].fetch_sub(1, std::memory_order_release);
        return true;
      }
      command_buffer_readers_[published].fetch_sub(1, std::memory_order_release);
    }
    return false;
  }

  void publish_feedback_snapshot()
  {
    const unsigned int published =
      published_feedback_buffer_.load(std::memory_order_acquire);
    const unsigned int writable = 1U - published;
    if (feedback_buffer_readers_[writable].load(std::memory_order_acquire) != 0U) {
      state_snapshot_drop_count_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    ++feedback_ingress_.generation;
    feedback_buffers_[writable] = feedback_ingress_;
    published_feedback_buffer_.store(writable, std::memory_order_release);
  }

  bool capture_feedback_snapshot(FeedbackSnapshot & snapshot)
  {
    for (int attempt = 0; attempt < 3; ++attempt) {
      const unsigned int published =
        published_feedback_buffer_.load(std::memory_order_acquire);
      feedback_buffer_readers_[published].fetch_add(1, std::memory_order_acq_rel);
      if (published == published_feedback_buffer_.load(std::memory_order_acquire)) {
        snapshot = feedback_buffers_[published];
        feedback_buffer_readers_[published].fetch_sub(1, std::memory_order_release);
        return true;
      }
      feedback_buffer_readers_[published].fetch_sub(1, std::memory_order_release);
    }
    return false;
  }

  void control_iteration()
  {
    CommandSnapshot incoming;
    if (capture_command_snapshot(incoming) &&
      incoming.generation > realtime_command_.generation)
    {
      realtime_command_ = incoming;
    }

    const uint32_t disable_mask = disable_request_mask_.exchange(0, std::memory_order_acq_rel);
    const uint32_t enable_mask =
      enable_request_mask_.exchange(0, std::memory_order_acq_rel) & ~disable_mask;
    const uint32_t clear_error_mask =
      clear_error_request_mask_.exchange(0, std::memory_order_acq_rel) & ~disable_mask;
    const uint32_t save_zero_mask =
      save_zero_request_mask_.exchange(0, std::memory_order_acq_rel) & ~disable_mask;

    for (size_t index = 0; index < axes_.size(); ++index) {
      const uint32_t axis_mask = 1U << index;
      if ((disable_mask & axis_mask) != 0U) {
        realtime_command_.continuous[index] = false;
        transmit(axes_[index].motor_id, special_frame(0xFD));
        continue;
      }
      if ((clear_error_mask & axis_mask) != 0U) {
        transmit(axes_[index].motor_id, special_frame(0xFB));
      }
      if ((save_zero_mask & axis_mask) != 0U) {
        transmit(axes_[index].motor_id, special_frame(0xFE));
      }
      if ((enable_mask & axis_mask) != 0U) {
        transmit(axes_[index].motor_id, special_frame(0xFC));
      }
      if (realtime_command_.continuous[index]) {
        transmit(
          axes_[index].motor_id,
          pack_mit_frame(realtime_command_.commands[index], axes_[index].limits));
      }
    }
  }

  void configure_memory_lock()
  {
    if (!lock_memory_) {
      RCLCPP_WARN(get_logger(), "DM realtime memory locking is disabled by configuration");
      return;
    }
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
      throw std::runtime_error(
              "mlockall(MCL_CURRENT|MCL_FUTURE) failed: " +
              std::string(std::strerror(errno)));
    }
    RCLCPP_INFO(
      get_logger(),
      "DM process memory locked with MCL_CURRENT|MCL_FUTURE; realtime stacks prefault 256 KiB");
  }

  static int64_t clock_nanoseconds(clockid_t clock_id)
  {
    timespec timestamp{};
    if (clock_gettime(clock_id, &timestamp) != 0) {
      return 0;
    }
    return static_cast<int64_t>(timestamp.tv_sec) * 1000000000LL + timestamp.tv_nsec;
  }

  static void update_atomic_max(std::atomic_uint64_t & destination, uint64_t value)
  {
    uint64_t previous = destination.load(std::memory_order_relaxed);
    while (previous < value && !destination.compare_exchange_weak(
        previous, value, std::memory_order_relaxed, std::memory_order_relaxed))
    {
    }
  }

  static void prefault_realtime_stack()
  {
    // Touch enough stack pages before entering FIFO scheduling so normal
    // control/receive call depth cannot trigger a first-use page fault.
    constexpr size_t stack_bytes = 256U * 1024U;
    constexpr size_t page_bytes = 4096U;
    std::array<uint8_t, stack_bytes> stack{};
    volatile uint8_t * pages = stack.data();
    for (size_t offset = 0; offset < stack.size(); offset += page_bytes) {
      pages[offset] = static_cast<uint8_t>(offset / page_bytes);
    }
    pages[stack.size() - 1] = 0;
  }

  bool configure_realtime_thread(const char * name, int priority)
  {
    pthread_setname_np(pthread_self(), name);
    cpu_set_t cpu_set;
    CPU_ZERO(&cpu_set);
    CPU_SET(realtime_cpu_, &cpu_set);
    const int affinity_error = pthread_setaffinity_np(
      pthread_self(), sizeof(cpu_set), &cpu_set);
    if (affinity_error != 0) {
      RCLCPP_ERROR(
        get_logger(), "%s could not pin to CPU %d: %s",
        name, realtime_cpu_, std::strerror(affinity_error));
      return false;
    }
    prefault_realtime_stack();
    sched_param parameters{};
    parameters.sched_priority = priority;
    const int error = pthread_setschedparam(pthread_self(), SCHED_FIFO, &parameters);
    if (error != 0) {
      RCLCPP_ERROR(
        get_logger(), "%s could not enter SCHED_FIFO %d: %s",
        name, priority, std::strerror(error));
      return false;
    }
    RCLCPP_INFO(
      get_logger(), "%s uses SCHED_FIFO priority %d pinned_cpu=%d stack_prefault_kib=256",
      name, priority, realtime_cpu_);
    return true;
  }

  void control_loop()
  {
    if (!configure_realtime_thread("dm_control", control_fifo_priority_)) {
      return;
    }
    const auto period = std::chrono::duration<double>(
      1.0 / std::max(1.0, control_rate_hz_));
    auto next = std::chrono::steady_clock::now();
    while (running_.load()) {
      const auto cycle_started = std::chrono::steady_clock::now();
      if (cycle_started > next) {
        const auto lateness_ns = static_cast<uint64_t>(std::chrono::duration_cast<
            std::chrono::nanoseconds>(cycle_started - next).count());
        update_atomic_max(control_max_lateness_ns_, lateness_ns);
        if (cycle_started > next + period) {
          control_cycle_overrun_count_.fetch_add(1, std::memory_order_relaxed);
        }
      }
      control_iteration();
      const auto cycle_finished = std::chrono::steady_clock::now();
      const auto execution_ns = static_cast<uint64_t>(std::chrono::duration_cast<
          std::chrono::nanoseconds>(cycle_finished - cycle_started).count());
      update_atomic_max(control_max_execution_ns_, execution_ns);
      next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      std::this_thread::sleep_until(next);
      const auto woke_at = std::chrono::steady_clock::now();
      if (woke_at > next + period) {
        const auto wake_lateness_ns = static_cast<uint64_t>(std::chrono::duration_cast<
            std::chrono::nanoseconds>(woke_at - next).count());
        update_atomic_max(control_max_lateness_ns_, wake_lateness_ns);
        control_cycle_overrun_count_.fetch_add(1, std::memory_order_relaxed);
        next = woke_at;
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
      tx_drop_count_.fetch_add(1, std::memory_order_relaxed);
    } else {
      can_error_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void receive_loop()
  {
    if (!configure_realtime_thread("dm_can_rx", can_rx_fifo_priority_)) {
      return;
    }
    while (running_.load()) {
      pollfd descriptor{socket_fd_, POLLIN, 0};
      const int ready = poll(&descriptor, 1, 10);
      if (ready <= 0) {
        continue;
      }
      for (;;) {
        can_frame frame{};
        int64_t kernel_timestamp_ns = 0;
        uint32_t socket_overflow_count = 0;
        std::array<char,
          CMSG_SPACE(sizeof(timespec)) + CMSG_SPACE(sizeof(uint32_t))> control{};
        iovec vector{&frame, sizeof(frame)};
        msghdr message{};
        message.msg_iov = &vector;
        message.msg_iovlen = 1;
        message.msg_control = control.data();
        message.msg_controllen = control.size();
        const auto length = recvmsg(socket_fd_, &message, 0);
        if (length < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
          break;
        }
        if (length != static_cast<ssize_t>(sizeof(frame))) {
          if (length < 0 && errno != EINTR) {
            can_error_count_.fetch_add(1, std::memory_order_relaxed);
          }
          break;
        }
        for (cmsghdr * header = CMSG_FIRSTHDR(&message); header != nullptr;
          header = CMSG_NXTHDR(&message, header))
        {
          if (header->cmsg_level != SOL_SOCKET) {
            continue;
          }
          if (header->cmsg_type == SCM_TIMESTAMPNS &&
            header->cmsg_len >= CMSG_LEN(sizeof(timespec)))
          {
            timespec timestamp{};
            std::memcpy(&timestamp, CMSG_DATA(header), sizeof(timestamp));
            kernel_timestamp_ns =
              static_cast<int64_t>(timestamp.tv_sec) * 1000000000LL + timestamp.tv_nsec;
          } else {
            if (header->cmsg_type == SO_RXQ_OVFL &&
              header->cmsg_len >= CMSG_LEN(sizeof(uint32_t)))
            {
              std::memcpy(
                &socket_overflow_count, CMSG_DATA(header), sizeof(socket_overflow_count));
            }
          }
        }
        update_atomic_max(can_rx_overflow_count_, socket_overflow_count);
        if ((frame.can_id & CAN_ERR_FLAG) != 0) {
          can_error_count_.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (frame.len != 8 || (frame.can_id & (CAN_EFF_FLAG | CAN_RTR_FLAG)) != 0) {
          continue;
        }
        if (kernel_timestamp_ns <= 0) {
          kernel_timestamp_ns = clock_nanoseconds(CLOCK_REALTIME);
        }
        dispatch_feedback(frame, kernel_timestamp_ns, clock_nanoseconds(CLOCK_MONOTONIC_RAW));
      }
    }
  }

  void dispatch_feedback(
    const can_frame & frame, int64_t kernel_timestamp_ns, int64_t received_steady_ns)
  {
    const auto can_id = frame.can_id & CAN_SFF_MASK;
    for (size_t index = 0; index < axes_.size(); ++index) {
      auto & axis = axes_[index];
      if (axis.master_id != can_id) {
        continue;
      }
      const auto feedback = unpack_feedback(frame, axis.limits);
      if (feedback.id != (axis.motor_id & 0x0F)) {
        return;
      }
      auto & feedback_axis = feedback_ingress_.axes[index];
      if (feedback_axis.feedback_stamp_ns > 0 &&
        kernel_timestamp_ns > feedback_axis.feedback_stamp_ns)
      {
        const uint64_t gap_ns = static_cast<uint64_t>(
          kernel_timestamp_ns - feedback_axis.feedback_stamp_ns);
        feedback_ingress_.max_gap_ns[index] =
          std::max(feedback_ingress_.max_gap_ns[index], gap_ns);
        if (gap_ns > 50000000ULL) {
          ++feedback_ingress_.gap_over_50ms_count[index];
        }
        if (gap_ns > 100000000ULL) {
          ++feedback_ingress_.gap_over_100ms_count[index];
        }
      }
      const int64_t realtime_now_ns = clock_nanoseconds(CLOCK_REALTIME);
      if (realtime_now_ns > kernel_timestamp_ns) {
        feedback_ingress_.max_processing_delay_ns[index] = std::max(
          feedback_ingress_.max_processing_delay_ns[index],
          static_cast<uint64_t>(realtime_now_ns - kernel_timestamp_ns));
      }
      feedback_axis.feedback = feedback;
      feedback_axis.feedback_stamp_ns = kernel_timestamp_ns;
      feedback_axis.received_steady_ns = received_steady_ns;
      feedback_axis.has_feedback = true;
      axis.connected.store(true, std::memory_order_release);
      rx_count_.fetch_add(1, std::memory_order_relaxed);
      publish_feedback_snapshot();
      return;
    }
  }

  void handle_command(const msg::BodyMotorCommand & message)
  {
    std::lock_guard<std::mutex> producer_lock(command_producer_mutex_);
    for (size_t index = 0; index < axes_.size(); ++index) {
      if ((message.axis_mask & (1U << index)) == 0) {
        continue;
      }
      auto & axis = axes_[index];
      if (!axis.connected.load(std::memory_order_acquire)) {
        continue;
      }
      command_ingress_.commands[index].position = static_cast<float>(message.position[index]);
      command_ingress_.commands[index].velocity = static_cast<float>(message.velocity[index]);
      command_ingress_.commands[index].kp = static_cast<float>(message.kp[index]);
      command_ingress_.commands[index].kd = static_cast<float>(message.kd[index]);
      command_ingress_.commands[index].torque = static_cast<float>(message.torque[index]);
      command_ingress_.continuous[index] = true;
    }
    publish_command_snapshot_locked();
    last_command_sequence_.store(message.sequence, std::memory_order_relaxed);
  }

  void handle_control(const msg::BodyMotorControl & message)
  {
    uint32_t connected_mask = 0;
    for (size_t index = 0; index < axes_.size(); ++index) {
      if ((message.axis_mask & (1U << index)) == 0) {
        continue;
      }
      if (axes_[index].connected.load(std::memory_order_acquire)) {
        connected_mask |= 1U << index;
      }
    }
    if (connected_mask == 0U) {
      return;
    }
    if (message.command == msg::BodyMotorControl::ENABLE) {
      enable_request_mask_.fetch_or(connected_mask, std::memory_order_release);
    } else if (message.command == msg::BodyMotorControl::DISABLE) {
      {
        std::lock_guard<std::mutex> producer_lock(command_producer_mutex_);
        for (size_t index = 0; index < axes_.size(); ++index) {
          if ((connected_mask & (1U << index)) != 0U) {
            command_ingress_.continuous[index] = false;
          }
        }
        publish_command_snapshot_locked();
      }
      disable_request_mask_.fetch_or(connected_mask, std::memory_order_release);
    } else if (message.command == msg::BodyMotorControl::SAVE_ZERO) {
      save_zero_request_mask_.fetch_or(connected_mask, std::memory_order_release);
    } else if (message.command == msg::BodyMotorControl::CLEAR_ERROR) {
      clear_error_request_mask_.fetch_or(connected_mask, std::memory_order_release);
    } else {
      RCLCPP_WARN(get_logger(), "unknown motor control command: %u", message.command);
    }
  }

  void publish_state()
  {
    FeedbackSnapshot incoming;
    if (capture_feedback_snapshot(incoming) &&
      incoming.generation >= publisher_feedback_.generation)
    {
      publisher_feedback_ = incoming;
    }
    msg::BodyMotorState message;
    message.header.stamp = now();
    message.sequence = state_sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
    const int64_t current_steady_ns = clock_nanoseconds(CLOCK_MONOTONIC_RAW);
    for (size_t index = 0; index < axes_.size(); ++index) {
      const auto & axis = publisher_feedback_.axes[index];
      message.online[index] = axis.has_feedback && axis.received_steady_ns > 0 &&
        current_steady_ns - axis.received_steady_ns <=
        static_cast<int64_t>(feedback_timeout_ms_) * 1000000LL;
      message.state[index] = axis.feedback.state;
      message.position[index] = axis.feedback.position;
      message.velocity[index] = axis.feedback.velocity;
      message.torque[index] = axis.feedback.torque;
      message.mos_temperature[index] = axis.feedback.mos_temperature;
      message.coil_temperature[index] = axis.feedback.coil_temperature;
      if (axis.feedback_stamp_ns > 0) {
        message.feedback_stamp[index].sec = static_cast<int32_t>(
          axis.feedback_stamp_ns / 1000000000LL);
        message.feedback_stamp[index].nanosec = static_cast<uint32_t>(
          axis.feedback_stamp_ns % 1000000000LL);
      }
      message.feedback_max_gap_ns[index] = publisher_feedback_.max_gap_ns[index];
      message.feedback_gap_over_50ms_count[index] =
        publisher_feedback_.gap_over_50ms_count[index];
      message.feedback_gap_over_100ms_count[index] =
        publisher_feedback_.gap_over_100ms_count[index];
      message.feedback_processing_max_delay_ns[index] =
        publisher_feedback_.max_processing_delay_ns[index];
    }
    message.can_tx_count = tx_count_.load(std::memory_order_relaxed);
    message.can_rx_count = rx_count_.load(std::memory_order_relaxed);
    message.can_tx_drop_count = tx_drop_count_.load(std::memory_order_relaxed);
    message.can_error_count = can_error_count_.load(std::memory_order_relaxed);
    message.can_rx_overflow_count = can_rx_overflow_count_.load(std::memory_order_relaxed);
    message.state_snapshot_drop_count =
      state_snapshot_drop_count_.load(std::memory_order_relaxed);
    message.command_snapshot_drop_count =
      command_snapshot_drop_count_.load(std::memory_order_relaxed);
    message.control_cycle_overrun_count =
      control_cycle_overrun_count_.load(std::memory_order_relaxed);
    message.control_max_lateness_ns = control_max_lateness_ns_.load(std::memory_order_relaxed);
    message.control_max_execution_ns = control_max_execution_ns_.load(std::memory_order_relaxed);
    state_pub_->publish(message);
  }

  std::array<Axis, 3> axes_;
  std::mutex command_producer_mutex_;
  CommandSnapshot command_ingress_;
  CommandSnapshot realtime_command_;
  std::array<CommandSnapshot, 2> command_buffers_{};
  std::array<std::atomic_uint, 2> command_buffer_readers_{};
  std::atomic_uint published_command_buffer_{0};
  FeedbackSnapshot feedback_ingress_;
  FeedbackSnapshot publisher_feedback_;
  std::array<FeedbackSnapshot, 2> feedback_buffers_{};
  std::array<std::atomic_uint, 2> feedback_buffer_readers_{};
  std::atomic_uint published_feedback_buffer_{0};
  std::string interface_name_;
  std::string command_topic_, control_topic_, state_topic_;
  double control_rate_hz_{150.0};
  int can_rx_fifo_priority_{80};
  int control_fifo_priority_{79};
  int realtime_cpu_{0};
  bool lock_memory_{true};
  int socket_buffer_bytes_{1048576};
  int socket_priority_{6};
  int feedback_timeout_ms_{1000};
  int startup_probe_wait_ms_{200};
  int socket_fd_{-1};
  std::atomic_bool running_{false};
  std::atomic_uint64_t tx_count_{0}, rx_count_{0}, tx_drop_count_{0}, can_error_count_{0};
  std::atomic_uint64_t can_rx_overflow_count_{0};
  std::atomic_uint64_t state_snapshot_drop_count_{0}, command_snapshot_drop_count_{0};
  std::atomic_uint64_t control_cycle_overrun_count_{0};
  std::atomic_uint64_t control_max_lateness_ns_{0}, control_max_execution_ns_{0};
  std::atomic_uint64_t last_command_sequence_{0}, state_sequence_{0};
  std::atomic_uint32_t enable_request_mask_{0}, disable_request_mask_{0};
  std::atomic_uint32_t clear_error_request_mask_{0}, save_zero_request_mask_{0};
  std::thread rx_thread_;
  std::thread control_thread_;
  rclcpp::Publisher<msg::BodyMotorState>::SharedPtr state_pub_;
  rclcpp::Subscription<msg::BodyMotorCommand>::SharedPtr command_sub_;
  rclcpp::Subscription<msg::BodyMotorControl>::SharedPtr control_sub_;
  rclcpp::TimerBase::SharedPtr state_timer_;
  rclcpp::CallbackGroup::SharedPtr command_callback_group_;
  rclcpp::CallbackGroup::SharedPtr state_callback_group_;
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
