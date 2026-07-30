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

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <deque>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "std_msgs/msg/string.hpp"
#include <rclcpp/rclcpp.hpp>

namespace bangboo_body
{
namespace
{
std::string errno_string(const std::string & prefix)
{
  return prefix + ": " + std::strerror(errno);
}

uint32_t parse_u32(const std::string & token)
{
  auto text = token;
  if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
    text = text.substr(2);
  }
  if (text.empty()) {
    throw std::invalid_argument("empty integer token");
  }

  try {
    size_t parsed = 0;
    const auto value = std::stoul(text, &parsed, 16);
    if (parsed != text.size() || value > 0xFFFFFFFFu) {
      throw std::invalid_argument("invalid hex integer: " + token);
    }
    return static_cast<uint32_t>(value);
  } catch (const std::exception &) {
    throw std::invalid_argument("invalid hex token: " + token +
          ". Expected hex like 120, 0x120, FF, or 01");
  }
}

std::string frame_to_string(const struct can_frame & frame)
{
  std::ostringstream oss;
  oss << "id=0x" << std::hex << std::uppercase << std::setw(3) << std::setfill('0')
      << (frame.can_id & CAN_SFF_MASK);
  oss << " dlc=" << std::dec << static_cast<int>(frame.len) << " data=[";
  for (uint8_t i = 0; i < frame.len; ++i) {
    if (i != 0) {
      oss << ' ';
    }
    oss << "0x" << std::hex << std::uppercase << std::setw(2) << std::setfill('0')
        << static_cast<int>(frame.data[i]);
  }
  oss << ']';
  return oss.str();
}

std::string frame_to_compact_text(const struct can_frame & frame)
{
  std::ostringstream oss;
  oss << "0x" << std::hex << std::uppercase << std::setw(3) << std::setfill('0')
      << (frame.can_id & CAN_SFF_MASK);
  for (uint8_t i = 0; i < frame.len; ++i) {
    oss << ' ' << std::hex << std::uppercase << std::setw(2) << std::setfill('0')
        << static_cast<int>(frame.data[i]);
  }
  return oss.str();
}
}  // namespace

class CanBridgeNode : public rclcpp::Node
{
public:
  CanBridgeNode()
  : Node("can_bridge_node")
  {
    interface_name_ = declare_parameter<std::string>("interface_name", "can0");
    tx_topic_ = declare_parameter<std::string>("tx_topic", "can_tx");
    rx_topic_ = declare_parameter<std::string>("rx_topic", "can_rx");
    enable_keyboard_ = declare_parameter<bool>("enable_keyboard", false);
    print_received_frames_ = declare_parameter<bool>("print_received_frames", false);
    max_tx_rate_hz_ = declare_parameter<double>("max_tx_rate_hz", 500.0);
    max_tx_queue_size_ = declare_parameter<int>("max_tx_queue_size", 120);
    if (max_tx_rate_hz_ < 1.0) {
      max_tx_rate_hz_ = 1.0;
    }
    if (max_tx_queue_size_ < 1) {
      max_tx_queue_size_ = 1;
    }

    open_socket();

    rx_pub_ = create_publisher<std_msgs::msg::String>(rx_topic_, rclcpp::QoS(100));
    tx_sub_ = create_subscription<std_msgs::msg::String>(
      tx_topic_, rclcpp::QoS(100),
      [this](const std_msgs::msg::String::SharedPtr msg) {
        send_text_frame(msg->data);
      });

    const auto tx_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / max_tx_rate_hz_));
    tx_timer_ = create_wall_timer(tx_period, [this]() {drain_one_tx_frame();});

    running_.store(true);
    rx_thread_ = std::thread([this]() {receive_loop();});
    if (enable_keyboard_) {
      keyboard_thread_ = std::thread([this]() {keyboard_loop();});
    }

    RCLCPP_INFO(
      get_logger(),
      "CAN bridge is running on %s. TX topic: %s, RX topic: %s, max_tx_rate=%.1f Hz, "
      "tx_queue=%d. Configure bitrate with: "
      "sudo ip link set %s type can bitrate 1000000 && sudo ip link set %s up",
      interface_name_.c_str(), tx_topic_.c_str(), rx_topic_.c_str(), max_tx_rate_hz_,
      max_tx_queue_size_, interface_name_.c_str(), interface_name_.c_str());
  }

  ~CanBridgeNode() override
  {
    running_.store(false);
    if (socket_fd_ >= 0) {
      shutdown(socket_fd_, SHUT_RDWR);
      close(socket_fd_);
      socket_fd_ = -1;
    }
    if (rx_thread_.joinable()) {
      rx_thread_.join();
    }
    if (keyboard_thread_.joinable()) {
      keyboard_thread_.join();
    }
  }

private:
  void open_socket()
  {
    socket_fd_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (socket_fd_ < 0) {
      throw std::runtime_error(errno_string("failed to open CAN raw socket"));
    }

    struct ifreq ifr {};
    std::strncpy(ifr.ifr_name, interface_name_.c_str(), IFNAMSIZ - 1);
    if (ioctl(socket_fd_, SIOCGIFINDEX, &ifr) < 0) {
      throw std::runtime_error(errno_string("failed to find CAN interface " + interface_name_));
    }

    struct sockaddr_can addr {};
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;
    if (bind(socket_fd_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
      throw std::runtime_error(errno_string("failed to bind CAN socket to " + interface_name_));
    }

    const int flags = fcntl(socket_fd_, F_GETFL, 0);
    if (flags >= 0) {
      fcntl(socket_fd_, F_SETFL, flags | O_NONBLOCK);
    }
  }

  void send_text_frame(const std::string & text)
  {
    try {
      enqueue_frame(parse_text_frame(text));
    } catch (const std::exception & ex) {
      RCLCPP_WARN(get_logger(), "drop TX text frame: %s", ex.what());
    }
  }

  static bool is_dm_special_frame(const struct can_frame & frame)
  {
    if (frame.len != 8) {
      return false;
    }
    for (size_t i = 0; i < 7; ++i) {
      if (frame.data[i] != 0xFF) {
        return false;
      }
    }
    return frame.data[7] == 0xFB || frame.data[7] == 0xFC || frame.data[7] == 0xFD ||
           frame.data[7] == 0xFE;
  }

  void enqueue_frame(const struct can_frame & frame)
  {
    const bool priority = is_dm_special_frame(frame);
    const auto frame_id = frame.can_id & CAN_SFF_MASK;

    std::lock_guard<std::mutex> lock(tx_queue_mutex_);
    if (!priority) {
      for (auto & item : tx_queue_) {
        if (!item.priority && ((item.frame.can_id & CAN_SFF_MASK) == frame_id)) {
          item.frame = frame;
          return;
        }
      }
    }

    if (tx_queue_.size() >= static_cast<size_t>(max_tx_queue_size_)) {
      auto drop_it = tx_queue_.end();
      for (auto it = tx_queue_.begin(); it != tx_queue_.end(); ++it) {
        if (!it->priority) {
          drop_it = it;
          break;
        }
      }
      if (drop_it != tx_queue_.end()) {
        tx_queue_.erase(drop_it);
      } else {
        tx_queue_.pop_front();
      }
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "CAN TX queue full; dropped oldest non-priority frame");
    }

    tx_queue_.push_back(TxQueueItem{frame, priority});
  }

  void drain_one_tx_frame()
  {
    TxQueueItem item;
    {
      std::lock_guard<std::mutex> lock(tx_queue_mutex_);
      if (tx_queue_.empty()) {
        return;
      }
      item = tx_queue_.front();
      tx_queue_.pop_front();
    }
    send_frame_immediate(item.frame);
  }

  void send_frame_immediate(const struct can_frame & frame)
  {
    std::lock_guard<std::mutex> lock(socket_mutex_);
    const auto written = write(socket_fd_, &frame, sizeof(frame));
    if (written != static_cast<ssize_t>(sizeof(frame))) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000, "%s",
        errno_string("failed to send CAN frame").c_str());
      return;
    }
    RCLCPP_DEBUG(get_logger(), "TX %s", frame_to_string(frame).c_str());
  }

  void receive_loop()
  {
    while (rclcpp::ok() && running_.load()) {
      struct can_frame frame {};
      const auto nbytes = read(socket_fd_, &frame, sizeof(frame));
      if (nbytes == static_cast<ssize_t>(sizeof(frame))) {
        if ((frame.can_id & CAN_EFF_FLAG) != 0 || (frame.can_id & CAN_RTR_FLAG) != 0 ||
          (frame.can_id & CAN_ERR_FLAG) != 0)
        {
          continue;
        }

        std_msgs::msg::String msg;
        msg.data = frame_to_compact_text(frame);
        rx_pub_->publish(msg);

        if (print_received_frames_) {
          std::cout << "[CAN RX] " << frame_to_string(frame) << std::endl;
        }
        continue;
      }

      if (nbytes < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        RCLCPP_ERROR(get_logger(), "%s", errno_string("failed to receive CAN frame").c_str());
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  void keyboard_loop()
  {
    std::cout
      <<
      "Keyboard CAN TX enabled. Format: <id> <b0> <b1> ... <b7>, e.g. 0x120 01 02 03 04 05 06 07 08"
      << std::endl;
    std::cout << "Use q or quit to stop keyboard input." << std::endl;

    std::string line;
    while (rclcpp::ok() && running_.load() && std::getline(std::cin, line)) {
      if (line == "q" || line == "quit") {
        break;
      }
      if (line.empty()) {
        continue;
      }
      try {
        const auto frame = parse_text_frame(line);
        enqueue_frame(frame);
      } catch (const std::exception & ex) {
        std::cout << "Invalid input: " << ex.what() << std::endl;
      }
    }
  }

  struct can_frame parse_text_frame(const std::string & line) const
  {
    std::istringstream iss(line);
    std::vector<std::string> tokens;
    std::string token;
    while (iss >> token) {
      tokens.push_back(token);
    }
    if (tokens.size() < 2 || tokens.size() > 9) {
      throw std::invalid_argument("expected id followed by 1-8 bytes");
    }

    const auto can_id = parse_u32(tokens[0]);
    if (can_id > CAN_SFF_MASK) {
      throw std::invalid_argument("standard CAN id must be 0x000-0x7FF");
    }

    struct can_frame frame {};
    frame.can_id = can_id;
    frame.len = static_cast<__u8>(tokens.size() - 1);
    for (size_t i = 1; i < tokens.size(); ++i) {
      const auto byte = parse_u32(tokens[i]);
      if (byte > 0xFF) {
        throw std::invalid_argument("data byte out of range: " + tokens[i]);
      }
      frame.data[i - 1] = static_cast<__u8>(byte);
    }
    return frame;
  }

  struct TxQueueItem
  {
    struct can_frame frame {};
    bool priority{false};
  };

  std::string interface_name_;
  std::string tx_topic_;
  std::string rx_topic_;
  bool enable_keyboard_{false};
  bool print_received_frames_{false};
  double max_tx_rate_hz_{500.0};
  int max_tx_queue_size_{120};

  int socket_fd_{-1};
  std::mutex socket_mutex_;
  std::mutex tx_queue_mutex_;
  std::deque<TxQueueItem> tx_queue_;
  std::atomic_bool running_{false};
  std::thread rx_thread_;
  std::thread keyboard_thread_;

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr rx_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr tx_sub_;
  rclcpp::TimerBase::SharedPtr tx_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::CanBridgeNode>());
  } catch (const std::exception & ex) {
    std::cerr << "can_bridge_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
