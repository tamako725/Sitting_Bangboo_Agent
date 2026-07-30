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

#include <sys/select.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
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
struct MotorLimits
{
  std::string model;
  float p_min;
  float p_max;
  float v_min;
  float v_max;
  float kp_min;
  float kp_max;
  float kd_min;
  float kd_max;
  float t_min;
  float t_max;
};

struct MitCommand
{
  float position{0.0f};
  float velocity{0.0f};
  float kp{0.0f};
  float kd{0.0f};
  float torque{0.0f};
};

struct MotorFeedback
{
  uint32_t can_id{0};
  uint8_t id{0};
  uint8_t state{0};
  float position{0.0f};
  float velocity{0.0f};
  float torque{0.0f};
  float mos_temperature{0.0f};
  float coil_temperature{0.0f};
};

const std::map<std::string, MotorLimits> & motor_limit_table()
{
  static const std::map<std::string, MotorLimits> limits = {
    {"DM4310",
      {"DM4310", -3.1451926f, 3.1415926f, -30.0f, 30.0f, 0.0f, 500.0f, 0.0f, 5.0f, -10.0f, 10.0f}},
    {"DM4340",
      {"DM4340", -3.1451926f, 3.1415926f, -10.0f, 10.0f, 0.0f, 500.0f, 0.0f, 5.0f, -28.0f, 28.0f}},
    {"DM8009",
      {"DM8009", -3.141593f, 3.141593f, -45.0f, 45.0f, 0.0f, 500.0f, 0.0f, 5.0f, -54.0f, 54.0f}},
    {"DM3507",
      {"DM3507", -12.566f, 12.566f, -100.0f, 100.0f, 0.0f, 500.0f, 0.0f, 5.0f, -5.0f, 5.0f}},
  };
  return limits;
}

std::string upper_copy(std::string text)
{
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
      return static_cast<char>(std::toupper(c));
  });
  return text;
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

uint32_t parse_u32(const std::string & token)
{
  auto text = token;
  int base = 10;
  if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
    text = text.substr(2);
    base = 16;
  }
  size_t parsed = 0;
  const auto value = std::stoul(text, &parsed, base);
  if (parsed != text.size() || value > 0xFFFFFFFFu) {
    throw std::invalid_argument("invalid integer: " + token);
  }
  return static_cast<uint32_t>(value);
}

uint32_t parse_hex_u32(const std::string & token)
{
  auto text = token;
  if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
    text = text.substr(2);
  }
  size_t parsed = 0;
  const auto value = std::stoul(text, &parsed, 16);
  if (parsed != text.size() || value > 0xFFFFFFFFu) {
    throw std::invalid_argument("invalid hex integer: " + token);
  }
  return static_cast<uint32_t>(value);
}

uint16_t float_to_uint(float value, float min_value, float max_value, int bits)
{
  const auto clamped = std::clamp(value, min_value, max_value);
  const auto span = max_value - min_value;
  const auto max_int = static_cast<float>((1U << bits) - 1U);
  return static_cast<uint16_t>(std::lround((clamped - min_value) * max_int / span));
}

float uint_to_float(uint16_t value, float min_value, float max_value, int bits)
{
  const auto span = max_value - min_value;
  const auto max_int = static_cast<float>((1U << bits) - 1U);
  return static_cast<float>(value) * span / max_int + min_value;
}

std::array<uint8_t, 8> pack_mit_frame(const MitCommand & command, const MotorLimits & limits)
{
  const auto p = float_to_uint(command.position, limits.p_min, limits.p_max, 16);
  const auto v = float_to_uint(command.velocity, limits.v_min, limits.v_max, 12);
  const auto kp = float_to_uint(command.kp, limits.kp_min, limits.kp_max, 12);
  const auto kd = float_to_uint(command.kd, limits.kd_min, limits.kd_max, 12);
  const auto t = float_to_uint(command.torque, limits.t_min, limits.t_max, 12);

  return {
    static_cast<uint8_t>(p >> 8), static_cast<uint8_t>(p & 0xFF),
    static_cast<uint8_t>(v >> 4), static_cast<uint8_t>(((v & 0x0F) << 4) | (kp >> 8)),
    static_cast<uint8_t>(kp & 0xFF), static_cast<uint8_t>(kd >> 4),
    static_cast<uint8_t>(((kd & 0x0F) << 4) | (t >> 8)), static_cast<uint8_t>(t & 0xFF)};
}

std::array<uint8_t, 8> make_special_frame(uint8_t command)
{
  return {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, command};
}

std::string make_can_text(uint32_t can_id, const std::array<uint8_t, 8> & data)
{
  std::ostringstream oss;
  oss << std::hex << std::uppercase << std::setw(3) << std::setfill('0') << can_id;
  for (const auto byte : data) {
    oss << ' ' << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
  }
  return oss.str();
}

std::vector<uint32_t> parse_can_text(const std::string & text)
{
  std::istringstream iss(text);
  std::vector<uint32_t> values;
  std::string token;
  while (iss >> token) {
    values.push_back(parse_hex_u32(token));
  }
  if (values.size() != 9) {
    throw std::invalid_argument("expected can id plus 8 data bytes");
  }
  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] > 0xFF) {
      throw std::invalid_argument("data byte out of range");
    }
  }
  return values;
}

MotorFeedback unpack_feedback(
  uint32_t can_id, const std::vector<uint32_t> & values, const MotorLimits & limits)
{
  MotorFeedback feedback;
  feedback.can_id = can_id;
  feedback.id = static_cast<uint8_t>(values[1] & 0x0F);
  feedback.state = static_cast<uint8_t>(values[1] >> 4);

  const auto p_int = static_cast<uint16_t>((values[2] << 8) | values[3]);
  const auto v_int = static_cast<uint16_t>((values[4] << 4) | (values[5] >> 4));
  const auto t_int = static_cast<uint16_t>(((values[5] & 0x0F) << 8) | values[6]);

  feedback.position = uint_to_float(p_int, limits.p_min, limits.p_max, 16);
  feedback.velocity = uint_to_float(v_int, limits.v_min, limits.v_max, 12);
  feedback.torque = uint_to_float(t_int, limits.t_min, limits.t_max, 12);
  feedback.mos_temperature = static_cast<float>(values[7]);
  feedback.coil_temperature = static_cast<float>(values[8]);
  return feedback;
}

std::string feedback_to_text(const MotorFeedback & feedback, const std::string & model)
{
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4)
      << "model=" << model
      << " can_id=0x" << std::hex << std::uppercase << feedback.can_id << std::dec
      << " id=" << static_cast<int>(feedback.id)
      << " state=" << static_cast<int>(feedback.state)
      << " position=" << feedback.position
      << " velocity=" << feedback.velocity
      << " torque=" << feedback.torque
      << " tmos=" << feedback.mos_temperature
      << " tcoil=" << feedback.coil_temperature;
  return oss.str();
}
}  // namespace

class DmMotorNode : public rclcpp::Node
{
public:
  DmMotorNode()
  : Node("dm_motor_node")
  {
    model_name_ = upper_copy(declare_parameter<std::string>("motor_model", "DM3507"));
    limits_ = find_limits(model_name_);
    motor_can_id_ = static_cast<uint32_t>(declare_parameter<int>("motor_can_id", 0x01));
    master_id_ = static_cast<uint32_t>(declare_parameter<int>("master_id", 0x11));
    tx_topic_ = declare_parameter<std::string>("tx_topic", "can_tx");
    rx_topic_ = declare_parameter<std::string>("rx_topic", "can_rx");
    command_topic_ = declare_parameter<std::string>("command_topic", "dm_motor/command");
    feedback_topic_ = declare_parameter<std::string>("feedback_topic", "dm_motor/feedback");
    feedback_log_path_ = declare_parameter<std::string>("feedback_log_path",
        "/tmp/dm_motor_feedback.log");
    open_feedback_terminal_ = declare_parameter<bool>("open_feedback_terminal", true);
    enable_keyboard_ = declare_parameter<bool>("enable_keyboard", true);
    continuous_mit_.store(declare_parameter<bool>("start_mit", false));
    mit_command_.position = static_cast<float>(declare_parameter<double>("position", 0.0));
    mit_command_.velocity = static_cast<float>(declare_parameter<double>("velocity", 0.0));
    mit_command_.kp = static_cast<float>(declare_parameter<double>("kp", 0.0));
    mit_command_.kd = static_cast<float>(declare_parameter<double>("kd", 0.0));
    mit_command_.torque = static_cast<float>(declare_parameter<double>("torque", 0.0));
    command_rate_hz_ = declare_parameter<double>("command_rate_hz", 50.0);
    command_phase_us_ = declare_parameter<int>("command_phase_us", 0);

    feedback_log_.open(feedback_log_path_, std::ios::out | std::ios::trunc);
    if (!feedback_log_.is_open()) {
      throw std::runtime_error("failed to open feedback log: " + feedback_log_path_);
    }
    feedback_log_ << "DM motor feedback" << std::endl;

    tx_pub_ = create_publisher<std_msgs::msg::String>(tx_topic_, rclcpp::QoS(100));
    feedback_pub_ = create_publisher<std_msgs::msg::String>(feedback_topic_, rclcpp::QoS(100));
    rx_sub_ = create_subscription<std_msgs::msg::String>(
      rx_topic_, rclcpp::QoS(100), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_can_feedback(msg->data);
      });
    command_sub_ = create_subscription<std_msgs::msg::String>(
      command_topic_, rclcpp::QoS(100), [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_command(msg->data, false);
      });

    start_mit_timer();

    if (open_feedback_terminal_) {
      open_feedback_terminal();
    }
    if (enable_keyboard_) {
      keyboard_thread_ = std::thread([this]() {keyboard_loop();});
    }

    RCLCPP_INFO(
      get_logger(),
      "DM motor node ready. model=%s motor_can_id=0x%03X master_id=0x%03X "
      "command_topic=%s feedback_topic=%s",
      model_name_.c_str(), motor_can_id_, master_id_, command_topic_.c_str(),
      feedback_topic_.c_str());
  }

  ~DmMotorNode() override
  {
    running_.store(false);
    if (keyboard_thread_.joinable()) {
      keyboard_thread_.join();
    }
  }

private:
  MotorLimits find_limits(const std::string & model) const
  {
    const auto & table = motor_limit_table();
    const auto it = table.find(model);
    if (it == table.end()) {
      throw std::invalid_argument("unsupported motor_model: " + model);
    }
    return it->second;
  }

  void open_feedback_terminal()
  {
    const std::string tail_script = "echo DM motor feedback window; tail -n +1 -f " +
      shell_quote(feedback_log_path_);
    const std::string tail_cmd = "bash -lc " + shell_quote(tail_script);
    const std::array<std::pair<std::string, std::string>, 4> commands = {
      std::make_pair("gnome-terminal", "gnome-terminal -- " + tail_cmd + " >/dev/null 2>&1 &"),
      std::make_pair("konsole", "konsole -e " + tail_cmd + " >/dev/null 2>&1 &"),
      std::make_pair("xfce4-terminal", "xfce4-terminal -e \"" + tail_cmd + "\" >/dev/null 2>&1 &"),
      std::make_pair("xterm", "xterm -e " + tail_cmd + " >/dev/null 2>&1 &")};

    for (const auto & [executable, command] : commands) {
      const auto probe = "command -v " + executable + " >/dev/null 2>&1";
      if (std::system(probe.c_str()) == 0 && std::system(command.c_str()) == 0) {
        return;
      }
    }
    RCLCPP_WARN(get_logger(), "failed to open feedback window. Run manually: tail -f %s",
        feedback_log_path_.c_str());
  }

  void keyboard_loop()
  {
    running_.store(true);
    std::cout << "DM motor keyboard enabled. Commands: enable, disable, zero, clear, run, stop," <<
      std::endl;
    std::cout << "  mit <pos> <vel> <kp> <kd> <torque>, model <DM4310|DM4340|DM8009|DM3507>," <<
      std::endl;
    std::cout << "  id <can_id>, master <master_id>, status, quit" << std::endl;

    std::string line;
    while (rclcpp::ok() && running_.load()) {
      fd_set read_fds;
      FD_ZERO(&read_fds);
      FD_SET(STDIN_FILENO, &read_fds);
      timeval timeout {0, 100000};
      const int ready = select(STDIN_FILENO + 1, &read_fds, nullptr, nullptr, &timeout);
      if (ready <= 0) {
        continue;
      }
      if (!std::getline(std::cin, line)) {
        break;
      }
      if (line.empty()) {
        continue;
      }
      handle_command(line, true);
    }
  }

  void handle_command(const std::string & text, bool from_keyboard)
  {
    std::istringstream iss(text);
    std::string command;
    iss >> command;
    command = upper_copy(command);

    try {
      if (command == "ENABLE" || command == "EN") {
        send_special_frame(0xFC, "enable");
      } else if (command == "DISABLE" || command == "DIS") {
        continuous_mit_.store(false);
        send_special_frame(0xFD, "disable");
      } else if (command == "ZERO" || command == "SAVE_ZERO") {
        send_special_frame(0xFE, "save zero");
      } else if (command == "CLEAR" || command == "CLEAR_ERROR") {
        send_special_frame(0xFB, "clear error");
      } else if (command == "MIT") {
        MitCommand next;
        if (!(iss >> next.position >> next.velocity >> next.kp >> next.kd >> next.torque)) {
          throw std::invalid_argument("usage: mit <position> <velocity> <kp> <kd> <torque>");
        }
        {
          std::lock_guard<std::mutex> lock(command_mutex_);
          mit_command_ = next;
        }
        publish_mit_once();
      } else if (command == "RUN" || command == "START") {
        continuous_mit_.store(true);
        RCLCPP_WARN(get_logger(), "continuous MIT: RUN");
      } else if (command == "STOP") {
        {
          std::lock_guard<std::mutex> lock(command_mutex_);
          mit_command_ = MitCommand{};
        }
        continuous_mit_.store(true);
        RCLCPP_WARN(get_logger(), "continuous MIT: STOP command, zero MIT output");
      } else if (command == "MODEL") {
        std::string model;
        iss >> model;
        set_model(upper_copy(model));
      } else if (command == "ID") {
        std::string id_text;
        iss >> id_text;
        set_motor_can_id(parse_u32(id_text));
      } else if (command == "MASTER") {
        std::string id_text;
        iss >> id_text;
        set_master_id(parse_u32(id_text));
      } else if (command == "STATUS") {
        print_status();
      } else if (command == "QUIT" || command == "Q") {
        rclcpp::shutdown();
      } else {
        throw std::invalid_argument("unknown command: " + command);
      }
    } catch (const std::exception & ex) {
      if (from_keyboard) {
        std::cout << "Invalid command: " << ex.what() << std::endl;
      } else {
        RCLCPP_WARN(get_logger(), "drop command '%s': %s", text.c_str(), ex.what());
      }
    }
  }

  void set_model(const std::string & model)
  {
    const auto next_limits = find_limits(model);
    std::lock_guard<std::mutex> lock(command_mutex_);
    model_name_ = model;
    limits_ = next_limits;
    RCLCPP_WARN(get_logger(), "motor model set to %s", model_name_.c_str());
  }

  void set_motor_can_id(uint32_t id)
  {
    if (id > 0x7FF) {
      throw std::invalid_argument("standard CAN id must be 0x000-0x7FF");
    }
    motor_can_id_ = id;
    RCLCPP_WARN(get_logger(), "motor CAN id set to 0x%03X", motor_can_id_);
  }

  void set_master_id(uint32_t id)
  {
    if (id > 0x7FF) {
      throw std::invalid_argument("standard CAN id must be 0x000-0x7FF");
    }
    master_id_ = id;
    RCLCPP_WARN(get_logger(), "master feedback CAN id set to 0x%03X", master_id_);
  }

  void print_status()
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    std::cout << "model=" << model_name_ << " motor_can_id=0x" << std::hex << std::uppercase
              << motor_can_id_ << " master_id=0x" << master_id_ << std::dec
              << " mit=[" << mit_command_.position << ", " << mit_command_.velocity << ", "
              << mit_command_.kp << ", " << mit_command_.kd << ", " << mit_command_.torque
              << "] continuous=" << (continuous_mit_.load() ? "true" : "false") << std::endl;
  }

  void send_special_frame(uint8_t command, const std::string & label)
  {
    publish_can_frame(make_can_text(motor_can_id_, make_special_frame(command)));
    RCLCPP_WARN(get_logger(), "sent %s frame to 0x%03X", label.c_str(), motor_can_id_);
  }

  void publish_mit_once()
  {
    MitCommand command;
    MotorLimits limits;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      command = mit_command_;
      limits = limits_;
    }
    publish_can_frame(make_can_text(motor_can_id_, pack_mit_frame(command, limits)));
  }

  void publish_continuous_mit()
  {
    if (continuous_mit_.load()) {
      publish_mit_once();
    }
  }

  void start_mit_timer()
  {
    const auto phase = std::chrono::microseconds(std::max(0, command_phase_us_));
    if (phase.count() == 0) {
      create_periodic_mit_timer();
      return;
    }

    phase_timer_ = create_wall_timer(phase, [this]() {
          phase_timer_->cancel();
          create_periodic_mit_timer();
    });
  }

  void create_periodic_mit_timer()
  {
    const auto period = std::chrono::duration<double>(
      1.0 / std::max(1.0, command_rate_hz_));
    mit_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      [this]() {publish_continuous_mit();});
  }

  void publish_can_frame(const std::string & frame_text)
  {
    std_msgs::msg::String msg;
    msg.data = frame_text;
    tx_pub_->publish(msg);
  }

  void handle_can_feedback(const std::string & text)
  {
    std::vector<uint32_t> values;
    try {
      values = parse_can_text(text);
    } catch (const std::exception & ex) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "ignore malformed CAN RX: %s",
          ex.what());
      return;
    }

    if (values[0] != master_id_) {
      return;
    }

    MotorLimits limits;
    std::string model;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      limits = limits_;
      model = model_name_;
    }

    const auto feedback = unpack_feedback(values[0], values, limits);
    if (feedback.id != static_cast<uint8_t>(motor_can_id_ & 0x0F)) {
      return;
    }

    const auto line = feedback_to_text(feedback, model);
    std_msgs::msg::String msg;
    msg.data = line;
    feedback_pub_->publish(msg);
    feedback_log_ << line << std::endl;
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "%s", line.c_str());
  }

  std::string model_name_;
  MotorLimits limits_;
  uint32_t motor_can_id_{0x01};
  uint32_t master_id_{0x11};
  std::string tx_topic_;
  std::string rx_topic_;
  std::string command_topic_;
  std::string feedback_topic_;
  std::string feedback_log_path_;
  bool open_feedback_terminal_{true};
  bool enable_keyboard_{true};
  double command_rate_hz_{50.0};
  int command_phase_us_{0};
  MitCommand mit_command_;
  std::mutex command_mutex_;
  std::atomic_bool continuous_mit_{false};
  std::atomic_bool running_{false};
  std::ofstream feedback_log_;
  std::thread keyboard_thread_;

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr tx_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr feedback_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr rx_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr command_sub_;
  rclcpp::TimerBase::SharedPtr phase_timer_;
  rclcpp::TimerBase::SharedPtr mit_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::DmMotorNode>());
  } catch (const std::exception & ex) {
    std::cerr << "dm_motor_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
