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

#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

namespace fs = std::filesystem;

namespace bangboo_body
{
namespace
{
struct BodyTarget
{
  double yaw{0.0};
  double roll{0.0};
  double pitch{0.0};
  double left_ear_roll{0.0};
  double left_ear_pitch{0.0};
  double right_ear_roll{0.0};
  double right_ear_pitch{0.0};
};

fs::path discover_agent_root(const std::string & configured)
{
  if (!configured.empty()) {
    const auto root = fs::absolute(configured);
    if (fs::is_regular_file(root / "bombu_live_demo.py")) {
      return root;
    }
    throw std::runtime_error("agent_root does not contain bombu_live_demo.py: " + root.string());
  }
  for (auto parent = fs::current_path();; parent = parent.parent_path()) {
    for (const auto * name : {
          "Bangboo_Rule_Based_Agent-Head_with_sim", "Bangboo_Rule_Based_Agent-main"})
    {
      const auto root = parent / name;
      if (fs::is_regular_file(root / "bombu_live_demo.py")) {
        return root;
      }
    }
    if (parent == parent.root_path()) {
      break;
    }
  }
  throw std::runtime_error("cannot find rule agent; set agent_root");
}

std::string read_file(const fs::path & path)
{
  std::ifstream input(path);
  return input ? std::string(std::istreambuf_iterator<char>(input), {}) : std::string{};
}

std::string json_string(const std::string & json, const std::string & key)
{
  std::smatch match;
  const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*\\\"([^\\\"]+)\\\"");
  return std::regex_search(json, match, pattern) ? match[1].str() : std::string{};
}
}  // namespace

class BangbooUpperComputerNode : public rclcpp::Node
{
public:
  BangbooUpperComputerNode()
  : Node("bangboo_upper_computer_node")
  {
    agent_root_ = discover_agent_root(declare_parameter<std::string>("agent_root", ""));
    const auto state_path = declare_parameter<std::string>("decision_state_path", "");
    decision_path_ = state_path.empty() ? agent_root_ / "bombu_decision_state.json" :
      fs::absolute(state_path);
    start_pipeline_ = declare_parameter<bool>("start_legacy_pipeline", true);
    connect_camera_api_ = declare_parameter<bool>("connect_camera_api", true);
    camera_topic_ = declare_parameter<std::string>("camera_topic", "/camera/image_raw");
    connect_audio_api_ = declare_parameter<bool>("connect_audio_api", true);
    audio_topic_ = declare_parameter<std::string>("audio_topic", "/esp32_audio/pcm_s16le");
    audio_sample_rate_ = declare_parameter<int>("audio_sample_rate", 16000);
    audio_channels_ = declare_parameter<int>("audio_channels", 2);
    python_executable_ = declare_parameter<std::string>("python_executable", "");
    if (python_executable_.empty()) {
      const auto venv_python = agent_root_ / ".venv" / "bin" / "python3";
      python_executable_ = fs::is_regular_file(venv_python) ? venv_python.string() : "python3";
    }
    publish_body_motion_ = declare_parameter<bool>("publish_body_motion", true);
    publish_direct_body_target_ = declare_parameter<bool>("publish_direct_body_target", false);
    publish_external_body_target_ = declare_parameter<bool>("publish_external_body_target", false);
    publish_esp32_expression_ = declare_parameter<bool>("publish_esp32_expression", true);
    publish_audio_events_ = declare_parameter<bool>("publish_audio_events", true);
    play_action_audio_ = declare_parameter<bool>("play_action_audio", true);
    const auto audio_root = declare_parameter<std::string>("audio_assets_root", "");
    audio_assets_root_ = audio_root.empty() ? agent_root_ / "sim" / "assets" /
      "audio" : fs::absolute(audio_root);
    expression_fps_ = declare_parameter<double>("expression_fps", 1.0);
    const auto poll_hz = declare_parameter<double>("poll_hz", 30.0);
    start_web_ = declare_parameter<bool>("start_web", true);
    open_browser_ = declare_parameter<bool>("open_browser", false);
    web_host_ = declare_parameter<std::string>("web_host", "127.0.0.1");
    web_port_ = declare_parameter<int>("web_port", 8765);

    decision_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("decision_topic", "/bangboo/decision"), 10);
    status_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("status_topic", "/bangboo/upper_computer/status"), 10);
    motion_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("body_motion_topic", "/body_motion/keyboard"), 10);
    display_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("display_command_topic", "/esp32/display_command"), 10);
    speaker_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("speaker_command_topic", "/esp32/speaker_command"), 10);
    audio_event_pub_ = create_publisher<std_msgs::msg::String>(
      declare_parameter<std::string>("audio_event_topic", "/bangboo/audio_event"), 10);
    override_sub_ = create_subscription<std_msgs::msg::String>(
      declare_parameter<std::string>("override_topic", "/bangboo/decision_override"), 10,
      [this](const std_msgs::msg::String::SharedPtr msg) {handle_override(msg->data);});
    web_control_sub_ = create_subscription<std_msgs::msg::String>(
      declare_parameter<std::string>("web_control_topic", "/bangboo/web_test/control"), 10,
      [this](const std_msgs::msg::String::SharedPtr msg) {forward_web_control(msg->data);});

    // Do not replay an old decision file from a previous run. The first publish should come
    // from a fresh agent write or an explicit ROS override.
    last_payload_ = read_file(decision_path_);

    if (start_pipeline_) {
      start_pipeline();
    }
    if (start_web_) {
      start_web();
    }
    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, poll_hz));
    poll_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::milliseconds>(period), [this]() {poll();});
    status_timer_ = create_wall_timer(std::chrono::seconds(1), [this]() {publish_status();});
    expression_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(1.0 / std::max(0.1, expression_fps_))),
      [this]() {publish_expression_frame();});
    RCLCPP_INFO(get_logger(), "upper computer ready: %s", agent_root_.c_str());
  }

  ~BangbooUpperComputerNode() override {stop_process(web_pid_); stop_process(child_pid_);}

private:
  void start_pipeline()
  {
    child_pid_ = fork();
    if (child_pid_ < 0) {
      throw std::runtime_error("failed to fork perception pipeline");
    }
    if (child_pid_ == 0) {
      setpgid(0, 0);
      setenv("BOMBU_DECISION_STATE_PATH", decision_path_.c_str(), 1);
      setenv("BOMBU_DISABLE_CAMERA", connect_camera_api_ ? "0" : "1", 1);
      setenv("BOMBU_CAMERA_TOPIC", camera_topic_.c_str(), 1);
      setenv("BOMBU_DISABLE_AUDIO", connect_audio_api_ ? "0" : "1", 1);
      setenv("BOMBU_AUDIO_TOPIC", audio_topic_.c_str(), 1);
      const auto audio_rate = std::to_string(audio_sample_rate_);
      const auto audio_channels = std::to_string(audio_channels_);
      setenv("BOMBU_AUDIO_SAMPLE_RATE", audio_rate.c_str(), 1);
      setenv("BOMBU_AUDIO_CHANNELS", audio_channels.c_str(), 1);
      if (chdir(agent_root_.c_str()) != 0) {_exit(126);}
      execl(python_executable_.c_str(), python_executable_.c_str(), "bombu_live_demo.py",
          static_cast<char *>(nullptr));
      _exit(127);
    }
  }

  void start_web()
  {
    web_pid_ = fork();
    if (web_pid_ < 0) {throw std::runtime_error("failed to fork web viewer");}
    if (web_pid_ == 0) {
      setpgid(0, 0); setenv("BOMBU_DECISION_STATE_PATH", decision_path_.c_str(), 1);
      if (chdir(agent_root_.c_str()) != 0) {_exit(126);}
      const auto port = std::to_string(web_port_);
      if (open_browser_) {
        execl(python_executable_.c_str(), python_executable_.c_str(), "sim/robot_viewer_server.py",
            "--host", web_host_.c_str(), "--port", port.c_str(), static_cast<char *>(nullptr));
      } else {
        execl(python_executable_.c_str(), python_executable_.c_str(), "sim/robot_viewer_server.py",
            "--host", web_host_.c_str(), "--port", port.c_str(), "--no-browser",
            static_cast<char *>(nullptr));
      }
      _exit(127);
    }
  }

  void forward_web_control(const std::string & json)
  {
    const auto relay_pid = fork();
    if (relay_pid == 0) {
      if (fork() > 0) {_exit(0);}
      setsid();
      const auto url = "http://" + web_host_ + ":" + std::to_string(web_port_) + "/api/control";
      execlp("curl", "curl", "-sS", "--max-time", "2", "-H", "Content-Type: application/json", "-d",
          json.c_str(), url.c_str(), static_cast<char *>(nullptr));
      _exit(127);
    }
    if (relay_pid > 0) {int status = 0; waitpid(relay_pid, &status, 0);}
  }

  void stop_process(pid_t & pid)
  {
    if (pid <= 0) {return;}
    kill(-pid, SIGTERM);
    int status = 0;
    for (int i = 0; i < 20 && waitpid(pid, &status, WNOHANG) == 0; ++i) {usleep(100000);}
    if (waitpid(pid, &status, WNOHANG) == 0) {kill(-pid, SIGKILL); waitpid(pid, &status, 0);}
    pid = -1;
  }

  void poll()
  {
    const auto payload = read_file(decision_path_);
    const auto action = json_string(payload, "action_code");
    if (payload.empty() || action.empty()) {return;}
    if (payload != last_payload_) {
      std_msgs::msg::String message;
      message.data = payload;
      decision_pub_->publish(message);
      last_payload_ = payload;
    }
    publish_motion(action);
  }

  void handle_override(const std::string & input)
  {
    if (input.empty()) {return;}
    const auto action = input.front() == '{' ? json_string(input, "action_code") : input;
    if (action.empty()) {return;}
    std_msgs::msg::String message;
    message.data = input.front() == '{' ? input :
      "{\"action_code\":\"" + action + "\",\"action_name\":\"ROS override\"}";
    decision_pub_->publish(message);
    publish_motion(action);
  }

  BodyTarget body_target_for_action(const std::string & action) const
  {
    // Radian body targets plus degree ear targets. body_control applies per-axis polarity.
    if (action == "SAFETY_OVERRIDE" || action == "COMMAND_STOP") {return {0.0, 0.0, 0.0};}

    const std::regex code_pattern("M([1-4])U([01])I([01])E([01])");
    std::smatch match;
    if (!std::regex_match(action, match, code_pattern)) {return {0.0, 0.0, 0.0};}
    const int m = std::stoi(match[1].str());
    const int u = std::stoi(match[2].str());
    const int i = std::stoi(match[3].str());
    const int e = std::stoi(match[4].str());

    BodyTarget target;
    switch (m) {
      case 1:  // 主动寻找/邀请：轻微左右扫视，耳朵前倾。
        target.yaw = i ? 0.18 : -0.14;
        target.roll = u ? -0.08 : 0.08;
        target.pitch = e ? 0.12 : 0.06;
        target.left_ear_roll = u ? -10.0 : 8.0;
        target.left_ear_pitch = e ? 14.0 : 8.0;
        target.right_ear_roll = u ? 10.0 : -8.0;
        target.right_ear_pitch = e ? 14.0 : 8.0;
        break;
      case 2:  // 视觉/语音回应：开心抬头，紧张时侧倾/偷看。
        target.yaw = (u && i) ? 0.16 : (i ? 0.06 : -0.06);
        target.roll = u ? -0.14 : 0.14;
        target.pitch = e ? 0.16 : 0.06;
        target.left_ear_roll = u ? -16.0 : 12.0;
        target.left_ear_pitch = e ? 18.0 : 8.0;
        target.right_ear_roll = u ? 16.0 : -12.0;
        target.right_ear_pitch = e ? 18.0 : 8.0;
        break;
      case 3:  // 触摸互动：低姿态靠近，负向触摸时回避。
        target.yaw = i ? 0.10 : 0.0;
        target.roll = u ? -0.16 : 0.10;
        target.pitch = u ? -0.08 : 0.18;
        target.left_ear_roll = u ? -18.0 : 16.0;
        target.left_ear_pitch = u ? -8.0 : 20.0;
        target.right_ear_roll = u ? 18.0 : -16.0;
        target.right_ear_pitch = u ? -8.0 : 20.0;
        break;
      case 4:  // 待机/睡眠：睡觉低头，醒来/陪伴略抬头。
      default:
        target.yaw = i ? 0.08 : 0.0;
        target.roll = u ? -0.10 : 0.0;
        target.pitch = e ? 0.08 : -0.22;
        target.left_ear_roll = u ? -8.0 : 0.0;
        target.left_ear_pitch = e ? 8.0 : -16.0;
        target.right_ear_roll = u ? 8.0 : 0.0;
        target.right_ear_pitch = e ? 8.0 : -16.0;
        break;
    }

    // Hand-tuned primary stage poses for the actions used by the live driver.
    if (action == "M4U0I0E0") {return {0.0, 0.0, -0.24, 0.0, -20.0, 0.0, -20.0};}
    if (action == "M4U0I0E1") {return {0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0};}
    if (action == "M4U0I1E0") {return {0.08, 0.0, -0.12, -6.0, -8.0, 6.0, -8.0};}
    if (action == "M2U0I1E1") {return {0.0, 0.16, 0.18, 18.0, 22.0, -18.0, 22.0};}
    if (action == "M2U1I0E1") {return {-0.10, -0.16, 0.10, -16.0, 10.0, 16.0, 10.0};}
    if (action == "M2U1I1E0") {return {0.18, -0.08, 0.14, -12.0, 14.0, 12.0, 14.0};}
    if (action == "M2U1I1E1") {return {0.16, -0.12, 0.08, -20.0, 18.0, 20.0, 18.0};}
    return target;
  }

  void publish_direct_body_target(const std::string & action)
  {
    const auto target = body_target_for_action(action);
    std_msgs::msg::String message;
    std::ostringstream oss;
    if (publish_external_body_target_) {
      oss << "targets " << target.yaw << " " << target.roll << " " << target.pitch << " "
          << target.left_ear_roll << " " << target.left_ear_pitch << " "
          << target.right_ear_roll << " " << target.right_ear_pitch;
    } else {
      if (!body_mit_enabled_) {
        std_msgs::msg::String enable;
        enable.data = "mit_on";
        motion_pub_->publish(enable);
        body_mit_enabled_ = true;
      }
      oss << "body_target " << target.yaw << " " << target.roll << " " << target.pitch;
    }
    message.data = oss.str();
    motion_pub_->publish(message);
  }

  void publish_motion(const std::string & action)
  {
    if (action == last_action_) {return;}
    last_action_ = action;
    if (publish_body_motion_) {
      if (publish_direct_body_target_) {
        publish_direct_body_target(action);
      } else {
        std_msgs::msg::String message;
        message.data = (action == "SAFETY_OVERRIDE" || action == "COMMAND_STOP") ? "stop" : action;
        motion_pub_->publish(message);
      }
    }
    publish_audio_for_action(action);
  }

  std::vector<fs::path> audio_candidates(const std::string & action) const
  {
    std::vector<fs::path> files;
    for (const auto * ext : {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".mp4"}) {
      const auto path = audio_assets_root_ / (action + ext);
      if (fs::is_regular_file(path)) {files.push_back(path);}
    }
    const auto directory = audio_assets_root_ / action;
    if (fs::is_directory(directory)) {
      for (const auto & entry : fs::directory_iterator(directory)) {
        if (!entry.is_regular_file()) {continue;}
        const auto ext = entry.path().extension().string();
        if (ext == ".wav" || ext == ".mp3" || ext == ".ogg" || ext == ".flac" || ext == ".m4a" ||
          ext == ".mp4") {files.push_back(entry.path());}
      }
    }
    std::sort(files.begin(), files.end()); return files;
  }

  void publish_audio_for_action(const std::string & action)
  {
    const bool stop = action == "SAFETY_OVERRIDE" || action == "COMMAND_STOP";
    const auto files = stop ? std::vector<fs::path>{} : audio_candidates(action);
    std::string selected;
    if (!files.empty()) {
      auto & index = audio_variant_index_[action]; selected = files[index % files.size()].string();
      ++index;
    }
    if (publish_audio_events_) {
      std_msgs::msg::String event;
      event.data = "{\"action_code\":\"" + action + "\",\"event\":\"" +
        (stop ? "stop" : "action_changed") + "\",\"asset\":\"" + selected + "\"}";
      audio_event_pub_->publish(event);
    }
    if (!play_action_audio_) {return;}
    std_msgs::msg::String command;
    if (stop) {command.data = "stop";} else if (!selected.empty()) {
      command.data = "play " + selected;
    } else {return;}
    speaker_pub_->publish(command);
  }

  void expression_for_action(const std::string & action, std::string & category, int & first, int & last) const
  {
    category = "normal"; first = 0; last = 15;
    if (action == "COMMAND_STOP") {return;}
    if (action == "SAFETY_OVERRIDE") {category = "serious"; return;}
    if (action == "M4U0I0E0") {category = "sleepy"; first = 7; last = 14; return;}
    if (action == "M4U0I1E0") {category = "sleepy"; return;}
    if (action == "M2U0I1E1") {category = "happy"; return;}
    if (action == "M2U1I0E1") {category = "excited"; return;}
    if (action == "M2U1I1E0") {category = "serious"; return;}
    if (action == "M2U1I1E1") {category = "dizzy"; return;}

    const std::regex code_pattern("M([1-4])U([01])I([01])E([01])");
    std::smatch match;
    if (!std::regex_match(action, match, code_pattern)) {return;}
    const int m = std::stoi(match[1].str());
    const int u = std::stoi(match[2].str());
    const int i = std::stoi(match[3].str());
    const int e = std::stoi(match[4].str());

    if (u && i && e) {category = "dizzy"; return;}
    if (u && !e) {category = "serious"; return;}
    if (u && e) {category = "excited"; return;}
    if (!u && e && (m == 2 || m == 3)) {category = "happy"; return;}
    if (m == 4 && !e) {category = "sleepy"; return;}
    if (m == 1 && i) {category = "dizzy"; return;}
  }

  void publish_expression_frame()
  {
    if (!publish_esp32_expression_ || last_action_.empty()) {return;}
    std::string category; int first = 0; int last = 15;
    expression_for_action(last_action_, category, first, last);
    if (last_expression_action_ != last_action_) {
      expression_frame_ = first; last_expression_action_ = last_action_;
    }
    if (expression_frame_ < first || expression_frame_ > last) {expression_frame_ = first;}
    std::ostringstream name;
    name << "frame_" << std::setw(2) << std::setfill('0') << expression_frame_ << ".png";
    const auto path = agent_root_ / "sim" / "assets" / "emotion_frames" / category / name.str();
    if (fs::is_regular_file(path)) {
      std_msgs::msg::String command; command.data = "image " + path.string();
      display_pub_->publish(command);
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "expression frame does not exist: %s",
          path.c_str());
    }
    expression_frame_ = expression_frame_ >= last ? first : expression_frame_ + 1;
  }

  void publish_status()
  {
    std::string process = start_pipeline_ ? "running" : "external";
    if (child_pid_ > 0) {
      int status = 0;
      if (waitpid(child_pid_, &status, WNOHANG) == child_pid_) {
        process = "exited";
        child_pid_ = -1;
      }
    }
    std_msgs::msg::String message;
    std::string web_process = start_web_ ? "running" : "disabled";
    if (web_pid_ > 0) {
      int web_status = 0; if (waitpid(web_pid_, &web_status, WNOHANG) == web_pid_) {
        web_process = "exited"; web_pid_ = -1;
      }
    }
    message.data = "{\"process\":\"" + process + "\",\"web_process\":\"" + web_process +
      "\",\"web_url\":\"http://" + web_host_ + ":" + std::to_string(web_port_) +
      "\",\"last_action\":\"" +
      last_action_ + "\",\"decision_path\":\"" + decision_path_.string() + "\"}";
    status_pub_->publish(message);
  }

  fs::path agent_root_, decision_path_, audio_assets_root_;
  std::string python_executable_;
  bool start_pipeline_{true}, publish_body_motion_{true}, publish_direct_body_target_{false};
  bool publish_external_body_target_{false};
  bool publish_esp32_expression_{true};
  bool publish_audio_events_{true}, play_action_audio_{true};
  bool start_web_{true}, open_browser_{false}, body_mit_enabled_{false};
  double expression_fps_{1.0};
  bool connect_camera_api_{true}, connect_audio_api_{true};
  std::string camera_topic_, audio_topic_;
  int audio_sample_rate_{16000}, audio_channels_{2};
  std::string web_host_; int web_port_{8765};
  pid_t child_pid_{-1}, web_pid_{-1};
  std::map<std::string, size_t> audio_variant_index_;
  std::string last_payload_, last_action_, last_expression_action_;
  int expression_frame_{0};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr decision_pub_, status_pub_, motion_pub_,
    display_pub_, speaker_pub_, audio_event_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr override_sub_, web_control_sub_;
  rclcpp::TimerBase::SharedPtr poll_timer_, status_timer_, expression_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::BangbooUpperComputerNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("bangboo_upper_computer_node"), "%s", error.what());
  }
  rclcpp::shutdown();
  return 0;
}
