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
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/int16_multi_array.hpp>
#include <std_msgs/msg/multi_array_dimension.hpp>
#include <std_msgs/msg/string.hpp>

namespace bangboo_body
{
namespace
{
constexpr uint8_t kAudioMagic0 = 0xAA;
constexpr uint8_t kAudioMagic1 = 0x55;
constexpr uint8_t kAudioType0 = 'A';
constexpr uint8_t kAudioType1 = 'U';
constexpr size_t kAudioHeaderSize = 12;

constexpr uint8_t kHostMagic0 = 'B';
constexpr uint8_t kHostMagic1 = 'B';
constexpr uint8_t kHostMagic2 = 'S';
constexpr uint8_t kHostMagic3 = '1';
constexpr size_t kHostPacketHeaderSize = 12;
constexpr uint8_t kHostPacketFlagAck = 0x01;
constexpr uint8_t kHostPacketFrameRgb565 = 0x01;
constexpr uint8_t kHostPacketAudioPcm = 0x02;
constexpr uint8_t kHostPacketDisplayBrightness = 0x03;
constexpr uint8_t kHostPacketSpeakerVolume = 0x04;
constexpr uint8_t kHostPacketClearDisplay = 0x05;
constexpr uint8_t kHostPacketSpeakerStop = 0x06;
constexpr uint8_t kHostPacketExpression = 0x07;
constexpr uint8_t kHostPacketPing = 0x7F;
constexpr uint8_t kFrameFormatRgb565Le = 0x01;
constexpr uint8_t kAudioFormatPcmS16Le = 0x01;
constexpr uint16_t kSpeakerSampleRate = 16000;
constexpr uint8_t kSpeakerBitsPerSample = 16;
constexpr uint8_t kSpeakerChannels = 1;
constexpr size_t kHostFramePayloadHeaderSize = 8;
constexpr size_t kHostAudioPayloadHeaderSize = 8;
constexpr size_t kHostExpressionPayloadSize = 12;
constexpr size_t kHostAudioChunkMaxBytes = 2048;
constexpr uint32_t kExpressionManifestCrc32 = 0x2CE98DE7U;
constexpr uint16_t kExpressionOptionLoop = 0x0001U;

uint16_t expression_id_for_path(const std::string & path)
{
  static constexpr std::array<std::pair<const char *, uint16_t>, 10> action_ids {{
    {"M1U0I1E0", 1}, {"M1U0I1E1", 2}, {"M2U0I1E0", 3},
    {"M2U1I1E0", 4}, {"M2U1I1E1", 5}, {"M3U1I1E0", 6},
    {"M3U1I1E1", 7}, {"M4U0I0E0", 8}, {"M4U0I0E1", 9},
    {"M4U0I1E0", 10},
  }};
  for (const auto & item : action_ids) {
    if (path.find(item.first) != std::string::npos) {
      return item.second;
    }
  }
  for (uint16_t index = 1; index <= 7; ++index) {
    const std::string marker = "/" + std::to_string(index) + ". ";
    if (path.find(marker) != std::string::npos) {
      return static_cast<uint16_t>(10 + index);
    }
  }
  return 0;
}

std::string errno_string(const std::string & prefix)
{
  return prefix + ": " + std::strerror(errno);
}

speed_t baud_to_constant(const int baud)
{
  switch (baud) {
    case 9600:
      return B9600;
    case 19200:
      return B19200;
    case 38400:
      return B38400;
    case 57600:
      return B57600;
    case 115200:
      return B115200;
    case 230400:
      return B230400;
    case 460800:
      return B460800;
    case 921600:
      return B921600;
    default:
      throw std::invalid_argument("unsupported baud rate: " + std::to_string(baud));
  }
}

bool contains_case_insensitive(std::string text, std::string needle)
{
  for (auto & ch : text) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  for (auto & ch : needle) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return text.find(needle) != std::string::npos;
}

std::string discover_esp32_port()
{
  const std::filesystem::path by_id_dir("/dev/serial/by-id");
  if (!std::filesystem::exists(by_id_dir)) {
    throw std::runtime_error(
          "/dev/serial/by-id does not exist; connect ESP32-S3 or pass port:=/dev/ttyACMx");
  }

  std::vector<std::filesystem::path> candidates;
  for (const auto & entry : std::filesystem::directory_iterator(by_id_dir)) {
    const auto name = entry.path().filename().string();
    if (contains_case_insensitive(name, "espressif") || contains_case_insensitive(name, "esp32")) {
      candidates.push_back(entry.path());
    }
  }

  if (candidates.empty()) {
    throw std::runtime_error(
          "failed to auto-discover ESP32-S3 serial port under /dev/serial/by-id");
  }
  if (candidates.size() > 1) {
    std::ostringstream oss;
    oss << "multiple ESP32-like serial ports found:";
    for (const auto & candidate : candidates) {
      oss << ' ' << candidate.string();
    }
    oss << "; pass port:=<device> explicitly";
    throw std::runtime_error(oss.str());
  }
  return candidates.front().string();
}

uint16_t read_le_u16(const std::vector<uint8_t> & data, size_t offset)
{
  return static_cast<uint16_t>(data[offset] | (data[offset + 1] << 8));
}

void write_le_u16(std::vector<uint8_t> & data, size_t offset, uint16_t value)
{
  data[offset] = static_cast<uint8_t>(value & 0xFF);
  data[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFF);
}

void write_le_u32(std::vector<uint8_t> & data, size_t offset, uint32_t value)
{
  data[offset] = static_cast<uint8_t>(value & 0xFF);
  data[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFF);
  data[offset + 2] = static_cast<uint8_t>((value >> 16) & 0xFF);
  data[offset + 3] = static_cast<uint8_t>((value >> 24) & 0xFF);
}

std::string trim_copy(const std::string & text)
{
  const auto begin = text.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) {
    return "";
  }
  const auto end = text.find_last_not_of(" \t\r\n");
  return text.substr(begin, end - begin + 1);
}

std::string lower_copy(std::string text)
{
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) {
      return static_cast<char>(std::tolower(ch));
  });
  return text;
}

bool command_available(const std::string & executable)
{
  const std::string probe = "command -v " + executable + " >/dev/null 2>&1";
  return std::system(probe.c_str()) == 0;
}

int16_t read_le_i16(const uint8_t * data)
{
  return static_cast<int16_t>(static_cast<uint16_t>(data[0] | (data[1] << 8)));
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

bool open_terminal_command(
  const std::string & shell_cmd, const std::string & label, const rclcpp::Logger & logger)
{
  const std::array<std::pair<std::string, std::string>, 4> commands = {
    std::make_pair("gnome-terminal", "gnome-terminal -- " + shell_cmd + " >/dev/null 2>&1 &"),
    std::make_pair("konsole", "konsole -e " + shell_cmd + " >/dev/null 2>&1 &"),
    std::make_pair(
      "xfce4-terminal", "xfce4-terminal -e \"" + shell_cmd + "\" >/dev/null 2>&1 &"),
    std::make_pair("xterm", "xterm -e " + shell_cmd + " >/dev/null 2>&1 &")};

  for (const auto & [executable, command] : commands) {
    const auto probe = "command -v " + executable + " >/dev/null 2>&1";
    if (std::system(probe.c_str()) == 0 && std::system(command.c_str()) == 0) {
      return true;
    }
  }
  RCLCPP_WARN(logger, "failed to open %s terminal", label.c_str());
  return false;
}
}  // namespace

class SerialPort
{
public:
  void open_port(const std::string & port_name, int baud_rate, bool dtr, bool rts)
  {
    fd_ = open(port_name.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
      throw std::runtime_error(errno_string("failed to open serial port " + port_name));
    }

    termios tty {};
    if (tcgetattr(fd_, &tty) != 0) {
      throw std::runtime_error(errno_string("failed to read serial settings"));
    }

    cfmakeraw(&tty);
    const auto baud = baud_to_constant(baud_rate);
    cfsetispeed(&tty, baud);
    cfsetospeed(&tty, baud);

    tty.c_cflag |= static_cast<tcflag_t>(CLOCAL | CREAD);
    tty.c_cflag &= static_cast<tcflag_t>(~CSIZE);
    tty.c_cflag |= CS8;
    tty.c_cflag &= static_cast<tcflag_t>(~PARENB);
    tty.c_cflag &= static_cast<tcflag_t>(~CSTOPB);
    tty.c_cflag &= static_cast<tcflag_t>(~CRTSCTS);
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 0;

    if (tcsetattr(fd_, TCSANOW, &tty) != 0) {
      throw std::runtime_error(errno_string("failed to apply serial settings"));
    }

    set_modem_lines(dtr, rts);
    tcflush(fd_, TCIOFLUSH);
  }

  ~SerialPort()
  {
    close_port();
  }

  int fd() const {return fd_;}
  bool is_open() const {return fd_ >= 0;}

  void close_port()
  {
    if (fd_ >= 0) {
      tcflush(fd_, TCIOFLUSH);
      close(fd_);
      fd_ = -1;
    }
  }

  bool write_all(const uint8_t * data, size_t size)
  {
    std::lock_guard<std::mutex> lock(write_mutex_);
    size_t written = 0;
    while (written < size) {
      const auto ret = write(fd_, data + written, size - written);
      if (ret < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        return false;
      }
      if (ret == 0) {
        return false;
      }
      written += static_cast<size_t>(ret);
    }
    return true;
  }

private:
  void set_modem_lines(bool dtr, bool rts)
  {
    int status = 0;
    if (ioctl(fd_, TIOCMGET, &status) != 0) {
      return;
    }
    if (dtr) {
      status |= TIOCM_DTR;
    } else {
      status &= ~TIOCM_DTR;
    }
    if (rts) {
      status |= TIOCM_RTS;
    } else {
      status &= ~TIOCM_RTS;
    }
    ioctl(fd_, TIOCMSET, &status);
  }

  int fd_{-1};
  std::mutex write_mutex_;
};

class Esp32SerialNode : public rclcpp::Node
{
public:
  Esp32SerialNode()
  : Node("esp32_serial_node")
  {
    load_parameters();
    if (port_name_ == "auto") {
      port_name_ = discover_esp32_port();
      RCLCPP_INFO(get_logger(), "auto-discovered ESP32 serial port: %s", port_name_.c_str());
    }

    serial_.open_port(port_name_, baud_rate_, dtr_, rts_);
    setup_publishers_and_subscribers();
    setup_optional_windows();
    if (apply_startup_output_settings_) {
      send_u8_packet(kHostPacketDisplayBrightness, default_brightness_, "display_brightness_sent");
      if (enable_speaker_output_) {
        send_u8_packet(kHostPacketSpeakerVolume, default_volume_, "speaker_volume_sent");
      }
    }

    running_.store(true);
    rx_thread_ = std::thread([this]() {receive_loop();});

    RCLCPP_INFO(
      get_logger(),
      "ESP32-S3 microphone receiver ready. port=%s baud=%d audio_topic=%s audio_info_topic=%s",
      port_name_.c_str(), baud_rate_, audio_topic_.c_str(), audio_info_topic_.c_str());
  }

  ~Esp32SerialNode() override
  {
    if (enable_speaker_output_) {
      request_speaker_stop();
      join_speaker_thread();
    }
    running_.store(false);
    serial_.close_port();
    if (rx_thread_.joinable()) {
      rx_thread_.join();
    }
    if (show_audio_window_) {
      cv::destroyWindow(audio_window_name_);
    }
  }

private:
  void load_parameters()
  {
    port_name_ = declare_parameter<std::string>("port", "auto");
    baud_rate_ = declare_parameter<int>("baud_rate", 115200);
    dtr_ = declare_parameter<bool>("dtr", true);
    rts_ = declare_parameter<bool>("rts", true);

    enable_audio_ = declare_parameter<bool>("enable_audio", true);
    audio_topic_ = declare_parameter<std::string>("audio_topic", "esp32_audio/pcm_s16le");
    audio_info_topic_ = declare_parameter<std::string>("audio_info_topic", "esp32_audio/info");
    audio_log_path_ = declare_parameter<std::string>(
      "audio_log_path", "/tmp/esp32_audio_packets.log");
    open_audio_terminal_ = declare_parameter<bool>("open_audio_terminal", true);
    show_audio_window_ = declare_parameter<bool>("show_audio_window", true);
    audio_window_name_ = declare_parameter<std::string>(
      "audio_window_name", "ESP32 Microphone Waveform");
    audio_window_samples_ = declare_parameter<int>("audio_window_samples", 1600);
    audio_window_period_ms_ = declare_parameter<int>("audio_window_period_ms", 33);
    max_audio_payload_bytes_ = declare_parameter<int>("max_audio_payload_bytes", 4096);

    status_topic_ = declare_parameter<std::string>("status_topic", "esp32_serial/status");
    display_command_topic_ = declare_parameter<std::string>(
      "display_command_topic", "esp32/display_command");
    speaker_command_topic_ = declare_parameter<std::string>(
      "speaker_command_topic", "esp32/speaker_command");
    enable_speaker_output_ = declare_parameter<bool>("enable_speaker_output", false);
    test_image_path_ = declare_parameter<std::string>("test_image_path", "");
    test_audio_path_ = declare_parameter<std::string>(
      "test_audio_path", "");
    panel_width_ = declare_parameter<int>("panel_width", 96);
    panel_height_ = declare_parameter<int>("panel_height", 48);
    default_brightness_ = declare_parameter<int>("default_brightness", 50);
    default_volume_ = declare_parameter<int>("default_volume", 60);
    audio_chunk_bytes_ = declare_parameter<int>(
      "speaker_audio_chunk_bytes", static_cast<int>(kHostAudioChunkMaxBytes));
    realtime_audio_stream_ = declare_parameter<bool>("realtime_audio_stream", true);
    apply_startup_output_settings_ = declare_parameter<bool>("apply_startup_output_settings", true);
  }

  void setup_publishers_and_subscribers()
  {
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(20));
    audio_pub_ = create_publisher<std_msgs::msg::Int16MultiArray>(audio_topic_, rclcpp::QoS(20));
    audio_info_pub_ = create_publisher<std_msgs::msg::String>(audio_info_topic_, rclcpp::QoS(20));
    display_command_sub_ = create_subscription<std_msgs::msg::String>(
      display_command_topic_, rclcpp::QoS(10),
      [this](const std_msgs::msg::String::SharedPtr msg) {
        handle_display_command(msg->data);
      });
    if (enable_speaker_output_) {
      speaker_command_sub_ = create_subscription<std_msgs::msg::String>(
        speaker_command_topic_, rclcpp::QoS(10),
        [this](const std_msgs::msg::String::SharedPtr msg) {
          handle_speaker_command(msg->data);
        });
    } else {
      RCLCPP_INFO(
        get_logger(),
        "ESP32 speaker output disabled; /esp32/speaker_command is owned by raspi_audio_node");
    }
  }

  void setup_optional_windows()
  {
    audio_log_.open(audio_log_path_, std::ios::out | std::ios::trunc);
    if (!audio_log_.is_open()) {
      throw std::runtime_error("failed to open audio log: " + audio_log_path_);
    }
    audio_log_ << "ESP32 microphone packets" << std::endl;

    if (show_audio_window_) {
      cv::namedWindow(audio_window_name_, cv::WINDOW_AUTOSIZE);
      audio_window_timer_ = create_wall_timer(
        std::chrono::milliseconds(std::max(10, audio_window_period_ms_)),
        [this]() {draw_audio_waveform();});
    }
    if (open_audio_terminal_) {
      open_audio_log_terminal();
    }
  }

  void open_audio_log_terminal()
  {
    const std::string script = "echo ESP32 microphone packets; tail -n +1 -f " +
      shell_quote(audio_log_path_);
    const std::string command = "bash -lc " + shell_quote(script);
    if (!open_terminal_command(command, "ESP32 audio log", get_logger())) {
      RCLCPP_WARN(get_logger(), "run manually: tail -f %s", audio_log_path_.c_str());
    }
  }


  uint16_t next_packet_seq()
  {
    return packet_seq_.fetch_add(1, std::memory_order_relaxed);
  }

  bool send_host_packet(uint8_t type, uint8_t flags, const std::vector<uint8_t> & payload)
  {
    const uint16_t seq = next_packet_seq();
    std::vector<uint8_t> packet(kHostPacketHeaderSize + payload.size());
    packet[0] = kHostMagic0;
    packet[1] = kHostMagic1;
    packet[2] = kHostMagic2;
    packet[3] = kHostMagic3;
    packet[4] = type;
    packet[5] = flags;
    write_le_u16(packet, 6, seq);
    write_le_u32(packet, 8, static_cast<uint32_t>(payload.size()));
    std::copy(payload.begin(), payload.end(), packet.begin() + kHostPacketHeaderSize);

    if (!serial_.write_all(packet.data(), packet.size())) {
      RCLCPP_ERROR(get_logger(), "%s", errno_string("failed to send ESP32 stream packet").c_str());
      return false;
    }
    return true;
  }

  bool parse_int_argument(const std::string & text, int & value) const
  {
    try {
      size_t consumed = 0;
      const int parsed = std::stoi(text, &consumed);
      if (consumed != trim_copy(text).size()) {
        return false;
      }
      value = parsed;
      return true;
    } catch (const std::exception &) {
      return false;
    }
  }

  bool send_u8_packet(uint8_t type, int value, const std::string & label)
  {
    const int clamped = std::clamp(value, 0, 100);
    if (send_host_packet(type, 0, {static_cast<uint8_t>(clamped)})) {
      publish_status(label + "=" + std::to_string(clamped));
      return true;
    }
    return false;
  }

  void send_ping()
  {
    if (send_host_packet(kHostPacketPing, 0, {})) {
      publish_status("host_ping_sent");
    }
  }

  void clear_display()
  {
    if (send_host_packet(kHostPacketClearDisplay, 0, {})) {
      publish_status("display_clear_sent");
    }
  }

  void stop_speaker()
  {
    request_speaker_stop();
    if (send_host_packet(kHostPacketSpeakerStop, 0, {})) {
      publish_status("speaker_stop_sent");
    }
  }

  bool send_expression_frame(const std::string & path, int frame)
  {
    const uint16_t expression_id = expression_id_for_path(path);
    if (expression_id == 0) {
      RCLCPP_ERROR(get_logger(), "Lottie asset is absent from ESP32 manifest: %s", path.c_str());
      return false;
    }
    if (frame < 0 || frame > 0xFFFF) {
      RCLCPP_ERROR(get_logger(), "Lottie frame is outside uint16 range: %d", frame);
      return false;
    }

    std::vector<uint8_t> payload(kHostExpressionPayloadSize, 0);
    write_le_u32(payload, 0, kExpressionManifestCrc32);
    write_le_u16(payload, 4, expression_id);
    write_le_u16(payload, 6, static_cast<uint16_t>(frame));
    write_le_u16(payload, 8, kExpressionOptionLoop);
    const bool asset_changed = expression_id != last_expression_id_;
    const uint8_t flags = asset_changed ? kHostPacketFlagAck : 0;
    if (!send_host_packet(kHostPacketExpression, flags, payload)) {
      return false;
    }
    if (asset_changed) {
      last_expression_id_ = expression_id;
      publish_status("expression_stream_v2 id=" + std::to_string(expression_id) +
        " frame=" + std::to_string(frame) + " manifest=0x2CE98DE7");
    }
    return true;
  }

  bool send_display_image(const std::string & path)
  {
    const int width = std::max(1, panel_width_);
    const int height = std::max(1, panel_height_);
    cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty()) {
      RCLCPP_ERROR(get_logger(), "failed to read display image: %s", path.c_str());
      return false;
    }

    cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
    const double scale = std::min(
      static_cast<double>(width) / static_cast<double>(image.cols),
      static_cast<double>(height) / static_cast<double>(image.rows));
    const int scaled_width = std::max(1, static_cast<int>(std::round(image.cols * scale)));
    const int scaled_height = std::max(1, static_cast<int>(std::round(image.rows * scale)));
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(scaled_width, scaled_height), 0.0, 0.0, cv::INTER_AREA);
    const int x = (width - scaled_width) / 2;
    const int y = (height - scaled_height) / 2;
    resized.copyTo(canvas(cv::Rect(x, y, scaled_width, scaled_height)));

    std::vector<uint8_t> payload(kHostFramePayloadHeaderSize +
      static_cast<size_t>(width * height * 2));
    write_le_u16(payload, 0, static_cast<uint16_t>(width));
    write_le_u16(payload, 2, static_cast<uint16_t>(height));
    payload[4] = kFrameFormatRgb565Le;
    payload[5] = 0;
    payload[6] = 0;
    payload[7] = 0;

    size_t out = kHostFramePayloadHeaderSize;
    for (int row = 0; row < height; ++row) {
      const auto * pixels = canvas.ptr<cv::Vec3b>(row);
      for (int col = 0; col < width; ++col) {
        const uint8_t b = pixels[col][0];
        const uint8_t g = pixels[col][1];
        const uint8_t r = pixels[col][2];
        const uint16_t rgb565 = static_cast<uint16_t>(
          ((static_cast<uint16_t>(r) & 0xF8) << 8) |
          ((static_cast<uint16_t>(g) & 0xFC) << 3) |
          (static_cast<uint16_t>(b) >> 3));
        payload[out++] = static_cast<uint8_t>(rgb565 & 0xFF);
        payload[out++] = static_cast<uint8_t>((rgb565 >> 8) & 0xFF);
      }
    }

    if (send_host_packet(kHostPacketFrameRgb565, kHostPacketFlagAck, payload)) {
      publish_status("display_frame_sent path=" + path);
      return true;
    }
    return false;
  }

  std::string audio_decode_command(const std::string & path) const
  {
    if (command_available("gst-launch-1.0")) {
      return "gst-launch-1.0 -q filesrc location=" + shell_quote(path) +
             " ! decodebin ! audioconvert ! audioresample ! "
             "audio/x-raw,format=S16LE,rate=16000,channels=1 ! fdsink fd=1";
    }
    if (command_available("ffmpeg")) {
      return "ffmpeg -v error -i " + shell_quote(path) +
             " -vn -f s16le -acodec pcm_s16le -ac 1 -ar 16000 -";
    }
    return "";
  }

  void request_speaker_stop()
  {
    speaker_stop_requested_.store(true, std::memory_order_relaxed);
  }

  void join_speaker_thread()
  {
    std::lock_guard<std::mutex> lock(speaker_thread_mutex_);
    if (speaker_thread_.joinable()) {
      speaker_thread_.join();
    }
  }

  void start_audio_playback(const std::string & path)
  {
    request_speaker_stop();
    join_speaker_thread();
    speaker_stop_requested_.store(false, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(speaker_thread_mutex_);
      speaker_thread_ = std::thread([this, path]() {stream_audio_file(path);});
    }
  }

  void stream_audio_file(const std::string & path)
  {
    const std::string command = audio_decode_command(path);
    if (command.empty()) {
      RCLCPP_ERROR(
        get_logger(), "no MP4 audio decoder found; install gst-launch-1.0 or ffmpeg");
      return;
    }

    FILE * pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
      RCLCPP_ERROR(get_logger(), "failed to start audio decoder for: %s", path.c_str());
      return;
    }

    const size_t chunk_bytes = static_cast<size_t>(
      std::clamp(audio_chunk_bytes_, 2, static_cast<int>(kHostAudioChunkMaxBytes)) & ~1);
    std::vector<uint8_t> pcm(chunk_bytes);
    const auto chunk_period = std::chrono::duration<double>(
      static_cast<double>(chunk_bytes) /
      static_cast<double>(kSpeakerSampleRate * kSpeakerChannels * sizeof(int16_t)));

    publish_status("speaker_stream_started path=" + path);
    while (!speaker_stop_requested_.load(std::memory_order_relaxed)) {
      const size_t nread = fread(pcm.data(), 1, pcm.size(), pipe);
      if (nread == 0) {
        break;
      }
      const size_t aligned = nread & ~static_cast<size_t>(1);
      if (aligned == 0) {
        continue;
      }

      std::vector<uint8_t> payload(kHostAudioPayloadHeaderSize + aligned);
      write_le_u16(payload, 0, kSpeakerSampleRate);
      payload[2] = kSpeakerChannels;
      payload[3] = kSpeakerBitsPerSample;
      payload[4] = kAudioFormatPcmS16Le;
      payload[5] = 0;
      payload[6] = 0;
      payload[7] = 0;
      std::copy(pcm.begin(), pcm.begin() + static_cast<std::ptrdiff_t>(aligned),
        payload.begin() + kHostAudioPayloadHeaderSize);

      if (!send_host_packet(kHostPacketAudioPcm, 0, payload)) {
        break;
      }
      if (realtime_audio_stream_) {
        std::this_thread::sleep_for(chunk_period);
      }
    }

    const int status = pclose(pipe);
    if (speaker_stop_requested_.load(std::memory_order_relaxed)) {
      publish_status("speaker_stream_stopped path=" + path);
    } else if (status == 0) {
      publish_status("speaker_stream_finished path=" + path);
    } else {
      RCLCPP_WARN(get_logger(), "audio decoder exited with status=%d for: %s", status,
          path.c_str());
    }
  }

  void handle_display_command(const std::string & command_text)
  {
    const std::string command = trim_copy(command_text);
    const std::string normalized = lower_copy(command);
    if (normalized.empty() || normalized == "test") {
      send_display_image(test_image_path_);
      return;
    }
    if (normalized == "clear") {
      clear_display();
      return;
    }
    if (normalized == "ping") {
      send_ping();
      return;
    }

    const auto space = command.find_first_of(" \t");
    const std::string verb = lower_copy(space == std::string::npos ? command : command.substr(0,
        space));
    const std::string arg = space == std::string::npos ? "" : trim_copy(command.substr(space + 1));
    if (verb == "lottie" && !arg.empty()) {
      const auto separator = arg.find_last_of(" \t");
      if (separator == std::string::npos) {
        RCLCPP_WARN(get_logger(), "expected lottie <json path> <frame>: %s", arg.c_str());
        return;
      }
      const std::string path = trim_copy(arg.substr(0, separator));
      int frame = 0;
      if (path.empty() || !parse_int_argument(arg.substr(separator + 1), frame)) {
        RCLCPP_WARN(get_logger(), "invalid Lottie command: %s", arg.c_str());
        return;
      }
      send_expression_frame(path, frame);
      return;
    }
    if ((verb == "image" || verb == "show") && !arg.empty()) {
      send_display_image(arg);
      return;
    }
    if (verb == "brightness" && !arg.empty()) {
      int value = 0;
      if (!parse_int_argument(arg, value)) {
        RCLCPP_WARN(get_logger(), "invalid brightness value: %s", arg.c_str());
        return;
      }
      send_u8_packet(kHostPacketDisplayBrightness, value, "display_brightness_sent");
      return;
    }
    RCLCPP_WARN(get_logger(), "unknown display command: %s", command_text.c_str());
  }

  void handle_speaker_command(const std::string & command_text)
  {
    const std::string command = trim_copy(command_text);
    const std::string normalized = lower_copy(command);
    if (normalized.empty() || normalized == "test" || normalized == "play") {
      start_audio_playback(test_audio_path_);
      return;
    }
    if (normalized == "stop") {
      stop_speaker();
      return;
    }
    if (normalized == "ping") {
      send_ping();
      return;
    }

    const auto space = command.find_first_of(" \t");
    const std::string verb = lower_copy(space == std::string::npos ? command : command.substr(0,
        space));
    const std::string arg = space == std::string::npos ? "" : trim_copy(command.substr(space + 1));
    if (verb == "play" && !arg.empty()) {
      start_audio_playback(arg);
      return;
    }
    if (verb == "volume" && !arg.empty()) {
      int value = 0;
      if (!parse_int_argument(arg, value)) {
        RCLCPP_WARN(get_logger(), "invalid volume value: %s", arg.c_str());
        return;
      }
      send_u8_packet(kHostPacketSpeakerVolume, value, "speaker_volume_sent");
      return;
    }
    RCLCPP_WARN(get_logger(), "unknown speaker command: %s", command_text.c_str());
  }

  void receive_loop()
  {
    std::array<uint8_t, 512> buffer {};
    while (rclcpp::ok() && running_.load()) {
      fd_set readfds;
      FD_ZERO(&readfds);
      FD_SET(serial_.fd(), &readfds);

      timeval timeout {};
      timeout.tv_sec = 0;
      timeout.tv_usec = 100000;

      const int ready = select(serial_.fd() + 1, &readfds, nullptr, nullptr, &timeout);
      if (ready < 0) {
        if (errno != EINTR && running_.load()) {
          RCLCPP_ERROR(get_logger(), "%s", errno_string("failed waiting for ESP32 data").c_str());
        }
        continue;
      }
      if (ready == 0 || !FD_ISSET(serial_.fd(), &readfds)) {
        continue;
      }

      const auto nbytes = read(serial_.fd(), buffer.data(), buffer.size());
      if (nbytes > 0) {
        ingest_bytes(buffer.data(), static_cast<size_t>(nbytes));
        continue;
      }
      if (nbytes < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        RCLCPP_ERROR(get_logger(), "%s", errno_string("failed to read ESP32 data").c_str());
      }
    }
  }

  void ingest_bytes(const uint8_t * data, size_t size)
  {
    rx_buffer_.insert(rx_buffer_.end(), data, data + size);
    while (!rx_buffer_.empty()) {
      if (enable_audio_ && rx_buffer_[0] == kAudioMagic0) {
        if (rx_buffer_.size() < 2) {
          return;
        }
        if (rx_buffer_[1] == kAudioMagic1) {
          if (!try_parse_audio_packet()) {
            return;
          }
          continue;
        }
      }
      consume_text_byte(rx_buffer_.front());
      rx_buffer_.erase(rx_buffer_.begin());
    }
  }

  bool try_parse_audio_packet()
  {
    if (rx_buffer_.size() < kAudioHeaderSize) {
      return false;
    }
    if (rx_buffer_[2] != kAudioType0 || rx_buffer_[3] != kAudioType1) {
      rx_buffer_.erase(rx_buffer_.begin());
      return true;
    }

    const auto seq = read_le_u16(rx_buffer_, 4);
    const auto payload_len = read_le_u16(rx_buffer_, 6);
    const auto sample_rate = read_le_u16(rx_buffer_, 8);
    const auto channels = rx_buffer_[10];
    const auto bits_per_sample = rx_buffer_[11];
    const auto max_payload = static_cast<uint16_t>(std::max(64, max_audio_payload_bytes_));

    if (payload_len == 0 || payload_len > max_payload || payload_len % sizeof(int16_t) != 0 ||
      channels == 0 || bits_per_sample != 16)
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "drop malformed audio header: seq=%u len=%u rate=%u channels=%u bits=%u",
        seq, payload_len, sample_rate, channels, bits_per_sample);
      rx_buffer_.erase(rx_buffer_.begin());
      return true;
    }

    const auto packet_size = kAudioHeaderSize + static_cast<size_t>(payload_len);
    if (rx_buffer_.size() < packet_size) {
      return false;
    }

    publish_audio_packet(seq, sample_rate, channels, bits_per_sample, payload_len,
      rx_buffer_.data() + kAudioHeaderSize);
    rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + packet_size);
    return true;
  }

  void consume_text_byte(uint8_t byte)
  {
    const char ch = static_cast<char>(byte);
    if (ch == '\r') {
      return;
    }
    if (ch == '\n') {
      publish_text_line();
      text_line_.clear();
      return;
    }
    if (byte == 0 || (byte < 0x20 && ch != '\t') || byte >= 0x7F) {
      return;
    }
    if (text_line_.size() < 256) {
      text_line_.push_back(ch);
    } else {
      text_line_.clear();
    }
  }

  void publish_text_line()
  {
    if (text_line_.rfind("BANGBOO:", 0) != 0) {
      return;
    }
    publish_status(text_line_);
  }

  void publish_status(const std::string & text)
  {
    std_msgs::msg::String msg;
    msg.data = text;
    status_pub_->publish(msg);
    RCLCPP_INFO(get_logger(), "%s", text.c_str());
  }

  void publish_audio_packet(
    uint16_t seq, uint16_t sample_rate, uint8_t channels, uint8_t bits_per_sample,
    uint16_t payload_len, const uint8_t * payload)
  {
    const size_t sample_count = payload_len / sizeof(int16_t);
    const size_t frame_count = channels > 0 ? sample_count / channels : 0;

    std_msgs::msg::Int16MultiArray msg;
    msg.layout.dim.push_back(make_dimension("frames", frame_count, sample_count));
    msg.layout.dim.push_back(make_dimension("channels", channels, channels));
    msg.layout.data_offset = 0;
    msg.data.resize(sample_count);

    int peak = 0;
    double sum_squares = 0.0;
    for (size_t i = 0; i < sample_count; ++i) {
      const auto sample = read_le_i16(payload + i * sizeof(int16_t));
      msg.data[i] = sample;
      peak = std::max(peak, std::abs(static_cast<int>(sample)));
      sum_squares += static_cast<double>(sample) * static_cast<double>(sample);
    }

    audio_pub_->publish(msg);
    const auto rms = sample_count > 0 ? std::sqrt(sum_squares / static_cast<double>(sample_count)) :
      0.0;
    publish_audio_info(seq, sample_rate, channels, bits_per_sample, frame_count, peak, rms);
    append_waveform_samples(msg.data, channels);
  }

  std_msgs::msg::MultiArrayDimension make_dimension(
    const std::string & label, size_t size, size_t stride) const
  {
    std_msgs::msg::MultiArrayDimension dim;
    dim.label = label;
    dim.size = static_cast<uint32_t>(size);
    dim.stride = static_cast<uint32_t>(stride);
    return dim;
  }

  void publish_audio_info(
    uint16_t seq, uint16_t sample_rate, uint8_t channels, uint8_t bits_per_sample,
    size_t frame_count, int peak, double rms)
  {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "seq=" << seq
        << " sample_rate=" << sample_rate
        << " channels=" << static_cast<int>(channels)
        << " bits=" << static_cast<int>(bits_per_sample)
        << " frames=" << frame_count
        << " peak=" << peak
        << " rms=" << rms;

    std_msgs::msg::String msg;
    msg.data = oss.str();
    audio_info_pub_->publish(msg);
    if (audio_log_.is_open()) {
      audio_log_ << msg.data << std::endl;
    }
  }

  void append_waveform_samples(const std::vector<int16_t> & samples, uint8_t channels)
  {
    if (!show_audio_window_ || samples.empty()) {
      return;
    }

    std::lock_guard<std::mutex> lock(waveform_mutex_);
    const int channel_count = std::max<int>(1, channels);
    for (size_t i = 0; i < samples.size(); i += static_cast<size_t>(channel_count)) {
      int mixed = 0;
      int count = 0;
      for (int ch = 0; ch < channel_count && i + static_cast<size_t>(ch) < samples.size(); ++ch) {
        mixed += samples[i + static_cast<size_t>(ch)];
        ++count;
      }
      waveform_samples_.push_back(static_cast<int16_t>(mixed / std::max(1, count)));
    }

    const auto max_samples = static_cast<size_t>(std::max(128, audio_window_samples_));
    while (waveform_samples_.size() > max_samples) {
      waveform_samples_.pop_front();
    }
  }

  void draw_audio_waveform()
  {
    if (!show_audio_window_) {
      return;
    }

    std::deque<int16_t> samples;
    {
      std::lock_guard<std::mutex> lock(waveform_mutex_);
      samples = waveform_samples_;
    }

    constexpr int kWidth = 900;
    constexpr int kHeight = 320;
    constexpr int kMidY = kHeight / 2;
    cv::Mat canvas(kHeight, kWidth, CV_8UC3, cv::Scalar(18, 18, 18));
    cv::line(canvas, cv::Point(0, kMidY), cv::Point(kWidth, kMidY), cv::Scalar(80, 80, 80), 1);

    if (samples.size() >= 2) {
      const double x_scale = static_cast<double>(kWidth - 1) /
        static_cast<double>(std::max<size_t>(1, samples.size() - 1));
      cv::Point previous;
      for (size_t i = 0; i < samples.size(); ++i) {
        const int x = static_cast<int>(std::round(static_cast<double>(i) * x_scale));
        const int y = std::clamp(
          kMidY - static_cast<int>(static_cast<double>(samples[i]) / 32768.0 * 140.0), 0,
          kHeight - 1);
        const cv::Point current(x, y);
        if (i > 0) {
          cv::line(canvas, previous, current, cv::Scalar(0, 220, 120), 1, cv::LINE_AA);
        }
        previous = current;
      }
    }

    cv::putText(
      canvas, "ESP32 microphone pcm_s16le", cv::Point(16, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
      cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
    cv::imshow(audio_window_name_, canvas);
    cv::waitKey(1);
  }

  SerialPort serial_;
  std::string port_name_;
  int baud_rate_{115200};
  bool dtr_{true};
  bool rts_{true};

  bool enable_audio_{true};
  std::string audio_topic_;
  std::string audio_info_topic_;
  std::string audio_log_path_;
  bool open_audio_terminal_{true};
  bool show_audio_window_{true};
  std::string audio_window_name_;
  int audio_window_samples_{1600};
  int audio_window_period_ms_{33};
  int max_audio_payload_bytes_{4096};

  std::string status_topic_;
  std::string display_command_topic_;
  std::string speaker_command_topic_;
  bool enable_speaker_output_{false};
  std::string test_image_path_;
  std::string test_audio_path_;
  int panel_width_{96};
  int panel_height_{48};
  int default_brightness_{50};
  int default_volume_{60};
  int audio_chunk_bytes_{static_cast<int>(kHostAudioChunkMaxBytes)};
  bool realtime_audio_stream_{true};
  bool apply_startup_output_settings_{true};

  std::atomic_bool running_{false};
  std::thread rx_thread_;
  std::vector<uint8_t> rx_buffer_;
  std::string text_line_;
  std::deque<int16_t> waveform_samples_;
  std::mutex waveform_mutex_;
  std::ofstream audio_log_;
  std::atomic<uint16_t> packet_seq_{0};
  uint16_t last_expression_id_{0};
  std::atomic_bool speaker_stop_requested_{false};
  std::thread speaker_thread_;
  std::mutex speaker_thread_mutex_;

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::Int16MultiArray>::SharedPtr audio_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr audio_info_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr display_command_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr speaker_command_sub_;
  rclcpp::TimerBase::SharedPtr audio_window_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::Esp32SerialNode>());
  } catch (const std::exception & ex) {
    std::cerr << "esp32_serial_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
