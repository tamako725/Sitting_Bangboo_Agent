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
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

namespace bangboo_body
{
namespace
{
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

std::string make_backend_name(int api_preference)
{
  switch (api_preference) {
    case cv::CAP_V4L2:
      return "V4L2";
    case cv::CAP_ANY:
      return "ANY";
    default:
      return std::to_string(api_preference);
  }
}
}  // namespace

class CameraNode : public rclcpp::Node
{
public:
  CameraNode()
  : Node("camera_node")
  {
    source_type_ = declare_parameter<std::string>("source_type", "rpicam");
    camera_index_ = declare_parameter<int>("camera_index", 0);
    device_path_ = declare_parameter<std::string>("device_path", "");
    gstreamer_pipeline_ = declare_parameter<std::string>("gstreamer_pipeline", "");
    rpicam_command_ = declare_parameter<std::string>("rpicam_command", "rpicam-vid");
    rpicam_extra_args_ = declare_parameter<std::string>("rpicam_extra_args", "");
    api_preference_ = declare_parameter<int>("api_preference", cv::CAP_V4L2);
    frame_id_ = declare_parameter<std::string>("frame_id", "bangboo_camera");
    image_topic_ = declare_parameter<std::string>("image_topic", "camera/image_raw");
    camera_info_topic_ = declare_parameter<std::string>("camera_info_topic", "camera/camera_info");
    image_info_topic_ = declare_parameter<std::string>("image_info_topic", "camera/image_info");
    frame_width_ = declare_parameter<int>("frame_width", 640);
    frame_height_ = declare_parameter<int>("frame_height", 480);
    fps_ = declare_parameter<double>("fps", 30.0);
    show_window_ = declare_parameter<bool>("show_window", true);
    window_name_ = declare_parameter<std::string>("window_name", "Bangboo Camera Raw");
    reconnect_period_ms_ = declare_parameter<int>("reconnect_period_ms", 1000);
    max_empty_frames_ = declare_parameter<int>("max_empty_frames", 30);
    publish_image_info_ = declare_parameter<bool>("publish_image_info", true);

    image_pub_ = create_publisher<sensor_msgs::msg::Image>(
      image_topic_, rclcpp::SensorDataQoS().keep_last(1));
    camera_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
      camera_info_topic_, rclcpp::QoS(10));
    image_info_pub_ = create_publisher<std_msgs::msg::String>(image_info_topic_, rclcpp::QoS(10));

    if (show_opencv_window()) {
      cv::namedWindow(window_name_, cv::WINDOW_AUTOSIZE);
    }

    open_camera();
    capture_running_ = true;
    capture_thread_ = std::thread([this]() {capture_loop();});
    const auto publish_period = std::chrono::duration<double>(1.0 / std::max(1.0, fps_ * 2.0));
    publish_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(publish_period),
      [this]() {publish_latest_frame();});

    RCLCPP_INFO(
      get_logger(),
      "camera node ready. source=%s image=%s camera_info=%s image_info=%s fps=%.1f window=%s",
      camera_source_label().c_str(), image_topic_.c_str(), camera_info_topic_.c_str(),
      image_info_topic_.c_str(), fps_, show_window_ ? "true" : "false");
  }

  ~CameraNode() override
  {
    capture_running_ = false;
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    close_rpicam();
    if (capture_.isOpened()) {
      capture_.release();
    }
    if (show_opencv_window()) {
      cv::destroyWindow(window_name_);
    }
  }

private:
  bool show_opencv_window() const
  {
    return show_window_ && source_type_ != "rpicam";
  }

  std::string camera_source_label() const
  {
    if (source_type_ == "rpicam") {
      return rpicam_command_ + " camera " + std::to_string(camera_index_);
    }
    if (source_type_ == "gstreamer") {
      return gstreamer_pipeline().empty() ? std::string("gstreamer") : gstreamer_pipeline();
    }
    if (!device_path_.empty()) {
      return device_path_;
    }
    return "index " + std::to_string(camera_index_);
  }

  std::string rpicam_pipeline_command() const
  {
    std::ostringstream oss;
    oss << shell_quote(rpicam_command_)
        << " --camera " << camera_index_
        << " --width " << frame_width_
        << " --height " << frame_height_
        << " --framerate " << static_cast<int>(std::max(1.0, fps_))
        << " --codec yuv420 --timeout 0";
    if (!rpicam_extra_args_.empty()) {
      oss << " " << rpicam_extra_args_;
    }
    if (!show_window_) {
      oss << " --nopreview";
    }
    oss << " --output - --flush --verbose 0 2>/tmp/bangboo_rpicam_stderr.log";
    return oss.str();
  }

  void open_rpicam()
  {
    if (rpicam_pipe_ != nullptr) {
      return;
    }

    const auto current_time = now();
    if (next_reconnect_time_.nanoseconds() > 0 && current_time < next_reconnect_time_) {
      return;
    }

    const auto command = rpicam_pipeline_command();
    rpicam_pipe_ = popen(command.c_str(), "r");
    if (rpicam_pipe_ == nullptr) {
      next_reconnect_time_ = current_time + rclcpp::Duration::from_nanoseconds(
        static_cast<int64_t>(std::max(100, reconnect_period_ms_)) * 1000000LL);
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), reconnect_period_ms_, "failed to start rpicam command: %s",
        command.c_str());
      return;
    }

    empty_frame_count_ = 0;
    next_reconnect_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    RCLCPP_INFO(get_logger(), "started rpicam raw stream: %s", command.c_str());
  }

  void close_rpicam()
  {
    if (rpicam_pipe_ != nullptr) {
      pclose(rpicam_pipe_);
      rpicam_pipe_ = nullptr;
    }
  }

  bool read_exact_from_rpicam(std::vector<uint8_t> & buffer)
  {
    size_t offset = 0;
    while (offset < buffer.size() && rpicam_pipe_ != nullptr) {
      const auto count = fread(buffer.data() + offset, 1, buffer.size() - offset, rpicam_pipe_);
      if (count == 0) {
        return false;
      }
      offset += count;
    }
    return offset == buffer.size();
  }

  bool read_rpicam_frame(cv::Mat & frame)
  {
    if (frame_width_ <= 0 || frame_height_ <= 0) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "rpicam source requires positive frame_width/frame_height");
      return false;
    }

    open_rpicam();
    if (rpicam_pipe_ == nullptr) {
      return false;
    }

    const auto yuv_size = static_cast<size_t>(frame_width_) * static_cast<size_t>(frame_height_) *
      3U / 2U;
    if (rpicam_frame_buffer_.size() != yuv_size) {
      rpicam_frame_buffer_.assign(yuv_size, 0);
    }

    if (!read_exact_from_rpicam(rpicam_frame_buffer_)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "rpicam stream ended or produced a short frame");
      close_rpicam();
      next_reconnect_time_ = now() + rclcpp::Duration::from_nanoseconds(
        static_cast<int64_t>(std::max(100, reconnect_period_ms_)) * 1000000LL);
      return false;
    }

    cv::Mat yuv(
      frame_height_ + frame_height_ / 2, frame_width_, CV_8UC1, rpicam_frame_buffer_.data());
    cv::cvtColor(yuv, frame, cv::COLOR_YUV2BGR_I420);
    return !frame.empty();
  }

  std::string gstreamer_pipeline() const
  {
    if (!gstreamer_pipeline_.empty()) {
      return gstreamer_pipeline_;
    }

    std::ostringstream oss;
    oss << "libcamerasrc ! video/x-raw,width=" << frame_width_
        << ",height=" << frame_height_
        << ",framerate=" << static_cast<int>(std::max(1.0, fps_)) << "/1"
        << " ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false";
    return oss.str();
  }

  void open_camera()
  {
    if (source_type_ == "rpicam") {
      open_rpicam();
      return;
    }
    if (capture_.isOpened()) {
      return;
    }

    const auto current_time = now();
    if (next_reconnect_time_.nanoseconds() > 0 && current_time < next_reconnect_time_) {
      return;
    }

    bool opened = false;
    if (source_type_ == "gstreamer") {
      opened = capture_.open(gstreamer_pipeline(), cv::CAP_GSTREAMER);
    } else if (!device_path_.empty()) {
      opened = capture_.open(device_path_, api_preference_);
    } else {
      opened = capture_.open(camera_index_, api_preference_);
    }

    if (!opened) {
      next_reconnect_time_ = current_time + rclcpp::Duration::from_nanoseconds(
        static_cast<int64_t>(std::max(100, reconnect_period_ms_)) * 1000000LL);
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), reconnect_period_ms_,
        "failed to open camera source %s with backend %s", camera_source_label().c_str(),
        source_type_ == "gstreamer" ? "GSTREAMER" : make_backend_name(api_preference_).c_str());
      return;
    }

    if (source_type_ != "gstreamer") {
      if (frame_width_ > 0) {
        capture_.set(cv::CAP_PROP_FRAME_WIDTH, frame_width_);
      }
      if (frame_height_ > 0) {
        capture_.set(cv::CAP_PROP_FRAME_HEIGHT, frame_height_);
      }
      if (fps_ > 0.0) {
        capture_.set(cv::CAP_PROP_FPS, fps_);
      }
      capture_.set(cv::CAP_PROP_BUFFERSIZE, 1);
    }

    empty_frame_count_ = 0;
    next_reconnect_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    const auto actual_fps = capture_.get(cv::CAP_PROP_FPS);
    if (actual_fps > 0.0) {
      RCLCPP_INFO(
        get_logger(), "opened camera source %s %.0fx%.0f at %.1f fps",
        camera_source_label().c_str(), capture_.get(cv::CAP_PROP_FRAME_WIDTH),
        capture_.get(cv::CAP_PROP_FRAME_HEIGHT), actual_fps);
    } else {
      RCLCPP_INFO(
        get_logger(), "opened camera source %s %.0fx%.0f; driver did not report FPS",
        camera_source_label().c_str(), capture_.get(cv::CAP_PROP_FRAME_WIDTH),
        capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
    }
  }

  bool capture_frame(cv::Mat & frame)
  {
    if (source_type_ == "rpicam") {
      if (!read_rpicam_frame(frame)) {
        return false;
      }
      empty_frame_count_ = 0;
    } else {
      if (!capture_.isOpened()) {
        open_camera();
        return false;
      }
      if (!capture_.read(frame) || frame.empty()) {
        ++empty_frame_count_;
        if (empty_frame_count_ < std::max(1, max_empty_frames_)) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "camera frame is empty; waiting for stream warmup (%d/%d)", empty_frame_count_,
            std::max(1, max_empty_frames_));
          return false;
        }

        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "camera produced %d empty frames; reconnecting after %d ms", empty_frame_count_,
          reconnect_period_ms_);
        capture_.release();
        next_reconnect_time_ = now() + rclcpp::Duration::from_nanoseconds(
          static_cast<int64_t>(std::max(100, reconnect_period_ms_)) * 1000000LL);
        empty_frame_count_ = 0;
        return false;
      }
    }
    empty_frame_count_ = 0;

    if (frame.channels() == 1) {
      cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
    } else if (frame.channels() == 4) {
      cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
    }
    if (!frame.isContinuous()) {
      frame = frame.clone();
    }
    return true;
  }

  void capture_loop()
  {
    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, fps_));
    auto next_capture = std::chrono::steady_clock::now();
    while (capture_running_ && rclcpp::ok()) {
      cv::Mat frame;
      if (capture_frame(frame)) {
        const auto stamp = now();
        std::lock_guard<std::mutex> lock(latest_frame_mutex_);
        latest_frame_ = std::move(frame);
        latest_frame_stamp_ = stamp;
        ++latest_frame_id_;
      }
      next_capture += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      std::this_thread::sleep_until(next_capture);
      if (std::chrono::steady_clock::now() > next_capture + std::chrono::seconds(1)) {
        next_capture = std::chrono::steady_clock::now();
      }
    }
  }

  void publish_latest_frame()
  {
    cv::Mat frame;
    rclcpp::Time stamp;
    uint64_t frame_id = 0;
    {
      std::lock_guard<std::mutex> lock(latest_frame_mutex_);
      if (latest_frame_.empty() || latest_frame_id_ == published_latest_frame_id_) {
        return;
      }
      frame = latest_frame_.clone();
      stamp = latest_frame_stamp_;
      frame_id = latest_frame_id_;
    }

    publish_image(frame, stamp);
    publish_camera_info(frame, stamp);
    if (publish_image_info_) {
      publish_info_text(frame, stamp);
    }
    if (show_opencv_window()) {
      cv::imshow(window_name_, frame);
      const int key = cv::waitKey(1);
      if (key == 27 || key == 'q' || key == 'Q') {
        show_window_ = false;
        cv::destroyWindow(window_name_);
        RCLCPP_WARN(get_logger(), "camera preview window disabled by key press");
      }
    }
    published_latest_frame_id_ = frame_id;
    ++frame_sequence_;
  }

  void publish_image(const cv::Mat & frame, const rclcpp::Time & stamp)
  {
    sensor_msgs::msg::Image msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = frame_id_;
    msg.height = static_cast<uint32_t>(frame.rows);
    msg.width = static_cast<uint32_t>(frame.cols);
    msg.encoding = "bgr8";
    msg.is_bigendian = false;
    msg.step = static_cast<uint32_t>(frame.cols * 3);
    msg.data.resize(static_cast<size_t>(msg.step) * msg.height);
    std::memcpy(msg.data.data(), frame.data, msg.data.size());
    image_pub_->publish(msg);
  }

  void publish_camera_info(const cv::Mat & frame, const rclcpp::Time & stamp)
  {
    sensor_msgs::msg::CameraInfo msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = frame_id_;
    msg.height = static_cast<uint32_t>(frame.rows);
    msg.width = static_cast<uint32_t>(frame.cols);
    msg.distortion_model = "plumb_bob";
    camera_info_pub_->publish(msg);
  }

  void publish_info_text(const cv::Mat & frame, const rclcpp::Time & stamp)
  {
    std_msgs::msg::String msg;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "seq=" << frame_sequence_
        << " stamp=" << stamp.seconds()
        << " frame_id=" << frame_id_
        << " width=" << frame.cols
        << " height=" << frame.rows
        << " encoding=bgr8"
        << " fps=" << fps_
        << " source=\"" << camera_source_label() << "\"";
    msg.data = oss.str();
    image_info_pub_->publish(msg);
  }

  std::string source_type_;
  int camera_index_{0};
  std::string device_path_;
  std::string gstreamer_pipeline_;
  std::string rpicam_command_;
  std::string rpicam_extra_args_;
  int api_preference_{cv::CAP_V4L2};
  std::string frame_id_;
  std::string image_topic_;
  std::string camera_info_topic_;
  std::string image_info_topic_;
  int frame_width_{640};
  int frame_height_{480};
  double fps_{30.0};
  bool show_window_{true};
  std::string window_name_;
  int reconnect_period_ms_{1000};
  int max_empty_frames_{30};
  bool publish_image_info_{true};
  uint64_t frame_sequence_{0};
  uint64_t latest_frame_id_{0};
  uint64_t published_latest_frame_id_{0};
  int empty_frame_count_{0};
  rclcpp::Time next_reconnect_time_{0, 0, RCL_ROS_TIME};
  FILE * rpicam_pipe_{nullptr};
  std::vector<uint8_t> rpicam_frame_buffer_;
  cv::VideoCapture capture_;
  std::atomic_bool capture_running_{false};
  std::thread capture_thread_;
  std::mutex latest_frame_mutex_;
  cv::Mat latest_frame_;
  rclcpp::Time latest_frame_stamp_{0, 0, RCL_ROS_TIME};

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr image_info_pub_;
  rclcpp::TimerBase::SharedPtr publish_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<bangboo_body::CameraNode>());
  } catch (const std::exception & ex) {
    std::cerr << "camera_node failed: " << ex.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
