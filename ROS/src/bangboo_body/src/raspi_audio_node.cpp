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

#include <alsa/asoundlib.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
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
using namespace std::chrono_literals;
using SteadyClock = std::chrono::steady_clock;

int64_t monotonic_nanoseconds()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    SteadyClock::now().time_since_epoch()).count();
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

bool notify_systemd(const std::string & message)
{
  const char * socket_name = std::getenv("NOTIFY_SOCKET");
  if (socket_name == nullptr || socket_name[0] == '\0') {
    return false;
  }

  const int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    return false;
  }

  sockaddr_un address {};
  address.sun_family = AF_UNIX;
  const std::string name(socket_name);
  if (name.size() >= sizeof(address.sun_path)) {
    close(fd);
    return false;
  }
  std::memcpy(address.sun_path, name.data(), name.size());
  if (address.sun_path[0] == '@') {
    address.sun_path[0] = '\0';
  }
  const socklen_t length = static_cast<socklen_t>(
    offsetof(sockaddr_un, sun_path) + name.size());
  const bool sent = sendto(
    fd, message.data(), message.size(), MSG_NOSIGNAL,
    reinterpret_cast<const sockaddr *>(&address), length) >= 0;
  close(fd);
  return sent;
}

std::string alsa_error(int error)
{
  return std::string(snd_strerror(error)) + " (" + std::to_string(error) + ")";
}
}  // namespace

class RaspiAudioNode : public rclcpp::Node
{
public:
  RaspiAudioNode()
  : Node("raspi_audio_node")
  {
    const auto integer_parameter = [this](const std::string & name, int default_value) {
        return static_cast<int>(declare_parameter<int64_t>(name, default_value));
      };
    device_ = declare_parameter<std::string>("device", "hw:CARD=MAX98357A,DEV=0");
    command_topic_ = declare_parameter<std::string>(
      "speaker_command_topic", "/esp32/speaker_command");
    status_topic_ = declare_parameter<std::string>(
      "status_topic", "/bangboo/audio_status");
    test_audio_path_ = declare_parameter<std::string>("test_audio_path", "");
    sample_rate_ = std::max(8000, integer_parameter("sample_rate", 16000));
    channels_ = std::clamp(integer_parameter("channels", 2), 1, 2);
    period_frames_ = std::max(64, integer_parameter("period_frames", 320));
    buffer_frames_ = std::max(
      period_frames_ * 2, integer_parameter("buffer_frames", 3200));
    avail_min_frames_ = std::max(
      1, integer_parameter("avail_min_frames", period_frames_));
    start_threshold_frames_ = std::max(
      period_frames_, integer_parameter("start_threshold_frames", period_frames_ * 2));
    stall_timeout_ms_ = std::max(100, integer_parameter("stall_timeout_ms", 500));
    poll_timeout_ms_ = std::clamp(integer_parameter("poll_timeout_ms", 20), 5, 100);
    decoder_queue_blocks_ = std::clamp(
      integer_parameter("decoder_queue_blocks", 10), 2, 50);
    keepalive_silence_ = declare_parameter<bool>("keepalive_silence", true);
    rt_priority_ = std::clamp(integer_parameter("rt_priority", 18), 0, 30);
    realtime_cpu_ = std::clamp(
      integer_parameter("realtime_cpu", 3), 0, CPU_SETSIZE - 1);
    enable_driver_rebind_ = declare_parameter<bool>("enable_driver_rebind", true);
    rebind_helper_ = declare_parameter<std::string>(
      "rebind_helper", "/usr/local/libexec/bangboo-audio-rebind");
    metrics_state_path_ = declare_parameter<std::string>(
      "metrics_state_path", "/run/bangboo-audio/service-start-count");

    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(20));
    command_sub_ = create_subscription<std_msgs::msg::String>(
      command_topic_, rclcpp::QoS(1),
      [this](const std_msgs::msg::String::SharedPtr msg) {handle_command(msg->data);});
    watchdog_timer_ = create_wall_timer(1s, [this]() {watchdog_tick();});
    metrics_timer_ = create_wall_timer(5s, [this]() {publish_metrics();});

    service_restart_count_.store(load_service_restart_count());
    last_progress_ns_.store(monotonic_nanoseconds());
    running_.store(true);
    decoder_thread_ = std::thread([this]() {decoder_loop();});
    audio_thread_ = std::thread([this]() {audio_loop();});

    RCLCPP_INFO(
      get_logger(),
      "exclusive MAX98357A audio starting: device=%s rate=%d channels=%d period=%d buffer=%d",
      device_.c_str(), sample_rate_, channels_, period_frames_, buffer_frames_);
  }

  ~RaspiAudioNode() override
  {
    running_.store(false);
    command_cv_.notify_all();
    pcm_cv_.notify_all();
    terminate_decoder(SIGTERM);
    if (decoder_thread_.joinable()) {
      decoder_thread_.join();
    }
    if (audio_thread_.joinable()) {
      audio_thread_.join();
    }
    notify_systemd("STOPPING=1\nSTATUS=Bangboo audio stopped");
  }

  bool failed() const {return fatal_error_.load();}

private:
  enum class CommandType {kPlay, kStop};

  struct AudioCommand
  {
    CommandType type{CommandType::kStop};
    std::string path;
    uint64_t sequence{0};
    bool replay{false};
  };

  struct PcmBlock
  {
    std::vector<int16_t> samples;
    uint64_t sequence{0};
    bool end{false};
  };

  void handle_command(const std::string & raw)
  {
    const std::string command = trim_copy(raw);
    const std::string normalized = lower_copy(command);
    if (normalized.empty() || normalized == "test" || normalized == "play") {
      if (test_audio_path_.empty()) {
        publish_event("command_rejected reason=test_audio_path_empty");
      } else {
        request_play(test_audio_path_, false);
      }
      return;
    }
    if (normalized == "stop") {
      request_stop();
      return;
    }

    const auto separator = command.find_first_of(" \t");
    const std::string verb = lower_copy(
      separator == std::string::npos ? command : command.substr(0, separator));
    const std::string argument = separator == std::string::npos ? "" :
      trim_copy(command.substr(separator + 1));
    if (verb == "play" && !argument.empty()) {
      request_play(argument, false);
      return;
    }
    if (verb == "volume") {
      publish_event("volume_ignored reason=MAX98357A_has_no_hardware_mixer");
      return;
    }
    publish_event("command_rejected command=" + command);
  }

  void request_play(const std::string & path, bool replay)
  {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
      publish_event("play_rejected reason=file_not_found path=" + path);
      return;
    }

    uint64_t sequence = 0;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      sequence = ++sequence_counter_;
      current_sequence_.store(sequence);
      current_path_ = path;
      playback_active_.store(true);
      if (!replay) {
        replay_used_ = false;
      }
      pending_command_ = AudioCommand{CommandType::kPlay, path, sequence, replay};
      // Keep the decoder loop behind command_mutex_ until the old process has
      // been signalled, so this signal can never hit the newly spawned decoder.
      terminate_decoder(SIGTERM);
    }
    clear_pcm_queue();
    command_cv_.notify_one();
    publish_event(
      std::string(replay ? "replay_queued" : "play_queued") + " seq=" +
      std::to_string(sequence) + " path=" + path);
  }

  void request_stop()
  {
    uint64_t sequence = 0;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      sequence = ++sequence_counter_;
      current_sequence_.store(sequence);
      current_path_.clear();
      replay_used_ = false;
      playback_active_.store(false);
      pending_command_ = AudioCommand{CommandType::kStop, "", sequence, false};
      terminate_decoder(SIGTERM);
    }
    clear_pcm_queue();
    command_cv_.notify_one();
    publish_event("play_stopped seq=" + std::to_string(sequence));
  }

  void clear_pcm_queue()
  {
    {
      std::lock_guard<std::mutex> lock(pcm_mutex_);
      pcm_queue_.clear();
    }
    pcm_cv_.notify_all();
  }

  void decoder_loop()
  {
    pthread_setname_np(pthread_self(), "bangboo-decode");
    while (running_.load()) {
      AudioCommand command;
      {
        std::unique_lock<std::mutex> lock(command_mutex_);
        command_cv_.wait(lock, [this]() {
            return !running_.load() || pending_command_.has_value();
          });
        if (!running_.load()) {
          break;
        }
        command = std::move(*pending_command_);
        pending_command_.reset();
      }
      if (command.type == CommandType::kStop) {
        continue;
      }
      decode_file(command);
    }
  }

  pid_t spawn_decoder(const std::string & path, int & output_fd)
  {
    int pipe_fds[2] {-1, -1};
    if (pipe2(pipe_fds, O_CLOEXEC) != 0) {
      set_last_error("decoder pipe2 failed: " + std::string(std::strerror(errno)));
      return -1;
    }

    const pid_t pid = fork();
    if (pid < 0) {
      set_last_error("decoder fork failed: " + std::string(std::strerror(errno)));
      close(pipe_fds[0]);
      close(pipe_fds[1]);
      return -1;
    }
    if (pid == 0) {
      setpgid(0, 0);
      close(pipe_fds[0]);
      if (dup2(pipe_fds[1], STDOUT_FILENO) < 0) {
        _exit(126);
      }
      close(pipe_fds[1]);
      const std::string location = "location=" + path;
      const std::string caps = "audio/x-raw,format=S16LE,rate=" +
        std::to_string(sample_rate_) + ",channels=" + std::to_string(channels_) +
        ",layout=interleaved";
      execlp(
        "gst-launch-1.0", "gst-launch-1.0", "-q", "filesrc", location.c_str(), "!",
        "decodebin", "!", "audioconvert", "!", "audioresample", "!", caps.c_str(), "!",
        "fdsink", "fd=1", "sync=false", static_cast<char *>(nullptr));
      _exit(127);
    }

    close(pipe_fds[1]);
    setpgid(pid, pid);
    const int flags = fcntl(pipe_fds[0], F_GETFL, 0);
    if (flags >= 0) {
      fcntl(pipe_fds[0], F_SETFL, flags | O_NONBLOCK);
    }
    output_fd = pipe_fds[0];
    decoder_pid_.store(pid);
    return pid;
  }

  void decode_file(const AudioCommand & command)
  {
    int output_fd = -1;
    const pid_t pid = spawn_decoder(command.path, output_fd);
    if (pid < 0) {
      decoder_error_count_.fetch_add(1);
      push_end_marker(command.sequence);
      publish_event("decoder_start_failed path=" + command.path);
      return;
    }

    publish_event("decoder_started seq=" + std::to_string(command.sequence));
    std::vector<uint8_t> staged;
    staged.reserve(block_bytes_() * 2);
    std::vector<uint8_t> read_buffer(8192);
    bool eof = false;
    while (running_.load() && current_sequence_.load() == command.sequence && !eof) {
      pollfd descriptor {output_fd, POLLIN | POLLHUP | POLLERR, 0};
      const int ready = poll(&descriptor, 1, poll_timeout_ms_);
      if (ready < 0) {
        if (errno == EINTR) {
          continue;
        }
        set_last_error("decoder poll failed: " + std::string(std::strerror(errno)));
        decoder_error_count_.fetch_add(1);
        break;
      }
      if (ready == 0) {
        continue;
      }
      while (true) {
        const ssize_t count = read(output_fd, read_buffer.data(), read_buffer.size());
        if (count > 0) {
          staged.insert(staged.end(), read_buffer.begin(), read_buffer.begin() + count);
          emit_complete_blocks(staged, command.sequence);
          continue;
        }
        if (count == 0) {
          eof = true;
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          set_last_error("decoder read failed: " + std::string(std::strerror(errno)));
          decoder_error_count_.fetch_add(1);
          eof = true;
        }
        break;
      }
      if ((descriptor.revents & (POLLHUP | POLLERR)) != 0 && staged.empty()) {
        eof = true;
      }
    }

    close(output_fd);
    const bool superseded = current_sequence_.load() != command.sequence;
    finish_decoder_process(pid, superseded || !running_.load());
    if (!superseded && running_.load()) {
      emit_partial_block(staged, command.sequence);
      push_end_marker(command.sequence);
      publish_event("decoder_finished seq=" + std::to_string(command.sequence));
    }
  }

  size_t block_bytes_() const
  {
    return static_cast<size_t>(period_frames_ * channels_ * sizeof(int16_t));
  }

  void emit_complete_blocks(std::vector<uint8_t> & staged, uint64_t sequence)
  {
    const size_t bytes = block_bytes_();
    size_t offset = 0;
    while (staged.size() - offset >= bytes) {
      PcmBlock block;
      block.sequence = sequence;
      block.samples.resize(static_cast<size_t>(period_frames_ * channels_));
      std::memcpy(block.samples.data(), staged.data() + offset, bytes);
      if (!push_pcm_block(std::move(block))) {
        break;
      }
      offset += bytes;
    }
    if (offset > 0) {
      staged.erase(staged.begin(), staged.begin() + static_cast<std::ptrdiff_t>(offset));
    }
  }

  void emit_partial_block(const std::vector<uint8_t> & staged, uint64_t sequence)
  {
    const size_t frame_bytes = static_cast<size_t>(channels_ * sizeof(int16_t));
    const size_t aligned = std::min(block_bytes_(), staged.size() - staged.size() % frame_bytes);
    if (aligned == 0 || current_sequence_.load() != sequence) {
      return;
    }
    PcmBlock block;
    block.sequence = sequence;
    block.samples.assign(static_cast<size_t>(period_frames_ * channels_), 0);
    std::memcpy(block.samples.data(), staged.data(), aligned);
    push_pcm_block(std::move(block));
  }

  bool push_pcm_block(PcmBlock block)
  {
    std::unique_lock<std::mutex> lock(pcm_mutex_);
    pcm_cv_.wait(lock, [this, &block]() {
        return !running_.load() || current_sequence_.load() != block.sequence ||
               pcm_queue_.size() < static_cast<size_t>(decoder_queue_blocks_);
      });
    if (!running_.load() || current_sequence_.load() != block.sequence) {
      return false;
    }
    pcm_queue_.push_back(std::move(block));
    lock.unlock();
    pcm_cv_.notify_all();
    return true;
  }

  void push_end_marker(uint64_t sequence)
  {
    PcmBlock marker;
    marker.sequence = sequence;
    marker.end = true;
    push_pcm_block(std::move(marker));
  }

  void finish_decoder_process(pid_t pid, bool terminate)
  {
    if (terminate) {
      kill(-pid, SIGTERM);
      kill(pid, SIGTERM);
    }
    int status = 0;
    const auto deadline = SteadyClock::now() + 500ms;
    while (waitpid(pid, &status, WNOHANG) == 0 && SteadyClock::now() < deadline) {
      std::this_thread::sleep_for(10ms);
    }
    if (waitpid(pid, &status, WNOHANG) == 0) {
      kill(-pid, SIGKILL);
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
    }
    pid_t expected = pid;
    decoder_pid_.compare_exchange_strong(expected, -1);
  }

  void terminate_decoder(int signal_number)
  {
    const pid_t pid = decoder_pid_.load();
    if (pid > 0) {
      kill(-pid, signal_number);
      kill(pid, signal_number);
    }
  }

  void audio_loop()
  {
    pthread_setname_np(pthread_self(), "bangboo-audio");
    enable_realtime_priority();
    snd_pcm_t * pcm = nullptr;
    bool ever_opened = false;

    while (running_.load()) {
      if (pcm == nullptr) {
        const int error = open_pcm(pcm);
        if (error < 0) {
          pcm_reopen_count_.fetch_add(1);
          set_last_error("snd_pcm_open/configure: " + alsa_error(error));
          if (!handle_reopen_failure(pcm)) {
            break;
          }
          std::this_thread::sleep_for(250ms);
          continue;
        }
        if (ever_opened) {
          publish_event("pcm_reopened device=" + device_);
        } else {
          ever_opened = true;
          ready_.store(true);
          notify_systemd(
            "READY=1\nSTATUS=MAX98357A ready on " + device_ +
            "\nMAINPID=" + std::to_string(getpid()));
          publish_event("pcm_ready device=" + device_);
        }
        reopen_failures_.clear();
        rebind_attempted_ = false;
      }

      PcmBlock block = next_pcm_block();
      if (block.end) {
        mark_playback_finished(block.sequence);
        continue;
      }
      if (block.samples.empty()) {
        block.samples.assign(static_cast<size_t>(period_frames_ * channels_), 0);
        block.sequence = current_sequence_.load();
      }
      if (block.sequence != current_sequence_.load()) {
        std::fill(block.samples.begin(), block.samples.end(), 0);
      }

      if (!write_block(pcm, block)) {
        schedule_replay_once();
        close_pcm(pcm);
        pcm_reopen_count_.fetch_add(1);
        std::this_thread::sleep_for(50ms);
      }
    }

    close_pcm(pcm);
  }

  PcmBlock next_pcm_block()
  {
    std::unique_lock<std::mutex> lock(pcm_mutex_);
    if (!keepalive_silence_) {
      pcm_cv_.wait_for(lock, 20ms, [this]() {
          return !running_.load() || !pcm_queue_.empty();
        });
    }
    if (pcm_queue_.empty()) {
      return PcmBlock{};
    }
    PcmBlock block = std::move(pcm_queue_.front());
    pcm_queue_.pop_front();
    lock.unlock();
    pcm_cv_.notify_all();
    return block;
  }

  int open_pcm(snd_pcm_t *& pcm)
  {
    int error = snd_pcm_open(&pcm, device_.c_str(), SND_PCM_STREAM_PLAYBACK, SND_PCM_NONBLOCK);
    if (error < 0) {
      pcm = nullptr;
      return error;
    }

    snd_pcm_hw_params_t * hardware = nullptr;
    snd_pcm_hw_params_alloca(&hardware);
    if ((error = snd_pcm_hw_params_any(pcm, hardware)) < 0 ||
      (error = snd_pcm_hw_params_set_access(
        pcm, hardware, SND_PCM_ACCESS_RW_INTERLEAVED)) < 0 ||
      (error = snd_pcm_hw_params_set_format(pcm, hardware, SND_PCM_FORMAT_S16_LE)) < 0 ||
      (error = snd_pcm_hw_params_set_channels(
        pcm, hardware, static_cast<unsigned int>(channels_))) < 0)
    {
      close_pcm(pcm);
      return error;
    }

    unsigned int rate = static_cast<unsigned int>(sample_rate_);
    int direction = 0;
    if ((error = snd_pcm_hw_params_set_rate_near(pcm, hardware, &rate, &direction)) < 0) {
      close_pcm(pcm);
      return error;
    }
    if (rate != static_cast<unsigned int>(sample_rate_)) {
      close_pcm(pcm);
      return -EINVAL;
    }

    snd_pcm_uframes_t period = static_cast<snd_pcm_uframes_t>(period_frames_);
    direction = 0;
    if ((error = snd_pcm_hw_params_set_period_size_near(
        pcm, hardware, &period, &direction)) < 0)
    {
      close_pcm(pcm);
      return error;
    }
    snd_pcm_uframes_t buffer = static_cast<snd_pcm_uframes_t>(buffer_frames_);
    if ((error = snd_pcm_hw_params_set_buffer_size_near(pcm, hardware, &buffer)) < 0 ||
      (error = snd_pcm_hw_params(pcm, hardware)) < 0)
    {
      close_pcm(pcm);
      return error;
    }

    snd_pcm_sw_params_t * software = nullptr;
    snd_pcm_sw_params_alloca(&software);
    if ((error = snd_pcm_sw_params_current(pcm, software)) < 0 ||
      (error = snd_pcm_sw_params_set_avail_min(
        pcm, software, static_cast<snd_pcm_uframes_t>(avail_min_frames_))) < 0 ||
      (error = snd_pcm_sw_params_set_start_threshold(
        pcm, software, static_cast<snd_pcm_uframes_t>(start_threshold_frames_))) < 0 ||
      (error = snd_pcm_sw_params(pcm, software)) < 0 ||
      (error = snd_pcm_prepare(pcm)) < 0)
    {
      close_pcm(pcm);
      return error;
    }

    actual_period_frames_.store(static_cast<uint64_t>(period));
    actual_buffer_frames_.store(static_cast<uint64_t>(buffer));
    last_progress_ns_.store(monotonic_nanoseconds());
    return 0;
  }

  bool write_block(snd_pcm_t * pcm, const PcmBlock & block)
  {
    snd_pcm_uframes_t offset = 0;
    snd_pcm_uframes_t remaining = static_cast<snd_pcm_uframes_t>(period_frames_);
    bool soft_recovery_used = false;
    const auto stall_timeout = std::chrono::milliseconds(stall_timeout_ms_);

    while (running_.load() && remaining > 0) {
      if (block.sequence != current_sequence_.load()) {
        return true;
      }

      const snd_pcm_state_t state = snd_pcm_state(pcm);
      int state_error = 0;
      if (state == SND_PCM_STATE_XRUN) {
        state_error = -EPIPE;
      } else if (state == SND_PCM_STATE_SUSPENDED) {
        state_error = -ESTRPIPE;
      } else if (state == SND_PCM_STATE_DISCONNECTED) {
        state_error = -ENODEV;
      }
      if (state_error != 0) {
        if (try_soft_recovery(pcm, state_error, soft_recovery_used)) {
          continue;
        }
        set_last_error("ALSA state=" + std::string(snd_pcm_state_name(state)));
        return false;
      }

      const int descriptor_count = snd_pcm_poll_descriptors_count(pcm);
      if (descriptor_count <= 0) {
        set_last_error("ALSA returned no poll descriptors");
        return false;
      }
      std::vector<pollfd> descriptors(static_cast<size_t>(descriptor_count));
      int error = snd_pcm_poll_descriptors(pcm, descriptors.data(), descriptor_count);
      if (error < 0) {
        set_last_error("snd_pcm_poll_descriptors: " + alsa_error(error));
        return false;
      }
      const int ready = poll(descriptors.data(), descriptors.size(), poll_timeout_ms_);
      if (ready < 0) {
        if (errno == EINTR) {
          continue;
        }
        set_last_error("ALSA poll failed: " + std::string(std::strerror(errno)));
        return false;
      }
      if (ready == 0) {
        poll_timeout_count_.fetch_add(1);
        if (SteadyClock::now() - progress_time() >= stall_timeout) {
          set_last_error("ALSA poll made no playback progress for " +
            std::to_string(stall_timeout_ms_) + "ms");
          return false;
        }
        continue;
      }

      uint16_t revents = 0;
      error = snd_pcm_poll_descriptors_revents(
        pcm, descriptors.data(), descriptor_count, &revents);
      if (error < 0) {
        set_last_error("snd_pcm_poll_descriptors_revents: " + alsa_error(error));
        return false;
      }

      const auto * data = block.samples.data() + static_cast<size_t>(offset * channels_);
      const snd_pcm_sframes_t written = snd_pcm_writei(pcm, data, remaining);
      if (written > 0) {
        offset += static_cast<snd_pcm_uframes_t>(written);
        remaining -= static_cast<snd_pcm_uframes_t>(written);
        last_progress_ns_.store(monotonic_nanoseconds());
        frames_written_.fetch_add(static_cast<uint64_t>(written));
        continue;
      }
      if (written == -EAGAIN) {
        if (SteadyClock::now() - progress_time() >= stall_timeout) {
          set_last_error("snd_pcm_writei returned EAGAIN without progress for " +
            std::to_string(stall_timeout_ms_) + "ms");
          return false;
        }
        continue;
      }
      if (try_soft_recovery(pcm, static_cast<int>(written), soft_recovery_used)) {
        continue;
      }
      set_last_error("snd_pcm_writei: " + alsa_error(static_cast<int>(written)));
      return false;
    }
    return running_.load();
  }

  bool try_soft_recovery(snd_pcm_t * pcm, int error, bool & used)
  {
    if ((error != -EPIPE && error != -ESTRPIPE) || used) {
      return false;
    }
    used = true;
    if (error == -EPIPE) {
      xrun_count_.fetch_add(1);
    }
    const int recovered = snd_pcm_recover(pcm, error, 1);
    if (recovered < 0) {
      set_last_error("snd_pcm_recover: " + alsa_error(recovered));
      return false;
    }
    const int prepared = snd_pcm_prepare(pcm);
    if (prepared < 0) {
      set_last_error("snd_pcm_prepare after recover: " + alsa_error(prepared));
      return false;
    }
    soft_recovery_count_.fetch_add(1);
    last_progress_ns_.store(monotonic_nanoseconds());
    publish_event("soft_recovery error=" + std::to_string(error));
    return true;
  }

  void close_pcm(snd_pcm_t *& pcm)
  {
    if (pcm == nullptr) {
      return;
    }
    snd_pcm_drop(pcm);
    snd_pcm_close(pcm);
    pcm = nullptr;
    ready_.store(false);
  }

  void schedule_replay_once()
  {
    std::string path;
    uint64_t sequence = 0;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      if (!playback_active_.load() || current_path_.empty() || replay_used_) {
        return;
      }
      replay_used_ = true;
      path = current_path_;
      sequence = ++sequence_counter_;
      current_sequence_.store(sequence);
      pending_command_ = AudioCommand{CommandType::kPlay, path, sequence, true};
      terminate_decoder(SIGTERM);
    }
    clear_pcm_queue();
    command_cv_.notify_one();
    publish_event("hard_recovery_replay seq=" + std::to_string(sequence));
  }

  bool handle_reopen_failure(snd_pcm_t *& pcm)
  {
    const auto now = SteadyClock::now();
    reopen_failures_.push_back(now);
    while (!reopen_failures_.empty() && now - reopen_failures_.front() > 10s) {
      reopen_failures_.pop_front();
    }
    if (reopen_failures_.size() < 3) {
      return true;
    }

    if (enable_driver_rebind_ && !rebind_attempted_ && run_rebind_helper()) {
      rebind_attempted_ = true;
      driver_rebind_count_.fetch_add(1);
      std::this_thread::sleep_for(300ms);
      const int error = open_pcm(pcm);
      if (error >= 0) {
        reopen_failures_.clear();
        ready_.store(true);
        notify_systemd("READY=1\nSTATUS=MAX98357A recovered after driver rebind");
        publish_event("driver_rebind_recovered");
        return true;
      }
      set_last_error("PCM reopen after driver rebind: " + alsa_error(error));
    }

    fatal_error_.store(true);
    publish_event("fatal_recovery_failure failures=3 window_seconds=10");
    notify_systemd("STATUS=MAX98357A recovery failed; exiting for service restart");
    running_.store(false);
    command_cv_.notify_all();
    pcm_cv_.notify_all();
    rclcpp::shutdown();
    return false;
  }

  bool run_rebind_helper()
  {
    if (rebind_helper_.empty() || access(rebind_helper_.c_str(), X_OK) != 0) {
      publish_event("driver_rebind_unavailable helper=" + rebind_helper_);
      return false;
    }
    const pid_t pid = fork();
    if (pid < 0) {
      return false;
    }
    if (pid == 0) {
      if (geteuid() == 0) {
        execl(rebind_helper_.c_str(), rebind_helper_.c_str(), static_cast<char *>(nullptr));
      } else {
        execl(
          "/usr/bin/sudo", "sudo", "-n", rebind_helper_.c_str(),
          static_cast<char *>(nullptr));
      }
      _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
      return false;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      publish_event("driver_rebind_failed status=" + std::to_string(status));
      return false;
    }
    publish_event("driver_rebind_completed");
    return true;
  }

  void mark_playback_finished(uint64_t sequence)
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    if (current_sequence_.load() == sequence) {
      playback_active_.store(false);
      current_path_.clear();
      replay_used_ = false;
      publish_event("play_finished seq=" + std::to_string(sequence));
    }
  }

  void enable_realtime_priority()
  {
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(realtime_cpu_, &affinity);
    const int affinity_error = pthread_setaffinity_np(
      pthread_self(), sizeof(affinity), &affinity);
    if (affinity_error != 0) {
      RCLCPP_WARN(
        get_logger(), "failed to pin ALSA writer to CPU%d: %s",
        realtime_cpu_, std::strerror(affinity_error));
    }
    if (rt_priority_ <= 0) {
      return;
    }
    sched_param parameters {};
    parameters.sched_priority = rt_priority_;
    const int error = pthread_setschedparam(pthread_self(), SCHED_RR, &parameters);
    if (error != 0) {
      RCLCPP_WARN(
        get_logger(), "failed to enable SCHED_RR priority %d: %s",
        rt_priority_, std::strerror(error));
    } else {
      RCLCPP_INFO(
        get_logger(), "ALSA writer uses SCHED_RR priority %d pinned_cpu=%d",
        rt_priority_, realtime_cpu_);
    }
  }

  SteadyClock::time_point progress_time() const
  {
    return SteadyClock::time_point(std::chrono::nanoseconds(last_progress_ns_.load()));
  }

  void watchdog_tick()
  {
    const bool idle = !playback_active_.load();
    const bool progressing = SteadyClock::now() - progress_time() < 1500ms;
    if (idle || progressing) {
      notify_systemd("WATCHDOG=1");
    }
  }

  int load_service_restart_count()
  {
    if (metrics_state_path_.empty()) {
      return 0;
    }
    int starts = 0;
    {
      std::ifstream input(metrics_state_path_);
      input >> starts;
    }
    starts = std::max(0, starts) + 1;
    std::error_code error;
    const auto parent = std::filesystem::path(metrics_state_path_).parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent, error);
    }
    std::ofstream output(metrics_state_path_, std::ios::out | std::ios::trunc);
    if (output.is_open()) {
      output << starts << '\n';
    }
    return std::max(0, starts - 1);
  }

  std::string metrics_text() const
  {
    std::lock_guard<std::mutex> lock(error_mutex_);
    std::ostringstream stream;
    stream << "xrun_count=" << xrun_count_.load()
           << " soft_recovery_count=" << soft_recovery_count_.load()
           << " pcm_reopen_count=" << pcm_reopen_count_.load()
           << " service_restart_count=" << service_restart_count_.load()
           << " driver_rebind_count=" << driver_rebind_count_.load()
           << " decoder_error_count=" << decoder_error_count_.load()
           << " poll_timeout_count=" << poll_timeout_count_.load()
           << " frames_written=" << frames_written_.load()
           << " actual_period_frames=" << actual_period_frames_.load()
           << " actual_buffer_frames=" << actual_buffer_frames_.load()
           << " ready=" << (ready_.load() ? 1 : 0)
           << " playing=" << (playback_active_.load() ? 1 : 0)
           << " last_alsa_error=\"" << last_error_ << '"';
    return stream.str();
  }

  void publish_metrics()
  {
    const std::string text = metrics_text();
    std_msgs::msg::String message;
    message.data = text;
    status_pub_->publish(message);
    RCLCPP_INFO(get_logger(), "%s", text.c_str());
  }

  void publish_event(const std::string & text)
  {
    std_msgs::msg::String message;
    message.data = text;
    status_pub_->publish(message);
    RCLCPP_INFO(get_logger(), "%s", text.c_str());
  }

  void set_last_error(const std::string & text)
  {
    {
      std::lock_guard<std::mutex> lock(error_mutex_);
      last_error_ = text;
    }
    RCLCPP_ERROR(get_logger(), "%s", text.c_str());
  }

  std::string device_;
  std::string command_topic_;
  std::string status_topic_;
  std::string test_audio_path_;
  std::string rebind_helper_;
  std::string metrics_state_path_;
  int sample_rate_{16000};
  int channels_{2};
  int period_frames_{320};
  int buffer_frames_{3200};
  int avail_min_frames_{320};
  int start_threshold_frames_{640};
  int stall_timeout_ms_{500};
  int poll_timeout_ms_{20};
  int decoder_queue_blocks_{10};
  int rt_priority_{18};
  int realtime_cpu_{3};
  bool keepalive_silence_{true};
  bool enable_driver_rebind_{true};

  std::atomic_bool running_{false};
  std::atomic_bool fatal_error_{false};
  std::atomic_bool ready_{false};
  std::atomic_bool playback_active_{false};
  std::atomic<pid_t> decoder_pid_{-1};
  std::atomic<uint64_t> current_sequence_{0};
  std::atomic<int64_t> last_progress_ns_{0};

  std::mutex command_mutex_;
  std::condition_variable command_cv_;
  std::optional<AudioCommand> pending_command_;
  uint64_t sequence_counter_{0};
  std::string current_path_;
  bool replay_used_{false};

  std::mutex pcm_mutex_;
  std::condition_variable pcm_cv_;
  std::deque<PcmBlock> pcm_queue_;
  std::thread decoder_thread_;
  std::thread audio_thread_;

  mutable std::mutex error_mutex_;
  std::string last_error_{"none"};
  std::deque<SteadyClock::time_point> reopen_failures_;
  bool rebind_attempted_{false};

  std::atomic<uint64_t> xrun_count_{0};
  std::atomic<uint64_t> soft_recovery_count_{0};
  std::atomic<uint64_t> pcm_reopen_count_{0};
  std::atomic<uint64_t> service_restart_count_{0};
  std::atomic<uint64_t> driver_rebind_count_{0};
  std::atomic<uint64_t> decoder_error_count_{0};
  std::atomic<uint64_t> poll_timeout_count_{0};
  std::atomic<uint64_t> frames_written_{0};
  std::atomic<uint64_t> actual_period_frames_{0};
  std::atomic<uint64_t> actual_buffer_frames_{0};

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr command_sub_;
  rclcpp::TimerBase::SharedPtr watchdog_timer_;
  rclcpp::TimerBase::SharedPtr metrics_timer_;
};
}  // namespace bangboo_body

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<bangboo_body::RaspiAudioNode>();
  rclcpp::spin(node);
  const bool failed = node->failed();
  node.reset();
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return failed ? 1 : 0;
}
