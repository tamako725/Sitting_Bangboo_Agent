// Copyright 2026 zero

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

constexpr uint8_t kRead = 0x02;
constexpr uint8_t kWrite = 0x03;
constexpr uint8_t kSyncRead = 0x82;
constexpr uint8_t kSyncWrite = 0x83;
constexpr uint8_t kBroadcastId = 0xFE;
constexpr uint8_t kTorqueEnableAddress = 40;
constexpr uint8_t kGoalCurrentAddress = 44;
constexpr uint8_t kPresentPositionAddress = 56;
constexpr uint8_t kTelemetryLength = 15;
constexpr int kDefaultMissingId = 253;
constexpr std::array<int, 4> kRealIds{3, 2, 0, 1};

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int)
{
  g_stop_requested = 1;
}

int64_t time_ns(TimePoint value)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    value.time_since_epoch()).count();
}

double elapsed_us(TimePoint end, TimePoint start)
{
  return std::chrono::duration<double, std::micro>(end - start).count();
}

struct SyncReadResult
{
  std::vector<std::vector<uint8_t>> payloads;
  std::vector<bool> received;
  std::size_t bad_checksums{0};
  std::size_t malformed{0};
  std::size_t status_errors{0};
  std::size_t raw_bytes{0};

  std::size_t received_count() const
  {
    return static_cast<std::size_t>(std::count(received.begin(), received.end(), true));
  }
};

class HlsTestBus
{
public:
  HlsTestBus(std::string port, int timeout_ms)
  : port_(std::move(port)), timeout_ms_(timeout_ms)
  {
    fd_ = ::open(port_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
      throw std::runtime_error("cannot open " + port_ + ": " + std::strerror(errno));
    }
    if (ioctl(fd_, TIOCEXCL) != 0) {
      const std::string message = "cannot exclusively lock " + port_ + ": " +
        std::strerror(errno);
      close_port();
      throw std::runtime_error(message);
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

  ~HlsTestBus()
  {
    close_port();
  }

  HlsTestBus(const HlsTestBus &) = delete;
  HlsTestBus & operator=(const HlsTestBus &) = delete;

  std::vector<uint8_t> read_register(int id, uint8_t address, uint8_t length)
  {
    return transact(id, kRead, {address, length}, length);
  }

  void write_byte(int id, uint8_t address, uint8_t value)
  {
    transact(id, kWrite, {address, value}, 0);
  }

  SyncReadResult sync_read(
    const std::vector<int> & ids, uint8_t address, uint8_t length)
  {
    if (ids.empty()) {
      return {};
    }
    std::vector<uint8_t> parameters{address, length};
    for (const int id : ids) {
      if (id < 0 || id >= kBroadcastId) {
        throw std::runtime_error("invalid servo ID in sync read");
      }
      parameters.push_back(static_cast<uint8_t>(id));
    }
    send_packet(kBroadcastId, kSyncRead, parameters);
    return receive_sync_packets(ids, length);
  }

  void sync_write_zero_current(const std::array<int, 4> & ids)
  {
    std::vector<uint8_t> parameters{kGoalCurrentAddress, 2};
    for (const int id : ids) {
      parameters.push_back(static_cast<uint8_t>(id));
      parameters.push_back(0);
      parameters.push_back(0);
    }
    send_packet(kBroadcastId, kSyncWrite, parameters);
  }

  double recover_input()
  {
    const auto started = Clock::now();
    rx_buffer_.clear();
    tcflush(fd_, TCIFLUSH);
    const auto deadline = Clock::now() + std::chrono::milliseconds(10);
    std::array<uint8_t, 256> discarded{};
    while (Clock::now() < deadline) {
      pollfd descriptor{fd_, POLLIN, 0};
      const int ready = poll(&descriptor, 1, 2);
      if (ready < 0 && errno == EINTR) {
        continue;
      }
      if (ready <= 0) {
        break;
      }
      while (::read(fd_, discarded.data(), discarded.size()) > 0) {}
    }
    tcflush(fd_, TCIFLUSH);
    return elapsed_us(Clock::now(), started);
  }

private:
  void close_port()
  {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  [[noreturn]] void throw_system_error(const std::string & operation)
  {
    const std::string message = operation + " failed: " + std::strerror(errno);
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
    if (tcdrain(fd_) != 0) {
      throw std::runtime_error("tcdrain failed: " + std::string(std::strerror(errno)));
    }
  }

  SyncReadResult receive_sync_packets(
    const std::vector<int> & ids, uint8_t parameter_count)
  {
    SyncReadResult result;
    result.payloads.resize(ids.size());
    result.received.assign(ids.size(), false);
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);
    while (Clock::now() < deadline && result.received_count() < ids.size()) {
      while (result.received_count() < ids.size()) {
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
          ++result.malformed;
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
          ++result.bad_checksums;
          rx_buffer_.erase(rx_buffer_.begin());
          continue;
        }
        rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + packet_size);
        const auto id_it = std::find(ids.begin(), ids.end(), static_cast<int>(response[2]));
        if (id_it == ids.end()) {
          ++result.malformed;
          continue;
        }
        const auto index = static_cast<std::size_t>(std::distance(ids.begin(), id_it));
        if (result.received[index]) {
          ++result.malformed;
          continue;
        }
        if (response[4] != 0) {
          ++result.status_errors;
          continue;
        }
        result.payloads[index] = {response.begin() + 5, response.end() - 1};
        result.received[index] = true;
      }
      if (result.received_count() == ids.size()) {
        return result;
      }

      pollfd descriptor{fd_, POLLIN, 0};
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - Clock::now()).count();
      const int ready = poll(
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
        result.raw_bytes += static_cast<std::size_t>(count);
        rx_buffer_.insert(rx_buffer_.end(), chunk.begin(), chunk.begin() + count);
      }
    }
    return result;
  }

  std::vector<uint8_t> transact(
    int id, uint8_t instruction, const std::vector<uint8_t> & parameters,
    std::size_t expected_parameters)
  {
    send_packet(static_cast<uint8_t>(id), instruction, parameters);
    auto response = receive_packet(expected_parameters + 6);
    if (response[2] != static_cast<uint8_t>(id)) {
      throw std::runtime_error("servo response ID mismatch for ID" + std::to_string(id));
    }
    if (response[4] != 0) {
      throw std::runtime_error("servo status error for ID" + std::to_string(id));
    }
    return {response.begin() + 5, response.end() - 1};
  }

  std::vector<uint8_t> receive_packet(std::size_t expected_minimum)
  {
    std::vector<uint8_t> data;
    std::size_t expected = expected_minimum;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);
    while (Clock::now() < deadline) {
      pollfd descriptor{fd_, POLLIN, 0};
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - Clock::now()).count();
      const int ready = poll(
        &descriptor, 1, static_cast<int>(std::max<int64_t>(1, remaining)));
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
  int timeout_ms_{15};
  int fd_{-1};
  std::vector<uint8_t> rx_buffer_;
};

struct TestConfig
{
  std::string port{
    "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00"};
  std::string csv_path{"/tmp/ear_servo_cpp_timeout.csv"};
  int timeout_ms{15};
  int period_ms{20};
  int normal_cycles{1000};
  int repetitions{50};
  int missing_id{kDefaultMissingId};
};

struct Row
{
  uint64_t sequence{0};
  std::string test_case;
  int burst_size{0};
  int repetition{0};
  std::string phase;
  bool expected_timeout{false};
  TimePoint scheduled{};
  TimePoint woke{};
  TimePoint read_started{};
  TimePoint read_finished{};
  TimePoint recover_finished{};
  TimePoint write_finished{};
  TimePoint cycle_finished{};
  std::size_t received_count{0};
  std::size_t received_real_count{0};
  std::string missing_ids;
  std::size_t bad_checksums{0};
  std::size_t malformed{0};
  std::size_t status_errors{0};
  std::size_t raw_bytes{0};
  bool write_attempted{false};
  bool outcome_ok{false};
};

void disable_and_verify(HlsTestBus & bus)
{
  for (const int id : kRealIds) {
    bus.write_byte(id, kTorqueEnableAddress, 0);
  }
  for (const int id : kRealIds) {
    const auto value = bus.read_register(id, kTorqueEnableAddress, 1);
    if (value.size() != 1 || value[0] != 0) {
      throw std::runtime_error("ID" + std::to_string(id) +
              " torque-disable verification failed");
    }
  }
}

std::vector<int> real_ids_vector()
{
  return {kRealIds.begin(), kRealIds.end()};
}

std::size_t count_real_received(
  const SyncReadResult & result, const std::vector<int> & requested)
{
  std::size_t count = 0;
  for (std::size_t i = 0; i < requested.size(); ++i) {
    if (result.received[i] &&
      std::find(kRealIds.begin(), kRealIds.end(), requested[i]) != kRealIds.end())
    {
      ++count;
    }
  }
  return count;
}

std::string missing_ids(
  const SyncReadResult & result, const std::vector<int> & requested)
{
  std::ostringstream stream;
  bool first = true;
  for (std::size_t i = 0; i < requested.size(); ++i) {
    if (!result.received[i]) {
      if (!first) {
        stream << ';';
      }
      stream << requested[i];
      first = false;
    }
  }
  return stream.str();
}

Row run_cycle(
  HlsTestBus & bus, uint64_t sequence, const std::string & test_case,
  int burst_size, int repetition, const std::string & phase,
  bool expected_timeout, int missing_id, TimePoint scheduled, int period_ms)
{
  std::this_thread::sleep_until(scheduled);
  Row row;
  row.sequence = sequence;
  row.test_case = test_case;
  row.burst_size = burst_size;
  row.repetition = repetition;
  row.phase = phase;
  row.expected_timeout = expected_timeout;
  row.scheduled = scheduled;
  row.woke = Clock::now();

  auto requested = real_ids_vector();
  if (expected_timeout) {
    requested.push_back(missing_id);
  }
  row.read_started = Clock::now();
  const auto result = bus.sync_read(requested, kPresentPositionAddress, kTelemetryLength);
  row.read_finished = Clock::now();
  row.received_count = result.received_count();
  row.received_real_count = count_real_received(result, requested);
  row.missing_ids = missing_ids(result, requested);
  row.bad_checksums = result.bad_checksums;
  row.malformed = result.malformed;
  row.status_errors = result.status_errors;
  row.raw_bytes = result.raw_bytes;

  row.recover_finished = row.read_finished;
  if (result.received_count() != requested.size()) {
    bus.recover_input();
    row.recover_finished = Clock::now();
  }
  row.write_finished = row.recover_finished;
  if (!expected_timeout && row.received_real_count == kRealIds.size()) {
    row.write_attempted = true;
    bus.sync_write_zero_current(kRealIds);
    row.write_finished = Clock::now();
  }
  row.cycle_finished = Clock::now();

  const bool clean = row.bad_checksums == 0 && row.malformed == 0 &&
    row.status_errors == 0;
  if (expected_timeout) {
    row.outcome_ok = clean && row.received_real_count == kRealIds.size() &&
      row.received_count == kRealIds.size() &&
      row.missing_ids == std::to_string(missing_id) && !row.write_attempted;
  } else {
    row.outcome_ok = clean && row.received_real_count == kRealIds.size() &&
      row.received_count == kRealIds.size() && row.missing_ids.empty() &&
      row.write_attempted;
  }
  (void)period_ms;
  return row;
}

void validate_missing_id(HlsTestBus & bus, int missing_id)
{
  if (missing_id < 0 || missing_id >= kBroadcastId ||
    std::find(kRealIds.begin(), kRealIds.end(), missing_id) != kRealIds.end())
  {
    throw std::runtime_error("missing ID must be in 0..253 and not a real servo ID");
  }
  const std::vector<int> requested{missing_id};
  const auto result = bus.sync_read(requested, kPresentPositionAddress, kTelemetryLength);
  bus.recover_input();
  if (result.received_count() != 0 || result.bad_checksums != 0 ||
    result.malformed != 0 || result.status_errors != 0)
  {
    throw std::runtime_error("missing-ID preflight received an unexpected response");
  }
  std::cout << "Missing-ID preflight passed: ID" << missing_id <<
    " did not respond." << std::endl;
}

double row_wake_us(const Row & row)
{
  return elapsed_us(row.woke, row.scheduled);
}

double row_read_us(const Row & row)
{
  return elapsed_us(row.read_finished, row.read_started);
}

double row_recover_us(const Row & row)
{
  return elapsed_us(row.recover_finished, row.read_finished);
}

double row_write_us(const Row & row)
{
  return elapsed_us(row.write_finished, row.recover_finished);
}

double row_cycle_us(const Row & row)
{
  return elapsed_us(row.cycle_finished, row.woke);
}

double row_slack_us(const Row & row, int period_ms)
{
  return elapsed_us(row.scheduled + std::chrono::milliseconds(period_ms), row.cycle_finished);
}

double percentile(std::vector<double> values, double fraction)
{
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(std::max(
      0.0, std::ceil(static_cast<double>(values.size()) * fraction) - 1.0));
  return values[std::min(index, values.size() - 1)];
}

std::string latency_summary(const std::vector<const Row *> & rows, double (*field)(const Row &))
{
  std::vector<double> values;
  values.reserve(rows.size());
  for (const auto * row : rows) {
    values.push_back(field(*row) / 1000.0);
  }
  const double average = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(3) << "avg=" << average <<
    "ms p99=" << percentile(values, 0.99) << "ms max=" <<
    *std::max_element(values.begin(), values.end()) << "ms";
  return stream.str();
}

void print_summary(const std::vector<Row> & rows, int period_ms)
{
  const auto summarize = [&](const std::string & name, const std::vector<const Row *> & selected) {
      if (selected.empty()) {
        return;
      }
      const auto ok = std::count_if(selected.begin(), selected.end(), [](const Row * row) {
          return row->outcome_ok;
        });
      const auto misses = std::count_if(selected.begin(), selected.end(), [&](const Row * row) {
          return row_slack_us(*row, period_ms) < 0.0;
        });
      std::cout << name << ": outcome_ok=" << ok << "/" << selected.size() <<
        " deadline_misses=" << misses << " read[" <<
        latency_summary(selected, row_read_us) << "] cycle[" <<
        latency_summary(selected, row_cycle_us) << "]" << std::endl;
    };

  std::vector<const Row *> normal;
  for (const auto & row : rows) {
    if (row.test_case == "normal") {
      normal.push_back(&row);
    }
  }
  summarize("normal-four-ID", normal);
  for (const int burst_size : {1, 2, 5}) {
    std::vector<const Row *> precheck;
    std::vector<const Row *> timeout;
    std::vector<const Row *> recovery;
    for (const auto & row : rows) {
      if (row.burst_size != burst_size) {
        continue;
      }
      if (row.phase == "precheck") {
        precheck.push_back(&row);
      } else if (row.phase == "recovery") {
        recovery.push_back(&row);
      } else if (row.expected_timeout) {
        timeout.push_back(&row);
      }
    }
    summarize("consecutive-" + std::to_string(burst_size) + " precheck", precheck);
    summarize("consecutive-" + std::to_string(burst_size) + " timeout", timeout);
    summarize("consecutive-" + std::to_string(burst_size) + " recovery", recovery);
    if (!timeout.empty()) {
      std::cout << "consecutive-" << burst_size << " timeout recover[" <<
        latency_summary(timeout, row_recover_us) << "]" << std::endl;
    }
  }
}

void write_csv(const TestConfig & config, const std::vector<Row> & rows)
{
  std::ofstream output(config.csv_path, std::ios::trunc);
  if (!output) {
    throw std::runtime_error("cannot write CSV: " + config.csv_path);
  }
  output <<
    "sequence,timeout_ms,test_case,burst_size,repetition,phase,expected_timeout,"
    "scheduled_ns,woke_ns,read_started_ns,read_finished_ns,recover_finished_ns,"
    "write_finished_ns,cycle_finished_ns,wake_jitter_us,read_us,recover_us,write_us,"
    "cycle_us,deadline_slack_us,received_count,received_real_count,missing_ids,"
    "bad_checksums,malformed,status_errors,raw_bytes,write_attempted,outcome_ok\n";
  output << std::fixed << std::setprecision(3);
  for (const auto & row : rows) {
    output << row.sequence << ',' << config.timeout_ms << ',' << row.test_case << ',' <<
      row.burst_size << ',' << row.repetition << ',' << row.phase << ',' <<
      (row.expected_timeout ? 1 : 0) << ',' << time_ns(row.scheduled) << ',' <<
      time_ns(row.woke) << ',' << time_ns(row.read_started) << ',' <<
      time_ns(row.read_finished) << ',' << time_ns(row.recover_finished) << ',' <<
      time_ns(row.write_finished) << ',' << time_ns(row.cycle_finished) << ',' <<
      row_wake_us(row) << ',' << row_read_us(row) << ',' << row_recover_us(row) << ',' <<
      row_write_us(row) << ',' << row_cycle_us(row) << ',' <<
      row_slack_us(row, config.period_ms) << ',' << row.received_count << ',' <<
      row.received_real_count << ',' << row.missing_ids << ',' << row.bad_checksums << ',' <<
      row.malformed << ',' << row.status_errors << ',' << row.raw_bytes << ',' <<
      (row.write_attempted ? 1 : 0) << ',' << (row.outcome_ok ? 1 : 0) << '\n';
  }
  std::cout << "CSV written: " << config.csv_path << " rows=" << rows.size() << std::endl;
}

TestConfig parse_args(int argc, char ** argv)
{
  TestConfig config;
  const auto require_value = [&](int & index, const std::string & option) -> std::string {
      if (index + 1 >= argc) {
        throw std::runtime_error(option + " requires a value");
      }
      return argv[++index];
    };
  for (int i = 1; i < argc; ++i) {
    const std::string option(argv[i]);
    if (option == "--port") {
      config.port = require_value(i, option);
    } else if (option == "--csv") {
      config.csv_path = require_value(i, option);
    } else if (option == "--timeout-ms") {
      config.timeout_ms = std::stoi(require_value(i, option));
    } else if (option == "--period-ms") {
      config.period_ms = std::stoi(require_value(i, option));
    } else if (option == "--normal-cycles") {
      config.normal_cycles = std::stoi(require_value(i, option));
    } else if (option == "--repetitions") {
      config.repetitions = std::stoi(require_value(i, option));
    } else if (option == "--missing-id") {
      config.missing_id = std::stoi(require_value(i, option));
    } else if (option == "--help") {
      std::cout << "Usage: ear_servo_timeout_test [--timeout-ms N] [--period-ms N] "
        "[--normal-cycles N] [--repetitions N] [--missing-id N] [--port PATH] "
        "[--csv PATH]" << std::endl;
      std::exit(0);
    } else {
      throw std::runtime_error("unknown option: " + option);
    }
  }
  if (config.timeout_ms <= 0 || config.period_ms <= 0 || config.normal_cycles < 0 ||
    config.repetitions < 0 || config.timeout_ms >= config.period_ms)
  {
    throw std::runtime_error(
            "timeout and period must be positive, timeout must be below period, and counts "
            "must be non-negative");
  }
  return config;
}

void run_tests(HlsTestBus & bus, const TestConfig & config, std::vector<Row> & rows)
{
  uint64_t sequence = 0;
  auto next = Clock::now();
  std::cout << "Running normal four-ID reads: cycles=" << config.normal_cycles << std::endl;
  for (int cycle = 1; cycle <= config.normal_cycles && !g_stop_requested; ++cycle) {
    rows.push_back(run_cycle(
        bus, ++sequence, "normal", 0, cycle, "normal", false,
        config.missing_id, next, config.period_ms));
    next += std::chrono::milliseconds(config.period_ms);
  }

  next = Clock::now();
  for (const int burst_size : {1, 2, 5}) {
    if (g_stop_requested) {
      break;
    }
    std::cout << "Running missing-ID bursts: consecutive=" << burst_size <<
      " repetitions=" << config.repetitions << std::endl;
    for (int repetition = 1;
      repetition <= config.repetitions && !g_stop_requested; ++repetition)
    {
      rows.push_back(run_cycle(
          bus, ++sequence, "fault", burst_size, repetition, "precheck", false,
          config.missing_id, next, config.period_ms));
      next += std::chrono::milliseconds(config.period_ms);
      for (int timeout_index = 1;
        timeout_index <= burst_size && !g_stop_requested; ++timeout_index)
      {
        rows.push_back(run_cycle(
            bus, ++sequence, "fault", burst_size, repetition,
            "timeout_" + std::to_string(timeout_index) + "_of_" +
            std::to_string(burst_size), true, config.missing_id, next,
            config.period_ms));
        next += std::chrono::milliseconds(config.period_ms);
      }
      if (g_stop_requested) {
        break;
      }
      rows.push_back(run_cycle(
          bus, ++sequence, "fault", burst_size, repetition, "recovery", false,
          config.missing_id, next, config.period_ms));
      next += std::chrono::milliseconds(config.period_ms);
    }
  }
}
}  // namespace

int main(int argc, char ** argv)
{
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  TestConfig config;
  try {
    config = parse_args(argc, argv);
  } catch (const std::exception & error) {
    std::cerr << "argument error: " << error.what() << std::endl;
    return 2;
  }

  std::vector<Row> rows;
  int exit_code = 0;
  try {
    HlsTestBus bus(config.port, config.timeout_ms);
    try {
      disable_and_verify(bus);
      bus.sync_write_zero_current(kRealIds);
      std::cout << "Torque disabled and verified on IDs 3,2,0,1." << std::endl;
      std::cout << "C++ timeout test: timeout=" << config.timeout_ms <<
        "ms period=" << config.period_ms << "ms" << std::endl;
      validate_missing_id(bus, config.missing_id);
      run_tests(bus, config, rows);
      print_summary(rows, config.period_ms);
    } catch (const std::exception & error) {
      std::cerr << "test failed: " << error.what() << std::endl;
      exit_code = 1;
    }
    try {
      disable_and_verify(bus);
      std::cout << "Final torque-disable verification passed." << std::endl;
    } catch (const std::exception & error) {
      std::cerr << "final torque-disable verification failed: " << error.what() << std::endl;
      exit_code = 1;
    }
  } catch (const std::exception & error) {
    std::cerr << "cannot start test: " << error.what() << std::endl;
    exit_code = 1;
  }

  if (!rows.empty()) {
    try {
      write_csv(config, rows);
    } catch (const std::exception & error) {
      std::cerr << "CSV output failed: " << error.what() << std::endl;
      exit_code = 1;
    }
  }
  if (g_stop_requested) {
    return 130;
  }
  return exit_code;
}
