> 新增：设备端 Lottie 表情渲染、资源清单和 STREAM_V2 `0x07` 表情帧协议见 [EXPRESSION_PROTOCOL.md](EXPRESSION_PROTOCOL.md)。本次代码尚未编译或烧录。

# Multimedia Driver ESP32

ESP-IDF firmware for an ESP32-S3 RGB Matrix board. The ESP32 works as a
real-time display and speaker endpoint. A Raspberry Pi 5 or other host stores
the image/audio assets, converts them to stream formats, and sends them over the
ESP32-S3 Type-C USB serial port.

The firmware no longer embeds expression images or speaker samples in the app
binary. This keeps the ESP32 app size stable while the host-side asset library
can grow freely.

## Features

- Receives 96 x 48 RGB565 image/video frames over USB serial and displays them
  immediately on the HUB75 matrix.
- Receives PCM S16LE audio chunks over USB serial and plays them through the
  onboard ES8311 speaker codec.
- Streams ES7210 microphone PCM packets back to the host over the same USB
  serial connection.
- Supports runtime display brightness control, 0-100.
- Supports runtime speaker volume control, 0-100.
- Supports clear-display and stop-speaker commands.
- Boots with a black display and muted speaker.

## Hardware

- MCU board: ESP32-S3-RGB-Matrix development board.
- Display: RGB-Matrix-Px-96x48 HUB75 panel.
- Panel scan mode: 1/24 scan with SM5368 serial row decoder.
- Audio input codec: ES7210 microphone codec, initialized for future use.
- Audio output codec: ES8311 speaker codec.
- Host link: ESP32-S3 Type-C USB Serial/JTAG port.

The HUB75 pin map and panel settings are stored in `sdkconfig.defaults`.

## Host To ESP32 Stream Protocol

Host-to-ESP32 packets are binary and little-endian.

Packet header:

| Field | Size | Value |
| --- | ---: | --- |
| Magic | 4 bytes | `42 42 53 31`, ASCII `BBS1` |
| Type | 1 byte | Packet type |
| Flags | 1 byte | Bit 0 requests a text ACK |
| Sequence | 2 bytes | Host sequence number |
| Payload length | 4 bytes | Payload bytes after this header |
| Payload | variable | Type-specific data |

When ACK is requested, the device replies with a text line:

```text
BANGBOO:OK type=<type> seq=<seq>
```

Errors are always returned as text lines:

```text
BANGBOO:ERR type=<type> seq=<seq> reason=<reason>
```

Avoid requesting ACKs for every video or audio packet. Use ACKs for control
packets, periodic heartbeat packets, or debugging.

## Packet Types

| Type | Name | Payload |
| ---: | --- | --- |
| `0x01` | RGB565 frame | Frame header + pixel bytes |
| `0x02` | PCM audio chunk | Audio header + PCM bytes |
| `0x03` | Display brightness | 1 byte, `0-100` |
| `0x04` | Speaker volume | 1 byte, `0-100` |
| `0x05` | Clear display | Empty |
| `0x06` | Stop speaker | Empty |
| `0x7F` | Ping | Optional payload, ignored |

### RGB565 Frame Payload

```text
uint16_t width       // must be 96
uint16_t height      // must be 48
uint8_t  format      // 1 = RGB565 little-endian
uint8_t  reserved[3] // set to 0
uint8_t  pixels[width * height * 2]
```

The host must scale/crop images and video frames to exactly 96 x 48 before
sending. RGB565 is little-endian: low byte first, high byte second.

### PCM Audio Payload

```text
uint16_t sample_rate // must be 16000
uint8_t  channels    // 1 mono or 2 stereo
uint8_t  bits        // must be 16
uint8_t  format      // 1 = PCM S16LE
uint8_t  reserved[3] // set to 0
uint8_t  pcm[...]    // max 2048 bytes per packet
```

The ESP32 audio codec is configured as 16 kHz, 16-bit, stereo. Mono packets are
duplicated to left/right channels on the ESP32. For smooth playback, send small
chunks such as 20 ms:

- Mono 16 kHz S16LE, 20 ms: 640 bytes.
- Stereo 16 kHz S16LE, 20 ms: 1280 bytes.

If audio packets stop for about 500 ms, the ESP32 mutes the speaker.

## ESP32 To Host Microphone Stream

The microphone stream is retained and uses a separate upstream packet format so
the host can distinguish it from `BBS1` downlink packets and `BANGBOO:` text
status lines.

Microphone packet header:

| Field | Size | Value |
| --- | ---: | --- |
| Magic | 4 bytes | `AA 55 41 55`, ASCII suffix `AU` |
| Sequence | 2 bytes | ESP32 sequence number |
| Payload length | 2 bytes | PCM bytes after this header |
| Sample rate | 2 bytes | `16000` |
| Channels | 1 byte | `2` |
| Bits per sample | 1 byte | `16` |
| Payload | variable | PCM S16LE, stereo interleaved |

The current firmware sends 640-byte microphone payloads, which is 10 ms of
16 kHz, 16-bit, stereo PCM. The same USB link therefore carries:

- host to ESP32: `BBS1` image/audio/control packets
- ESP32 to host: `AA 55 41 55` microphone packets
- ESP32 to host: `BANGBOO:` text status and error lines

On the Raspberry Pi, keep a serial reader thread that classifies incoming bytes
by prefix:

- `BANGBOO:` for text status lines
- `AA 55 41 55` for microphone PCM packets
- anything else can be discarded until the next known prefix

## Raspberry Pi 5 / ROS 2 C++ Plan

Recommended architecture:

1. One ROS 2 node owns the serial device, for example `/dev/ttyACM0`.
2. The node exposes subscriptions or services for:
   - image frame source, such as `sensor_msgs::msg::Image`
   - audio source, such as PCM chunks from a player/decoder pipeline
   - microphone output topic, such as `audio_common_msgs` or a custom PCM topic
   - display brightness, `0-100`
   - speaker volume, `0-100`
   - clear display / stop speaker
3. Convert image frames on the Pi:
   - resize/crop to `96 x 48`
   - convert to RGB888
   - pack to RGB565 little-endian
   - send packet type `0x01`
4. Convert audio on the Pi:
   - decode MP3/WAV/MP4/etc. on the Pi
   - resample to `16000 Hz`
   - convert to `PCM S16LE`
   - send mono or stereo chunks with packet type `0x02`
5. Send control packets whenever brightness or volume changes.
6. Run a serial read loop to publish incoming microphone PCM packets to ROS 2.

Minimal packet writer:

```cpp
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <unistd.h>

class BangbooSerialWriter {
public:
    explicit BangbooSerialWriter(int fd) : fd_(fd) {}

    void sendPacket(uint8_t type, uint8_t flags, const std::vector<uint8_t>& payload)
    {
        std::array<uint8_t, 12> header{};
        header[0] = 'B';
        header[1] = 'B';
        header[2] = 'S';
        header[3] = '1';
        header[4] = type;
        header[5] = flags;
        header[6] = static_cast<uint8_t>(seq_ & 0xFF);
        header[7] = static_cast<uint8_t>((seq_ >> 8) & 0xFF);

        const uint32_t len = static_cast<uint32_t>(payload.size());
        header[8] = static_cast<uint8_t>(len & 0xFF);
        header[9] = static_cast<uint8_t>((len >> 8) & 0xFF);
        header[10] = static_cast<uint8_t>((len >> 16) & 0xFF);
        header[11] = static_cast<uint8_t>((len >> 24) & 0xFF);

        writeAll(header.data(), header.size());
        if (!payload.empty()) {
            writeAll(payload.data(), payload.size());
        }
        seq_++;
    }

    void setBrightness(uint8_t value)
    {
        sendPacket(0x03, 0x01, std::vector<uint8_t>{value});
    }

    void setVolume(uint8_t value)
    {
        sendPacket(0x04, 0x01, std::vector<uint8_t>{value});
    }

    void clearDisplay()
    {
        sendPacket(0x05, 0x01, {});
    }

    void stopSpeaker()
    {
        sendPacket(0x06, 0x01, {});
    }

private:
    void writeAll(const uint8_t* data, size_t len)
    {
        size_t written = 0;
        while (written < len) {
            const ssize_t ret = ::write(fd_, data + written, len - written);
            if (ret <= 0) {
                throw std::runtime_error("serial write failed");
            }
            written += static_cast<size_t>(ret);
        }
    }

    int fd_;
    uint16_t seq_ = 0;
};
```

RGB888 to RGB565 little-endian packing:

```cpp
std::vector<uint8_t> makeFramePayload(const uint8_t* rgb888, int width, int height)
{
    if (width != 96 || height != 48) {
        throw std::runtime_error("frame must be 96x48");
    }

    std::vector<uint8_t> payload;
    payload.resize(8 + width * height * 2);
    payload[0] = 96;
    payload[1] = 0;
    payload[2] = 48;
    payload[3] = 0;
    payload[4] = 1;

    uint8_t* out = payload.data() + 8;
    for (int i = 0; i < width * height; i++) {
        const uint8_t r = rgb888[i * 3 + 0];
        const uint8_t g = rgb888[i * 3 + 1];
        const uint8_t b = rgb888[i * 3 + 2];
        const uint16_t rgb565 =
            static_cast<uint16_t>(((r & 0xF8) << 8) |
                                  ((g & 0xFC) << 3) |
                                  ((b & 0xF8) >> 3));
        out[i * 2 + 0] = static_cast<uint8_t>(rgb565 & 0xFF);
        out[i * 2 + 1] = static_cast<uint8_t>((rgb565 >> 8) & 0xFF);
    }

    return payload;
}
```

PCM audio payload builder:

```cpp
std::vector<uint8_t> makeAudioPayload(const int16_t* pcm,
                                      size_t sample_count,
                                      uint8_t channels)
{
    if (channels != 1 && channels != 2) {
        throw std::runtime_error("channels must be 1 or 2");
    }

    const size_t pcm_bytes = sample_count * sizeof(int16_t);
    if (pcm_bytes > 2048) {
        throw std::runtime_error("audio chunk too large");
    }

    std::vector<uint8_t> payload;
    payload.resize(8 + pcm_bytes);
    payload[0] = 16000 & 0xFF;
    payload[1] = (16000 >> 8) & 0xFF;
    payload[2] = channels;
    payload[3] = 16;
    payload[4] = 1;
    std::memcpy(payload.data() + 8, pcm, pcm_bytes);
    return payload;
}
```

For ROS 2 image streaming, use OpenCV on the Pi side:

```cpp
// cv::Mat input_bgr from camera/video/file
cv::Mat resized;
cv::resize(input_bgr, resized, cv::Size(96, 48), 0, 0, cv::INTER_AREA);

cv::Mat rgb;
cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

auto payload = makeFramePayload(rgb.data, 96, 48);
writer.sendPacket(0x01, 0x00, payload);
```

For audio samples stored as files, decode and resample on the Pi with FFmpeg,
GStreamer, libav, or another host-side pipeline. Send the resulting PCM chunks
with packet type `0x02`; keep the ESP32 packet size at or below 2048 PCM bytes.

## Build And Flash

Verified with ESP-IDF v6.0.2 and target `esp32s3`.

```powershell
idf.py set-target esp32s3
idf.py build
idf.py -p COMx flash monitor
```

Replace `COMx` with the ESP32-S3 USB serial port on Windows. On Linux, use a
device such as `/dev/ttyACM0`.

For a warning-free Windows build, make sure these environment details are set:

- `ESP_ROM_ELF_DIR=C:\Espressif\tools\esp-rom-elfs\20241011`
- `ESP_IDF_VERSION=6.0.2`
- `C:\Program Files\Git\usr\bin` is in `PATH` so Git helper scripts can find
  tools such as `basename` and `sed`.

If Git reports `dubious ownership` for the ESP-IDF installation, add the IDF
directories once:

```powershell
git config --global --add safe.directory C:/esp/v6.0.2/esp-idf
git config --global --add safe.directory C:/esp/v6.0.2/esp-idf/components/openthread/openthread
```

## Project Layout

```text
.
|-- main/
|   |-- bangboo_device.c          USB stream protocols and runtime tasks
|   `-- CMakeLists.txt
|-- components/
|   |-- bangboo_audio/            ES7210/ES8311 audio driver wrapper
|   |-- bangboo_display/          LVGL/HUB75 display bridge
|   `-- esphome_esp_hub75/        Local HUB75 driver component
|-- sdkconfig.defaults            Portable ESP-IDF hardware defaults
|-- dependencies.lock             Locked managed component versions
`-- README.md
```

## Repository Notes

- `sdkconfig.defaults` contains the portable panel and pin configuration.
- `sdkconfig`, `sdkconfig.old`, `build*/`, `.component_cache/`, and
  `managed_components/` are generated locally and are not committed.
- `dependencies.lock` pins ESP-IDF managed component versions.
- The top-level `CMakeLists.txt` includes a compatibility adjustment for
  `esp_codec_dev` with the current ESP-IDF toolchain.
- Image and audio samples should live on the Raspberry Pi, not in this firmware.
