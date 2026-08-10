#include "bangboo_audio.h"
#include "bangboo_expression.h"
#include "bangboo_display.h"
#include "driver/usb_serial_jtag.h"
#include "esp_err.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include <sdkconfig.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char *TAG = "bangboo_device";

/*
 * Host-to-device stream protocol, little-endian:
 *
 *   magic[4]    = "BBS1"
 *   type        = packet type
 *   flags       = bit0 requests a text ACK
 *   seq         = host sequence number
 *   length      = payload length in bytes
 *   payload     = packet-specific data
 */
#define BANGBOO_PKT_MAGIC_0 'B'
#define BANGBOO_PKT_MAGIC_1 'B'
#define BANGBOO_PKT_MAGIC_2 'S'
#define BANGBOO_PKT_MAGIC_3 '1'
#define BANGBOO_PKT_HEADER_LEN 12
#define BANGBOO_PKT_MAX_PAYLOAD 12288
#define BANGBOO_PKT_FLAG_ACK 0x01

#define BANGBOO_PKT_FRAME_RGB565 0x01
#define BANGBOO_PKT_AUDIO_PCM 0x02
#define BANGBOO_PKT_DISPLAY_BRIGHTNESS 0x03
#define BANGBOO_PKT_SPEAKER_VOLUME 0x04
#define BANGBOO_PKT_CLEAR_DISPLAY 0x05
#define BANGBOO_PKT_SPEAKER_STOP 0x06
#define BANGBOO_PKT_EXPRESSION_FRAME 0x07
#define BANGBOO_PKT_PING 0x7F

#define BANGBOO_FRAME_FORMAT_RGB565_LE 0x01
#define BANGBOO_AUDIO_FORMAT_PCM_S16LE 0x01

#define BANGBOO_FRAME_PAYLOAD_HEADER_LEN 8
#define BANGBOO_AUDIO_PAYLOAD_HEADER_LEN 8
#define BANGBOO_AUDIO_CHUNK_MAX_BYTES 2048
#define BANGBOO_AUDIO_QUEUE_LENGTH 6
#define BANGBOO_AUDIO_IDLE_MUTE_MS 500
#define BANGBOO_MIC_UPLOAD_BUFFER_SAMPLES 320

#define BANGBOO_PANEL_WIDTH (CONFIG_HUB75_PANEL_WIDTH * CONFIG_HUB75_LAYOUT_COLS)
#define BANGBOO_PANEL_HEIGHT (CONFIG_HUB75_PANEL_HEIGHT * CONFIG_HUB75_LAYOUT_ROWS)

typedef struct {
    bool stop;
    uint8_t channels;
    uint16_t len;
    uint8_t data[BANGBOO_AUDIO_CHUNK_MAX_BYTES];
} bangboo_audio_chunk_t;

static QueueHandle_t s_audio_chunk_queue = NULL;
static SemaphoreHandle_t s_usb_tx_mutex = NULL;

static const uint8_t s_packet_magic[4] = {
    BANGBOO_PKT_MAGIC_0,
    BANGBOO_PKT_MAGIC_1,
    BANGBOO_PKT_MAGIC_2,
    BANGBOO_PKT_MAGIC_3,
};

static uint16_t read_le16(const uint8_t *data)
{
    return (uint16_t)data[0] | ((uint16_t)data[1] << 8);
}

static uint32_t read_le32(const uint8_t *data)
{
    return (uint32_t)data[0] | ((uint32_t)data[1] << 8) | ((uint32_t)data[2] << 16) |
           ((uint32_t)data[3] << 24);
}

static esp_err_t usb_comm_init(void)
{
    if (usb_serial_jtag_is_driver_installed()) {
        return ESP_OK;
    }

    usb_serial_jtag_driver_config_t cfg = {
        .tx_buffer_size = 8192,
        .rx_buffer_size = 16384,
    };
    return usb_serial_jtag_driver_install(&cfg);
}

static bool usb_comm_write_all_locked(const void *data, size_t len, TickType_t ticks_to_wait)
{
    const uint8_t *bytes = (const uint8_t *)data;
    size_t written = 0;

    while (written < len) {
        int ret = usb_serial_jtag_write_bytes(bytes + written, len - written, ticks_to_wait);
        if (ret <= 0) {
            return false;
        }
        written += (size_t)ret;
    }

    return true;
}

static void usb_comm_write_line(const char *line)
{
    if (s_usb_tx_mutex == NULL || line == NULL) {
        return;
    }

    if (xSemaphoreTake(s_usb_tx_mutex, pdMS_TO_TICKS(50)) != pdTRUE) {
        return;
    }

    usb_comm_write_all_locked(line, strlen(line), pdMS_TO_TICKS(50));
    usb_comm_write_all_locked("\r\n", 2, pdMS_TO_TICKS(50));
    xSemaphoreGive(s_usb_tx_mutex);
}

static bool usb_comm_write_packet(const void *header, size_t header_len, const void *payload, size_t payload_len)
{
    if (s_usb_tx_mutex == NULL || header == NULL || header_len == 0) {
        return false;
    }

    if (xSemaphoreTake(s_usb_tx_mutex, pdMS_TO_TICKS(20)) != pdTRUE) {
        return false;
    }

    bool ok = usb_comm_write_all_locked(header, header_len, pdMS_TO_TICKS(20));
    if (ok && payload_len > 0) {
        ok = usb_comm_write_all_locked(payload, payload_len, pdMS_TO_TICKS(20));
    }

    xSemaphoreGive(s_usb_tx_mutex);
    return ok;
}

static void send_packet_ack(uint8_t type, uint16_t seq, const char *status)
{
    char response[64];
    snprintf(response, sizeof(response), "BANGBOO:%s type=%u seq=%u", status, type, seq);
    usb_comm_write_line(response);
}

static void send_packet_error(uint8_t type, uint16_t seq, const char *reason)
{
    char response[96];
    snprintf(response, sizeof(response), "BANGBOO:ERR type=%u seq=%u reason=%s", type, seq, reason);
    usb_comm_write_line(response);
}

static void audio_queue_stop(void)
{
    if (s_audio_chunk_queue == NULL) {
        return;
    }

    bangboo_audio_chunk_t chunk = {
        .stop = true,
        .channels = 0,
        .len = 0,
    };

    if (xQueueSend(s_audio_chunk_queue, &chunk, 0) != pdTRUE) {
        bangboo_audio_chunk_t dropped;
        (void)xQueueReceive(s_audio_chunk_queue, &dropped, 0);
        (void)xQueueSend(s_audio_chunk_queue, &chunk, 0);
    }
}

static void handle_frame_packet(uint8_t type, uint8_t flags, uint16_t seq, const uint8_t *payload, uint32_t len)
{
    if (len < BANGBOO_FRAME_PAYLOAD_HEADER_LEN) {
        send_packet_error(type, seq, "frame_header_short");
        return;
    }

    const uint16_t width = read_le16(payload);
    const uint16_t height = read_le16(payload + 2);
    const uint8_t format = payload[4];
    const uint32_t pixel_len = len - BANGBOO_FRAME_PAYLOAD_HEADER_LEN;
    const uint32_t expected_len = (uint32_t)width * (uint32_t)height * 2U;

    if (format != BANGBOO_FRAME_FORMAT_RGB565_LE) {
        send_packet_error(type, seq, "unsupported_frame_format");
        return;
    }
    if (width != BANGBOO_PANEL_WIDTH || height != BANGBOO_PANEL_HEIGHT) {
        send_packet_error(type, seq, "frame_size_mismatch");
        return;
    }
    if (pixel_len != expected_len) {
        send_packet_error(type, seq, "frame_length_mismatch");
        return;
    }

    (void)bangboo_expression_clear();
    esp_err_t err = display_draw_rgb565_frame(payload + BANGBOO_FRAME_PAYLOAD_HEADER_LEN,
                                              pixel_len,
                                              width,
                                              height);
    if (err != ESP_OK) {
        send_packet_error(type, seq, esp_err_to_name(err));
        return;
    }

    if (flags & BANGBOO_PKT_FLAG_ACK) {
        send_packet_ack(type, seq, "OK");
    }
}

static void handle_audio_packet(uint8_t type, uint8_t flags, uint16_t seq, const uint8_t *payload, uint32_t len)
{
    if (len < BANGBOO_AUDIO_PAYLOAD_HEADER_LEN) {
        send_packet_error(type, seq, "audio_header_short");
        return;
    }
    if (s_audio_chunk_queue == NULL) {
        send_packet_error(type, seq, "audio_queue_not_ready");
        return;
    }

    const uint16_t sample_rate = read_le16(payload);
    const uint8_t channels = payload[2];
    const uint8_t bits = payload[3];
    const uint8_t format = payload[4];
    const uint32_t data_len = len - BANGBOO_AUDIO_PAYLOAD_HEADER_LEN;

    if (sample_rate != BANGBOO_AUDIO_SAMPLE_RATE) {
        send_packet_error(type, seq, "audio_rate_mismatch");
        return;
    }
    if (channels != 1 && channels != BANGBOO_AUDIO_CHANNELS) {
        send_packet_error(type, seq, "unsupported_audio_channels");
        return;
    }
    if (bits != BANGBOO_AUDIO_BITS_PER_SAMPLE || format != BANGBOO_AUDIO_FORMAT_PCM_S16LE) {
        send_packet_error(type, seq, "unsupported_audio_format");
        return;
    }
    if (data_len == 0 || data_len > BANGBOO_AUDIO_CHUNK_MAX_BYTES) {
        send_packet_error(type, seq, "audio_chunk_size");
        return;
    }
    if ((channels == 1 && (data_len % 2U) != 0U) ||
        (channels == BANGBOO_AUDIO_CHANNELS && (data_len % 4U) != 0U)) {
        send_packet_error(type, seq, "audio_alignment");
        return;
    }

    bangboo_audio_chunk_t chunk = {
        .stop = false,
        .channels = channels,
        .len = (uint16_t)data_len,
    };
    memcpy(chunk.data, payload + BANGBOO_AUDIO_PAYLOAD_HEADER_LEN, data_len);

    if (xQueueSend(s_audio_chunk_queue, &chunk, 0) != pdTRUE) {
        bangboo_audio_chunk_t dropped;
        (void)xQueueReceive(s_audio_chunk_queue, &dropped, 0);
        if (xQueueSend(s_audio_chunk_queue, &chunk, 0) != pdTRUE) {
            send_packet_error(type, seq, "audio_queue_full");
            return;
        }
    }

    if (flags & BANGBOO_PKT_FLAG_ACK) {
        send_packet_ack(type, seq, "OK");
    }
}

static void handle_brightness_packet(uint8_t type, uint16_t seq, const uint8_t *payload, uint32_t len)
{
    if (len != 1) {
        send_packet_error(type, seq, "brightness_payload_size");
        return;
    }
    if (payload[0] > 100) {
        send_packet_error(type, seq, "brightness_range");
        return;
    }

    esp_err_t err = display_set_brightness(payload[0]);
    if (err != ESP_OK) {
        send_packet_error(type, seq, esp_err_to_name(err));
        return;
    }
    send_packet_ack(type, seq, "OK");
}

static void handle_volume_packet(uint8_t type, uint16_t seq, const uint8_t *payload, uint32_t len)
{
    if (len != 1) {
        send_packet_error(type, seq, "volume_payload_size");
        return;
    }
    if (payload[0] > 100) {
        send_packet_error(type, seq, "volume_range");
        return;
    }

    esp_err_t err = bangboo_audio_set_speaker_volume(payload[0]);
    if (err != ESP_OK) {
        send_packet_error(type, seq, esp_err_to_name(err));
        return;
    }
    send_packet_ack(type, seq, "OK");
}

static void handle_expression_packet(uint8_t type, uint8_t flags, uint16_t seq,
                                     const uint8_t *payload, uint32_t len)
{
    if (len != BANGBOO_EXPRESSION_PAYLOAD_SIZE) {
        send_packet_error(type, seq, "expression_payload_size");
        return;
    }
    const uint32_t manifest_crc32 = read_le32(payload);
    const uint16_t expression_id = read_le16(payload + 4);
    const uint16_t frame = read_le16(payload + 6);
    const uint16_t options = read_le16(payload + 8);
    const uint16_t reserved = read_le16(payload + 10);
    if (reserved != 0U) {
        send_packet_error(type, seq, "expression_reserved_nonzero");
        return;
    }

    esp_err_t err = bangboo_expression_show(manifest_crc32, expression_id, frame, options);
    if (err != ESP_OK) {
        send_packet_error(type, seq, esp_err_to_name(err));
        return;
    }
    if (flags & BANGBOO_PKT_FLAG_ACK) {
        send_packet_ack(type, seq, "OK");
    }
}

static void handle_stream_packet(const uint8_t *header, const uint8_t *payload)
{
    const uint8_t type = header[4];
    const uint8_t flags = header[5];
    const uint16_t seq = read_le16(header + 6);
    const uint32_t len = read_le32(header + 8);

    switch (type) {
    case BANGBOO_PKT_FRAME_RGB565:
        handle_frame_packet(type, flags, seq, payload, len);
        break;

    case BANGBOO_PKT_AUDIO_PCM:
        handle_audio_packet(type, flags, seq, payload, len);
        break;

    case BANGBOO_PKT_DISPLAY_BRIGHTNESS:
        handle_brightness_packet(type, seq, payload, len);
        break;

    case BANGBOO_PKT_SPEAKER_VOLUME:
        handle_volume_packet(type, seq, payload, len);
        break;

    case BANGBOO_PKT_EXPRESSION_FRAME:
        handle_expression_packet(type, flags, seq, payload, len);
        break;

    case BANGBOO_PKT_CLEAR_DISPLAY:
        if (len != 0) {
            send_packet_error(type, seq, "clear_payload_size");
            break;
        }
        (void)bangboo_expression_clear();
        (void)display_clear();
        send_packet_ack(type, seq, "OK");
        break;

    case BANGBOO_PKT_SPEAKER_STOP:
        if (len != 0) {
            send_packet_error(type, seq, "stop_payload_size");
            break;
        }
        audio_queue_stop();
        send_packet_ack(type, seq, "OK");
        break;

    case BANGBOO_PKT_PING:
        send_packet_ack(type, seq, "OK");
        break;

    default:
        send_packet_error(type, seq, "unknown_packet");
        break;
    }
}

static void usb_comm_task(void *arg)
{
    (void)arg;

    esp_err_t err = usb_comm_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "USB Serial/JTAG driver install failed: %s", esp_err_to_name(err));
        vTaskDelete(NULL);
        return;
    }

    char ready[180];
    snprintf(ready, sizeof(ready),
             "BANGBOO:READY STREAM_V2 display=96x48 rgb565 expression_v%u count=%u manifest=%08lx audio=16000Hz pcm_s16le mic=16000Hz",
             (unsigned)BANGBOO_EXPRESSION_PROTOCOL_VERSION,
             (unsigned)bangboo_expression_count(),
             (unsigned long)bangboo_expression_manifest_crc());
    usb_comm_write_line(ready);

    static uint8_t payload[BANGBOO_PKT_MAX_PAYLOAD];
    uint8_t rx_buffer[512];
    uint8_t header[BANGBOO_PKT_HEADER_LEN];
    size_t magic_pos = 0;
    size_t header_pos = 0;
    size_t payload_pos = 0;
    uint32_t payload_len = 0;

    enum {
        RX_SYNC_MAGIC,
        RX_HEADER,
        RX_PAYLOAD,
    } state = RX_SYNC_MAGIC;

    while (true) {
        int read_len = usb_serial_jtag_read_bytes(rx_buffer, sizeof(rx_buffer), pdMS_TO_TICKS(100));
        if (read_len <= 0) {
            continue;
        }

        for (int i = 0; i < read_len; i++) {
            const uint8_t byte = rx_buffer[i];

            if (state == RX_SYNC_MAGIC) {
                if (byte == s_packet_magic[magic_pos]) {
                    header[magic_pos++] = byte;
                    if (magic_pos == sizeof(s_packet_magic)) {
                        header_pos = magic_pos;
                        state = RX_HEADER;
                    }
                } else {
                    magic_pos = (byte == s_packet_magic[0]) ? 1 : 0;
                    if (magic_pos == 1) {
                        header[0] = byte;
                    }
                }
                continue;
            }

            if (state == RX_HEADER) {
                header[header_pos++] = byte;
                if (header_pos < BANGBOO_PKT_HEADER_LEN) {
                    continue;
                }

                payload_len = read_le32(header + 8);
                if (payload_len > BANGBOO_PKT_MAX_PAYLOAD) {
                    send_packet_error(header[4], read_le16(header + 6), "payload_too_large");
                    state = RX_SYNC_MAGIC;
                    magic_pos = 0;
                    header_pos = 0;
                    payload_pos = 0;
                    payload_len = 0;
                    continue;
                }

                if (payload_len == 0) {
                    handle_stream_packet(header, payload);
                    state = RX_SYNC_MAGIC;
                    magic_pos = 0;
                    header_pos = 0;
                    continue;
                }

                payload_pos = 0;
                state = RX_PAYLOAD;
                continue;
            }

            payload[payload_pos++] = byte;
            if (payload_pos == payload_len) {
                handle_stream_packet(header, payload);
                state = RX_SYNC_MAGIC;
                magic_pos = 0;
                header_pos = 0;
                payload_pos = 0;
                payload_len = 0;
            }
        }
    }
}

static void mic_upload_task(void *arg)
{
    (void)arg;

    usb_comm_write_line("BANGBOO:MIC_READY rate=16000 channels=2 bits=16 format=pcm_s16le");

    static int16_t mic_buffer[BANGBOO_MIC_UPLOAD_BUFFER_SAMPLES];
    uint16_t seq = 0;

    while (true) {
        if (!usb_serial_jtag_is_connected()) {
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }

        size_t bytes_read = 0;
        esp_err_t err = bangboo_audio_read(mic_buffer, sizeof(mic_buffer), &bytes_read);
        if (err != ESP_OK || bytes_read == 0) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        const uint16_t payload_len = (uint16_t)bytes_read;
        uint8_t header[12] = {
            0xAA,
            0x55,
            'A',
            'U',
            (uint8_t)(seq & 0xFF),
            (uint8_t)(seq >> 8),
            (uint8_t)(payload_len & 0xFF),
            (uint8_t)(payload_len >> 8),
            (uint8_t)(BANGBOO_AUDIO_SAMPLE_RATE & 0xFF),
            (uint8_t)(BANGBOO_AUDIO_SAMPLE_RATE >> 8),
            BANGBOO_AUDIO_CHANNELS,
            BANGBOO_AUDIO_BITS_PER_SAMPLE,
        };

        if (usb_comm_write_packet(header, sizeof(header), mic_buffer, bytes_read)) {
            seq++;
        } else {
            vTaskDelay(pdMS_TO_TICKS(5));
        }
    }
}

static void speaker_stream_task(void *arg)
{
    (void)arg;

    static bangboo_audio_chunk_t chunk;
    static int16_t stereo_from_mono[BANGBOO_AUDIO_CHUNK_MAX_BYTES];
    bool speaker_enabled = false;

    while (true) {
        if (xQueueReceive(s_audio_chunk_queue, &chunk, pdMS_TO_TICKS(BANGBOO_AUDIO_IDLE_MUTE_MS)) != pdTRUE) {
            if (speaker_enabled) {
                (void)bangboo_audio_set_speaker_enabled(false);
                speaker_enabled = false;
            }
            continue;
        }

        if (chunk.stop) {
            (void)bangboo_audio_set_speaker_enabled(false);
            speaker_enabled = false;
            continue;
        }

        if (!speaker_enabled) {
            if (bangboo_audio_set_speaker_enabled(true) == ESP_OK) {
                speaker_enabled = true;
            }
        }

        esp_err_t err;
        if (chunk.channels == BANGBOO_AUDIO_CHANNELS) {
            err = bangboo_audio_write(chunk.data, chunk.len);
        } else {
            const size_t mono_samples = chunk.len / sizeof(int16_t);
            const int16_t *mono = (const int16_t *)chunk.data;
            for (size_t i = 0; i < mono_samples; i++) {
                stereo_from_mono[i * 2] = mono[i];
                stereo_from_mono[i * 2 + 1] = mono[i];
            }
            err = bangboo_audio_write(stereo_from_mono, mono_samples * BANGBOO_AUDIO_CHANNELS * sizeof(int16_t));
        }

        if (err != ESP_OK) {
            ESP_LOGW(TAG, "Speaker write failed: %s", esp_err_to_name(err));
            (void)bangboo_audio_set_speaker_enabled(false);
            speaker_enabled = false;
            vTaskDelay(pdMS_TO_TICKS(20));
        }
    }
}

void app_main(void)
{
    ESP_ERROR_CHECK(init_display());
    ESP_ERROR_CHECK(display_clear());
    ESP_ERROR_CHECK(bangboo_expression_init());

    s_usb_tx_mutex = xSemaphoreCreateMutex();
    if (s_usb_tx_mutex == NULL) {
        ESP_LOGE(TAG, "USB TX mutex create failed");
        return;
    }

    s_audio_chunk_queue = xQueueCreate(BANGBOO_AUDIO_QUEUE_LENGTH, sizeof(bangboo_audio_chunk_t));
    if (s_audio_chunk_queue == NULL) {
        ESP_LOGE(TAG, "Audio chunk queue create failed");
        return;
    }

    ESP_ERROR_CHECK(usb_comm_init());
    ESP_ERROR_CHECK(bangboo_audio_init());
    ESP_ERROR_CHECK(bangboo_audio_set_speaker_enabled(false));

    xTaskCreate(usb_comm_task, "usb_comm", 6144, NULL, 6, NULL);
    xTaskCreate(speaker_stream_task, "speaker_stream", 4096, NULL, 5, NULL);
    xTaskCreate(mic_upload_task, "mic_upload", 6144, NULL, 4, NULL);

    ESP_LOGI(TAG,
             "Streaming endpoint ready: display=%dx%d RGB565LE, audio=%d Hz %d-bit, max_payload=%d",
             BANGBOO_PANEL_WIDTH,
             BANGBOO_PANEL_HEIGHT,
             BANGBOO_AUDIO_SAMPLE_RATE,
             BANGBOO_AUDIO_BITS_PER_SAMPLE,
             BANGBOO_PKT_MAX_PAYLOAD);
}
