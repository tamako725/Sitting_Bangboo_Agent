#pragma once

#include "esp_err.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BANGBOO_AUDIO_SAMPLE_RATE 16000
#define BANGBOO_AUDIO_CHANNELS 2
#define BANGBOO_AUDIO_BITS_PER_SAMPLE 16
#define BANGBOO_AUDIO_DEFAULT_SPEAKER_VOLUME 60

esp_err_t bangboo_audio_init(void);
esp_err_t bangboo_audio_read(void *data, size_t len, size_t *bytes_read);
esp_err_t bangboo_audio_write(void *data, size_t len);
esp_err_t bangboo_audio_set_speaker_enabled(bool enabled);
esp_err_t bangboo_audio_set_speaker_volume(uint8_t volume_percent);

#ifdef __cplusplus
}
#endif
