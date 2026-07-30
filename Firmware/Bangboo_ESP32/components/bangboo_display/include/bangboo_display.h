#pragma once

#include "esp_err.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t init_display(void);
bool display_lock(uint32_t timeout_ms);
void display_unlock(void);
esp_err_t display_set_brightness(int brightness_percent);
esp_err_t display_clear(void);
esp_err_t display_draw_rgb565_frame(const uint8_t *pixels, size_t len, uint16_t width, uint16_t height);

#ifdef __cplusplus
}
#endif
