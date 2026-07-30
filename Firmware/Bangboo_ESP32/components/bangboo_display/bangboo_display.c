#include "bangboo_display.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_lvgl_port.h"
#include "lvgl.h"
#include <sdkconfig.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool hub75_bridge_init(void);
void hub75_bridge_draw(uint16_t x, uint16_t y, uint16_t w, uint16_t h, const uint8_t *buffer, bool big_endian);
void hub75_bridge_flip(void);
void hub75_bridge_clear(void);
void hub75_bridge_set_brightness(uint8_t brightness);
void hub75_bridge_deinit(void);

static const char *TAG = "bangboo_display";

static uint8_t *lvgl_buf1 = NULL;
static uint8_t *lvgl_buf2 = NULL;
static lv_display_t *lvgl_disp = NULL;
static bool lvgl_port_inited = false;
static bool use_double_buffer = false;

static void free_buffers(void)
{
    if (lvgl_buf1) {
        heap_caps_free(lvgl_buf1);
        lvgl_buf1 = NULL;
    }
    if (lvgl_buf2) {
        heap_caps_free(lvgl_buf2);
        lvgl_buf2 = NULL;
    }
}

static void flush_cb(lv_display_t *disp, const lv_area_t *area, uint8_t *px_map)
{
    if (!disp || !area || !px_map) {
        return;
    }

    const uint16_t w = (uint16_t)((area->x2 - area->x1) + 1);
    const uint16_t h = (uint16_t)((area->y2 - area->y1) + 1);

    hub75_bridge_draw((uint16_t)area->x1, (uint16_t)area->y1, w, h, px_map, false);

#if defined(CONFIG_HUB75_DOUBLE_BUFFER)
    if (use_double_buffer) {
        hub75_bridge_flip();
    }
#endif

    lv_display_flush_ready(disp);
}

esp_err_t display_set_brightness(int brightness_percent)
{
    if (brightness_percent > 100) {
        brightness_percent = 100;
    }
    if (brightness_percent < 0) {
        brightness_percent = 0;
    }

    const uint32_t brightness = (uint32_t)((brightness_percent * 255 + 50) / 100);
    hub75_bridge_set_brightness((uint8_t)brightness);
    return ESP_OK;
}

esp_err_t display_clear(void)
{
    if (!lvgl_disp) {
        return ESP_ERR_INVALID_STATE;
    }

    bool locked = display_lock(1000);
    if (locked) {
        lv_obj_t *screen = lv_scr_act();
        lv_obj_set_style_bg_opa(screen, LV_OPA_COVER, 0);
        lv_obj_set_style_bg_color(screen, lv_color_hex(0x000000), 0);
        lv_refr_now(NULL);
        display_unlock();
    }

    hub75_bridge_clear();
    return ESP_OK;
}

esp_err_t display_draw_rgb565_frame(const uint8_t *pixels, size_t len, uint16_t width, uint16_t height)
{
    if (pixels == NULL || len == 0) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!lvgl_disp) {
        return ESP_ERR_INVALID_STATE;
    }

    const uint16_t disp_w = (uint16_t)(CONFIG_HUB75_PANEL_WIDTH * CONFIG_HUB75_LAYOUT_COLS);
    const uint16_t disp_h = (uint16_t)(CONFIG_HUB75_PANEL_HEIGHT * CONFIG_HUB75_LAYOUT_ROWS);
    const size_t expected_len = (size_t)disp_w * (size_t)disp_h * sizeof(lv_color16_t);
    if (width != disp_w || height != disp_h || len != expected_len) {
        return ESP_ERR_INVALID_SIZE;
    }

    bool locked = display_lock(1000);
    if (!locked) {
        return ESP_ERR_TIMEOUT;
    }

    hub75_bridge_draw(0, 0, width, height, pixels, false);
#if defined(CONFIG_HUB75_DOUBLE_BUFFER)
    if (use_double_buffer) {
        hub75_bridge_flip();
    }
#endif

    display_unlock();
    return ESP_OK;
}

bool display_lock(uint32_t timeout_ms)
{
    if (!lvgl_port_inited) {
        return false;
    }
    return lvgl_port_lock(timeout_ms);
}

void display_unlock(void)
{
    if (!lvgl_port_inited) {
        return;
    }
    lvgl_port_unlock();
}

esp_err_t init_display(void)
{
    if (lvgl_disp) {
        return ESP_OK;
    }

    const lvgl_port_cfg_t lvgl_cfg = ESP_LVGL_PORT_INIT_CONFIG();
    esp_err_t ret = lvgl_port_init(&lvgl_cfg);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "LVGL port init failed: %s", esp_err_to_name(ret));
        return ret;
    }
    lvgl_port_inited = true;

    const uint32_t disp_w = CONFIG_HUB75_PANEL_WIDTH * CONFIG_HUB75_LAYOUT_COLS;
    const uint32_t disp_h = CONFIG_HUB75_PANEL_HEIGHT * CONFIG_HUB75_LAYOUT_ROWS;
    const size_t buf_bytes = (size_t)disp_w * (size_t)disp_h * sizeof(lv_color16_t);

    lvgl_buf1 = (uint8_t *)heap_caps_malloc(buf_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!lvgl_buf1) {
        lvgl_buf1 = (uint8_t *)heap_caps_malloc(buf_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }

    lvgl_buf2 = (uint8_t *)heap_caps_malloc(buf_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!lvgl_buf2) {
        lvgl_buf2 = (uint8_t *)heap_caps_malloc(buf_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }

    if (!lvgl_buf1 || !lvgl_buf2) {
        ESP_LOGE(TAG, "LVGL buffer allocation failed");
        free_buffers();
        return ESP_ERR_NO_MEM;
    }

    if (!hub75_bridge_init()) {
        ESP_LOGE(TAG, "HUB75 init failed");
        free_buffers();
        return ESP_FAIL;
    }
    hub75_bridge_set_brightness(CONFIG_HUB75_BRIGHTNESS);

    bool locked = display_lock(1000);
    lvgl_disp = lv_display_create((int32_t)disp_w, (int32_t)disp_h);
    if (!lvgl_disp) {
        if (locked) {
            display_unlock();
        }
        hub75_bridge_deinit();
        free_buffers();
        return ESP_FAIL;
    }

    use_double_buffer = true;
    lv_display_set_color_format(lvgl_disp, LV_COLOR_FORMAT_RGB565);
    lv_display_set_flush_cb(lvgl_disp, flush_cb);
    lv_display_set_buffers(lvgl_disp,
                           lvgl_buf1,
                           lvgl_buf2,
                           buf_bytes,
                           LV_DISPLAY_RENDER_MODE_FULL);

    if (locked) {
        display_unlock();
    }

    return ESP_OK;
}
