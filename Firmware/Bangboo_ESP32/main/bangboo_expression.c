#include "bangboo_expression.h"
#include "bangboo_expression_assets.h"
#include "bangboo_display.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "lvgl.h"
#include <stdbool.h>
#include <stdint.h>

#define BANGBOO_EXPRESSION_WIDTH 96
#define BANGBOO_EXPRESSION_HEIGHT 48
#define BANGBOO_EXPRESSION_BUFFER_ALIGNMENT 64
#define BANGBOO_EXPRESSION_BUFFER_BYTES \
    ((BANGBOO_EXPRESSION_WIDTH * BANGBOO_EXPRESSION_HEIGHT * 4U) + \
     BANGBOO_EXPRESSION_BUFFER_ALIGNMENT)
#define BANGBOO_EXPRESSION_OPTION_LOOP 0x0001U

static const char *TAG = "bangboo_expression";
static lv_obj_t *s_lottie = NULL;
static lv_anim_t *s_animation = NULL;
static void *s_buffer_allocation = NULL;
static uint16_t s_active_expression = 0;

static const bangboo_expression_asset_t *find_asset(uint16_t expression_id)
{
    for (size_t i = 0; i < bangboo_expression_asset_count; ++i) {
        if (bangboo_expression_assets[i].id == expression_id) {
            return &bangboo_expression_assets[i];
        }
    }
    return NULL;
}

static void *aligned_buffer(void *allocation)
{
    uintptr_t address = (uintptr_t)allocation;
    address = (address + BANGBOO_EXPRESSION_BUFFER_ALIGNMENT - 1U) &
              ~(uintptr_t)(BANGBOO_EXPRESSION_BUFFER_ALIGNMENT - 1U);
    return (void *)address;
}

esp_err_t bangboo_expression_init(void)
{
    if (s_lottie != NULL) {
        return ESP_OK;
    }
    if (!display_lock(1000)) {
        return ESP_ERR_TIMEOUT;
    }

    s_buffer_allocation = heap_caps_calloc(
        1, BANGBOO_EXPRESSION_BUFFER_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (s_buffer_allocation == NULL) {
        display_unlock();
        return ESP_ERR_NO_MEM;
    }

    lv_obj_t *screen = lv_scr_act();
    lv_obj_set_style_bg_color(screen, lv_color_hex(0x000000), 0);
    lv_obj_set_style_bg_opa(screen, LV_OPA_COVER, 0);
    s_lottie = lv_lottie_create(screen);
    lv_obj_set_pos(s_lottie, 0, 0);
    lv_obj_add_flag(s_lottie, LV_OBJ_FLAG_HIDDEN);
    lv_lottie_set_buffer(s_lottie, BANGBOO_EXPRESSION_WIDTH,
                         BANGBOO_EXPRESSION_HEIGHT, aligned_buffer(s_buffer_allocation));
    s_animation = lv_lottie_get_anim(s_lottie);
    if (s_animation != NULL) {
        lv_anim_pause(s_animation);
    }
    display_unlock();
    ESP_LOGI(TAG, "renderer ready: expressions=%u manifest=0x%08lx buffer=%u",
             (unsigned)bangboo_expression_asset_count,
             (unsigned long)bangboo_expression_manifest_crc32,
             (unsigned)BANGBOO_EXPRESSION_BUFFER_BYTES);
    return ESP_OK;
}

esp_err_t bangboo_expression_show(uint32_t manifest_crc32, uint16_t expression_id,
                                  uint16_t frame, uint16_t options)
{
    if (manifest_crc32 != bangboo_expression_manifest_crc32) {
        return ESP_ERR_INVALID_VERSION;
    }
    const bangboo_expression_asset_t *asset = find_asset(expression_id);
    if (asset == NULL || asset->frame_count == 0) {
        return ESP_ERR_NOT_FOUND;
    }
    if ((options & BANGBOO_EXPRESSION_OPTION_LOOP) != 0U) {
        frame %= asset->frame_count;
    } else if (frame >= asset->frame_count) {
        return ESP_ERR_INVALID_ARG;
    }

    esp_err_t err = bangboo_expression_init();
    if (err != ESP_OK) {
        return err;
    }
    if (!display_lock(1000)) {
        return ESP_ERR_TIMEOUT;
    }

    if (s_active_expression != expression_id) {
        lv_lottie_set_src_data(s_lottie, asset->json, (size_t)(asset->json_end - asset->json));
        s_animation = lv_lottie_get_anim(s_lottie);
        if (s_animation == NULL || s_animation->end_value <= 0) {
            display_unlock();
            return ESP_FAIL;
        }
        lv_anim_pause(s_animation);
        s_active_expression = expression_id;
    }

    lv_obj_remove_flag(s_lottie, LV_OBJ_FLAG_HIDDEN);
    const int32_t end = s_animation->end_value;
    const int32_t target = (int32_t)(((uint32_t)frame * (uint32_t)end) /
                                     (uint32_t)asset->frame_count);
    s_animation->act_time = (int32_t)(((int64_t)target * s_animation->duration) / end);
    lv_anim_refr_now();
    lv_refr_now(NULL);
    display_unlock();
    return ESP_OK;
}

esp_err_t bangboo_expression_clear(void)
{
    if (s_lottie == NULL) {
        return ESP_OK;
    }
    if (!display_lock(1000)) {
        return ESP_ERR_TIMEOUT;
    }
    lv_obj_add_flag(s_lottie, LV_OBJ_FLAG_HIDDEN);
    lv_refr_now(NULL);
    display_unlock();
    return ESP_OK;
}

size_t bangboo_expression_count(void)
{
    return bangboo_expression_asset_count;
}

uint32_t bangboo_expression_manifest_crc(void)
{
    return bangboo_expression_manifest_crc32;
}
