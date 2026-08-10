#pragma once

#include "esp_err.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BANGBOO_EXPRESSION_PROTOCOL_VERSION 1U
#define BANGBOO_EXPRESSION_PAYLOAD_SIZE 12U

typedef struct {
    uint32_t manifest_crc32;
    uint16_t expression_id;
    uint16_t frame;
    uint16_t options;
    uint16_t reserved;
} bangboo_expression_command_t;

esp_err_t bangboo_expression_init(void);
esp_err_t bangboo_expression_show(uint32_t manifest_crc32, uint16_t expression_id,
esp_err_t bangboo_expression_clear(void);
                                  uint16_t frame, uint16_t options);
size_t bangboo_expression_count(void);
uint32_t bangboo_expression_manifest_crc(void);

#ifdef __cplusplus
}
#endif
