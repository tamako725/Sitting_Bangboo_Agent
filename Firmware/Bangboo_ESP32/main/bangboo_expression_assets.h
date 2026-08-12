#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint16_t id;
    uint16_t frame_count;
    float fps;
    const char *sha256_prefix;
    const uint8_t *json;
    const uint8_t *json_end;
} bangboo_expression_asset_t;

extern const bangboo_expression_asset_t bangboo_expression_assets[];
extern const size_t bangboo_expression_asset_count;
extern const uint32_t bangboo_expression_manifest_crc32;
