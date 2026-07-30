set(BANGBOO_EXPRESSION_ASSETS
    "expression_assets/expression_001.json"
    "expression_assets/expression_002.json"
    "expression_assets/expression_003.json"
    "expression_assets/expression_004.json"
    "expression_assets/expression_005.json"
    "expression_assets/expression_006.json"
    "expression_assets/expression_007.json"
    "expression_assets/expression_008.json"
    "expression_assets/expression_009.json"
    "expression_assets/expression_010.json"
    "expression_assets/expression_011.json"
    "expression_assets/expression_012.json"
    "expression_assets/expression_013.json"
    "expression_assets/expression_014.json"
    "expression_assets/expression_015.json"
    "expression_assets/expression_016.json"
    "expression_assets/expression_017.json"
)

idf_component_register(
    SRCS
        "bangboo_device.c"
        "bangboo_expression.c"
        "bangboo_expression_assets.c"
    REQUIRES
        bangboo_audio
        bangboo_display
        esp_driver_usb_serial_jtag
        heap
        lvgl__lvgl
    INCLUDE_DIRS ""
    EMBED_TXTFILES ${BANGBOO_EXPRESSION_ASSETS}
)
