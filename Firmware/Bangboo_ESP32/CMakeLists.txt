cmake_minimum_required(VERSION 3.22)

set(IDF_TARGET esp32s3)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(bangboo_device)

# ESP-IDF 6 compatibility for esp_codec_dev 1.3.6:
# - its CMake metadata still depends on the legacy aggregate "driver" component,
#   while the code includes split driver headers such as driver/i2c_master.h.
# - this project uses ES8311 over I2C/I2S only, so the SPI control source is
#   removed to avoid IDF 6 SPI host compatibility issues.
idf_component_get_property(ESP_CODEC_DEV_LIB espressif__esp_codec_dev COMPONENT_LIB)
if(ESP_CODEC_DEV_LIB)
    target_link_libraries(${ESP_CODEC_DEV_LIB}
        PUBLIC
            idf::esp_driver_gpio
            idf::esp_driver_i2c
            idf::esp_driver_i2s
            idf::esp_driver_spi
    )

    get_target_property(ESP_CODEC_DEV_SOURCES ${ESP_CODEC_DEV_LIB} SOURCES)
    if(ESP_CODEC_DEV_SOURCES)
        foreach(SOURCE_FILE IN LISTS ESP_CODEC_DEV_SOURCES)
            if(SOURCE_FILE MATCHES "audio_codec_ctrl_spi\\.c$")
                list(REMOVE_ITEM ESP_CODEC_DEV_SOURCES "${SOURCE_FILE}")
            endif()
        endforeach()
        set_property(TARGET ${ESP_CODEC_DEV_LIB} PROPERTY SOURCES "${ESP_CODEC_DEV_SOURCES}")
    endif()
endif()
