#include "bangboo_audio.h"
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/i2s_std.h"
#include "esp_codec_dev.h"
#include "esp_codec_dev_defaults.h"
#include "esp_check.h"
#include "esp_err.h"
#include "esp_log.h"
#include "es8311_codec.h"
#include "es7210_adc.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static const char *TAG = "bangboo_audio";

/* ESP32-S3 RGB Matrix board audio pins from vendor BSP. */
#define BANGBOO_I2C_PORT I2C_NUM_0
#define BANGBOO_I2C_SCL GPIO_NUM_48
#define BANGBOO_I2C_SDA GPIO_NUM_47

#define BANGBOO_I2S_PORT I2S_NUM_0
#define BANGBOO_I2S_MCLK GPIO_NUM_12
#define BANGBOO_I2S_BCLK GPIO_NUM_43
#define BANGBOO_I2S_WS GPIO_NUM_38
#define BANGBOO_I2S_DOUT GPIO_NUM_21
#define BANGBOO_I2S_DIN GPIO_NUM_39
#define BANGBOO_POWER_AMP_IO GPIO_NUM_11

static i2c_master_bus_handle_t s_i2c_bus = NULL;
static i2s_chan_handle_t s_i2s_tx_chan = NULL;
static i2s_chan_handle_t s_i2s_rx_chan = NULL;
static const audio_codec_data_if_t *s_i2s_data_if = NULL;
static esp_codec_dev_handle_t s_mic = NULL;
static esp_codec_dev_handle_t s_speaker = NULL;
static bool s_mic_opened = false;
static bool s_speaker_opened = false;
static bool s_speaker_enabled = false;
static uint8_t s_speaker_volume = BANGBOO_AUDIO_DEFAULT_SPEAKER_VOLUME;

static esp_err_t bangboo_audio_i2c_init(void)
{
    if (s_i2c_bus != NULL) {
        return ESP_OK;
    }

    const i2c_master_bus_config_t bus_cfg = {
        .i2c_port = BANGBOO_I2C_PORT,
        .sda_io_num = BANGBOO_I2C_SDA,
        .scl_io_num = BANGBOO_I2C_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags = {
            .enable_internal_pullup = true,
        },
    };

    return i2c_new_master_bus(&bus_cfg, &s_i2c_bus);
}

static esp_err_t bangboo_audio_i2s_init(void)
{
    if (s_i2s_data_if != NULL) {
        return ESP_OK;
    }

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(BANGBOO_I2S_PORT, I2S_ROLE_MASTER);
    chan_cfg.auto_clear = true;
    ESP_RETURN_ON_ERROR(i2s_new_channel(&chan_cfg, &s_i2s_tx_chan, &s_i2s_rx_chan),
                        TAG,
                        "i2s_new_channel failed");

    const i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(BANGBOO_AUDIO_SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = BANGBOO_I2S_MCLK,
            .bclk = BANGBOO_I2S_BCLK,
            .ws = BANGBOO_I2S_WS,
            .dout = BANGBOO_I2S_DOUT,
            .din = BANGBOO_I2S_DIN,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };

    ESP_RETURN_ON_ERROR(i2s_channel_init_std_mode(s_i2s_tx_chan, &std_cfg), TAG, "I2S TX init failed");
    ESP_RETURN_ON_ERROR(i2s_channel_init_std_mode(s_i2s_rx_chan, &std_cfg), TAG, "I2S RX init failed");
    ESP_RETURN_ON_ERROR(i2s_channel_enable(s_i2s_tx_chan), TAG, "I2S TX enable failed");
    ESP_RETURN_ON_ERROR(i2s_channel_enable(s_i2s_rx_chan), TAG, "I2S RX enable failed");

    audio_codec_i2s_cfg_t i2s_cfg = {
        .port = BANGBOO_I2S_PORT,
        .rx_handle = s_i2s_rx_chan,
        .tx_handle = s_i2s_tx_chan,
    };
    s_i2s_data_if = audio_codec_new_i2s_data(&i2s_cfg);
    return s_i2s_data_if ? ESP_OK : ESP_ERR_NO_MEM;
}

static esp_err_t bangboo_audio_microphone_init(void)
{
    if (s_mic_opened) {
        return ESP_OK;
    }

    audio_codec_i2c_cfg_t i2c_cfg = {
        .port = BANGBOO_I2C_PORT,
        .addr = ES7210_CODEC_DEFAULT_ADDR,
        .bus_handle = s_i2c_bus,
    };
    const audio_codec_ctrl_if_t *i2c_ctrl_if = audio_codec_new_i2c_ctrl(&i2c_cfg);
    if (i2c_ctrl_if == NULL) {
        return ESP_ERR_NO_MEM;
    }

    es7210_codec_cfg_t es7210_cfg = {
        .ctrl_if = i2c_ctrl_if,
    };
    const audio_codec_if_t *es7210_dev = es7210_codec_new(&es7210_cfg);
    if (es7210_dev == NULL) {
        return ESP_ERR_NO_MEM;
    }

    esp_codec_dev_cfg_t mic_cfg = {
        .dev_type = ESP_CODEC_DEV_TYPE_IN,
        .codec_if = es7210_dev,
        .data_if = s_i2s_data_if,
    };
    s_mic = esp_codec_dev_new(&mic_cfg);
    if (s_mic == NULL) {
        return ESP_ERR_NO_MEM;
    }

    esp_codec_dev_sample_info_t sample_info = {
        .sample_rate = BANGBOO_AUDIO_SAMPLE_RATE,
        .channel = BANGBOO_AUDIO_CHANNELS,
        .bits_per_sample = BANGBOO_AUDIO_BITS_PER_SAMPLE,
    };
    if (esp_codec_dev_open(s_mic, &sample_info) != ESP_CODEC_DEV_OK) {
        return ESP_FAIL;
    }

    (void)esp_codec_dev_set_in_gain(s_mic, 30.0f);
    s_mic_opened = true;
    ESP_LOGI(TAG,
             "Microphone ready: %d Hz, %d ch, %d bit, I2C SDA=%d SCL=%d, I2S MCLK=%d BCLK=%d WS=%d DIN=%d",
             BANGBOO_AUDIO_SAMPLE_RATE,
             BANGBOO_AUDIO_CHANNELS,
             BANGBOO_AUDIO_BITS_PER_SAMPLE,
             BANGBOO_I2C_SDA,
             BANGBOO_I2C_SCL,
             BANGBOO_I2S_MCLK,
             BANGBOO_I2S_BCLK,
             BANGBOO_I2S_WS,
             BANGBOO_I2S_DIN);
    return ESP_OK;
}

static esp_err_t bangboo_audio_speaker_init(void)
{
    if (s_speaker_opened) {
        return ESP_OK;
    }

    const audio_codec_gpio_if_t *gpio_if = audio_codec_new_gpio();
    if (gpio_if == NULL) {
        return ESP_ERR_NO_MEM;
    }

    audio_codec_i2c_cfg_t i2c_cfg = {
        .port = BANGBOO_I2C_PORT,
        .addr = ES8311_CODEC_DEFAULT_ADDR,
        .bus_handle = s_i2c_bus,
    };
    const audio_codec_ctrl_if_t *i2c_ctrl_if = audio_codec_new_i2c_ctrl(&i2c_cfg);
    if (i2c_ctrl_if == NULL) {
        return ESP_ERR_NO_MEM;
    }

    esp_codec_dev_hw_gain_t gain = {
        .pa_voltage = 5.0,
        .codec_dac_voltage = 3.3,
    };

    es8311_codec_cfg_t es8311_cfg = {
        .ctrl_if = i2c_ctrl_if,
        .gpio_if = gpio_if,
        .codec_mode = ESP_CODEC_DEV_WORK_MODE_DAC,
        .pa_pin = BANGBOO_POWER_AMP_IO,
        .pa_reverted = false,
        .master_mode = false,
        .use_mclk = true,
        .digital_mic = false,
        .invert_mclk = false,
        .invert_sclk = false,
        .hw_gain = gain,
    };
    const audio_codec_if_t *es8311_dev = es8311_codec_new(&es8311_cfg);
    if (es8311_dev == NULL) {
        return ESP_ERR_NO_MEM;
    }

    esp_codec_dev_cfg_t speaker_cfg = {
        .dev_type = ESP_CODEC_DEV_TYPE_OUT,
        .codec_if = es8311_dev,
        .data_if = s_i2s_data_if,
    };
    s_speaker = esp_codec_dev_new(&speaker_cfg);
    if (s_speaker == NULL) {
        return ESP_ERR_NO_MEM;
    }

    esp_codec_dev_sample_info_t sample_info = {
        .sample_rate = BANGBOO_AUDIO_SAMPLE_RATE,
        .channel = BANGBOO_AUDIO_CHANNELS,
        .bits_per_sample = BANGBOO_AUDIO_BITS_PER_SAMPLE,
    };
    if (esp_codec_dev_open(s_speaker, &sample_info) != ESP_CODEC_DEV_OK) {
        return ESP_FAIL;
    }

    (void)esp_codec_dev_set_out_vol(s_speaker, s_speaker_volume);
    (void)esp_codec_dev_set_out_mute(s_speaker, true);
    s_speaker_opened = true;
    ESP_LOGI(TAG,
             "Speaker ready: volume=%d, PA=%d, I2S DOUT=%d",
             s_speaker_volume,
             BANGBOO_POWER_AMP_IO,
             BANGBOO_I2S_DOUT);
    return ESP_OK;
}

esp_err_t bangboo_audio_init(void)
{
    ESP_RETURN_ON_ERROR(bangboo_audio_i2c_init(), TAG, "I2C init failed");
    ESP_RETURN_ON_ERROR(bangboo_audio_i2s_init(), TAG, "I2S init failed");

    const esp_err_t mic_err = bangboo_audio_microphone_init();
    const esp_err_t speaker_err = bangboo_audio_speaker_init();
    if (speaker_err != ESP_OK) {
        ESP_LOGW(TAG, "Speaker init failed: %s", esp_err_to_name(speaker_err));
    }
    return mic_err;
}

esp_err_t bangboo_audio_read(void *data, size_t len, size_t *bytes_read)
{
    if (data == NULL || len == 0 || bytes_read == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!s_mic_opened || s_mic == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    *bytes_read = 0;
    const int ret = esp_codec_dev_read(s_mic, data, (int)len);
    if (ret == ESP_CODEC_DEV_OK) {
        *bytes_read = len;
        return ESP_OK;
    }
    if (ret == ESP_CODEC_DEV_INVALID_ARG) {
        return ESP_ERR_INVALID_ARG;
    }
    if (ret == ESP_CODEC_DEV_WRONG_STATE) {
        return ESP_ERR_INVALID_STATE;
    }
    if (ret == ESP_CODEC_DEV_NOT_SUPPORT) {
        return ESP_ERR_NOT_SUPPORTED;
    }
    if (ret == ESP_CODEC_DEV_NOT_FOUND) {
        return ESP_ERR_NOT_FOUND;
    }
    return ESP_FAIL;
}

esp_err_t bangboo_audio_write(void *data, size_t len)
{
    if (data == NULL || len == 0) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!s_speaker_opened || s_speaker == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    const int ret = esp_codec_dev_write(s_speaker, data, (int)len);
    if (ret == ESP_CODEC_DEV_OK) {
        return ESP_OK;
    }
    if (ret == ESP_CODEC_DEV_INVALID_ARG) {
        return ESP_ERR_INVALID_ARG;
    }
    if (ret == ESP_CODEC_DEV_WRONG_STATE) {
        return ESP_ERR_INVALID_STATE;
    }
    if (ret == ESP_CODEC_DEV_NOT_SUPPORT) {
        return ESP_ERR_NOT_SUPPORTED;
    }
    if (ret == ESP_CODEC_DEV_NOT_FOUND) {
        return ESP_ERR_NOT_FOUND;
    }
    return ESP_FAIL;
}

esp_err_t bangboo_audio_set_speaker_enabled(bool enabled)
{
    if (!s_speaker_opened || s_speaker == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    if (enabled && esp_codec_dev_set_out_vol(s_speaker, s_speaker_volume) != ESP_CODEC_DEV_OK) {
        return ESP_FAIL;
    }

    const bool muted = !enabled || s_speaker_volume == 0;
    if (esp_codec_dev_set_out_mute(s_speaker, muted) != ESP_CODEC_DEV_OK) {
        return ESP_FAIL;
    }
    s_speaker_enabled = enabled;
    return ESP_OK;
}

esp_err_t bangboo_audio_set_speaker_volume(uint8_t volume_percent)
{
    if (volume_percent > 100) {
        return ESP_ERR_INVALID_ARG;
    }

    s_speaker_volume = volume_percent;
    if (!s_speaker_opened || s_speaker == NULL) {
        return ESP_OK;
    }

    if (esp_codec_dev_set_out_vol(s_speaker, s_speaker_volume) != ESP_CODEC_DEV_OK) {
        return ESP_FAIL;
    }
    const bool muted = !s_speaker_enabled || s_speaker_volume == 0;
    if (esp_codec_dev_set_out_mute(s_speaker, muted) != ESP_CODEC_DEV_OK) {
        return ESP_FAIL;
    }
    return ESP_OK;
}
