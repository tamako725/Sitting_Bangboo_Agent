-- Reserve the onboard MAX98357A for raspi_audio_node's exclusive ALSA handle.
-- HDMI and USB audio devices remain managed by PipeWire/WirePlumber.
table.insert(alsa_monitor.rules, {
  matches = {
    {
      { "device.name", "matches", "alsa_card.platform-soc_sound" },
    },
  },
  apply_properties = {
    ["device.disabled"] = true,
  },
})
