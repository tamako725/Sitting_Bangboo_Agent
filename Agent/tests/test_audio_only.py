from bangboo_agent.config import load_config, with_runtime_overrides
from bangboo_agent.supervisor import Supervisor
from bangboo_agent.adapters.audio import select_arecord_device
import pytest


def test_audio_only_supervisor_starts_c_line_and_loopback_monitor():
    config = with_runtime_overrides(load_config(), audio_only=True)
    supervisor = Supervisor(config)

    assert [spec.name for spec in supervisor.specs] == [
        "line-c-audio",
        "local-audio-monitor",
    ]


def test_local_audio_monitor_is_loopback_only():
    config = load_config()

    assert config["local_audio_monitor"] == {
        "enabled": True,
        "host": "127.0.0.1",
        "port": 8877,
    }


def test_production_audio_output_uses_direct_ethernet_receiver():
    config = load_config()

    assert config["remote_audio_output"]["endpoint"] == (
        "http://192.168.50.2:8879/api/v1/perception/audio"
    )
    assert config["remote_audio_input"]["host"] == "192.168.50.2"


def test_auto_audio_device_prefers_usb_microphone_and_ignores_ape():
    listing = """\
card 1: APE [NVIDIA Jetson Orin NX APE], device 0: ADMAIF1 []
card 2: HKMIC [HK-MIC], device 0: USB Audio [USB Audio]
"""

    assert select_arecord_device(listing) == "plughw:CARD=HKMIC,DEV=0"


def test_full_agent_uses_remote_c_line_on_raspberry_pi():
    config = load_config()
    config["audio_input"]["enabled"] = False
    config["remote_audio_output"]["enabled"] = False
    config["remote_audio_input"]["enabled"] = True
    supervisor = Supervisor(config)

    names = [spec.name for spec in supervisor.specs]
    assert "line-c-remote-audio" in names
    assert "line-c-audio" not in names


def test_local_and_remote_audio_inputs_are_mutually_exclusive():
    config = load_config()
    config["audio_input"]["enabled"] = True
    config["remote_audio_input"]["enabled"] = True

    with pytest.raises(ValueError, match="cannot both be enabled"):
        Supervisor(config)
