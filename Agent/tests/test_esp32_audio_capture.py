import struct

from bangboo_agent.adapters.audio import Esp32SerialCapture


def make_capture():
    capture = Esp32SerialCapture.__new__(Esp32SerialCapture)
    capture.rate = 16000
    capture.channels = 2
    capture.bits = 16
    capture.buffer = bytearray()
    capture.pcm = bytearray()
    capture.last_sequence = None
    return capture


def test_parser_skips_status_text_and_extracts_pcm():
    capture = make_capture()
    pcm = struct.pack("<hhhh", 100, -100, 200, -200)
    header = Esp32SerialCapture.HEADER.pack(
        Esp32SerialCapture.MAGIC, 42, len(pcm), 16000, 2, 16
    )
    capture.buffer.extend(b"BANGBOO:MIC_READY\r\n" + header + pcm)

    capture._parse()

    assert bytes(capture.pcm) == pcm
    assert capture.last_sequence == 42
    assert capture.buffer == b""


def test_parser_retains_partial_packet():
    capture = make_capture()
    pcm = struct.pack("<hh", 12, 34)
    packet = Esp32SerialCapture.HEADER.pack(
        Esp32SerialCapture.MAGIC, 7, len(pcm), 16000, 2, 16
    ) + pcm
    capture.buffer.extend(packet[:-2])
    capture._parse()
    assert capture.pcm == b""

    capture.buffer.extend(packet[-2:])
    capture._parse()
    assert bytes(capture.pcm) == pcm
    assert capture.last_sequence == 7
