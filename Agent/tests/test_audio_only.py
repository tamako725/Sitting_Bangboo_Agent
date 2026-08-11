from bangboo_agent.config import load_config, with_runtime_overrides
from bangboo_agent.supervisor import Supervisor


def test_audio_only_supervisor_starts_only_c_line():
    config = with_runtime_overrides(load_config(), audio_only=True)
    supervisor = Supervisor(config)

    assert [spec.name for spec in supervisor.specs] == ["line-c-audio"]
