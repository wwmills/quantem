import torch

from quantem.core.ml.ddp import DDPMixin


class _Host(DDPMixin):
    pass


def test_setup_distributed_resolves_device():
    host = _Host()
    host.setup_distributed(device="cpu")
    assert host.device == torch.device("cpu")
    if torch.cuda.is_available():
        for requested in (None, "cuda"):
            host.setup_distributed(device=requested)
            current = torch.device("cuda", torch.cuda.current_device())
            assert host.device == current, f"device={requested!r}"
        host.setup_distributed(device="cuda:0")
        assert host.device == torch.device("cuda", 0)
