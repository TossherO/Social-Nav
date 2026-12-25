"""Read-only CUDA layers uploaded from one complete host grid."""
from dataclasses import dataclass
import copy

import numpy as np


@dataclass(frozen=True)
class DeviceGridSnapshot:
    metadata: dict
    _layers: dict
    ready: object

    @classmethod
    def upload(cls, host, device, metrics):
        """Only control consumes device layers. Other consumers share the sealed host grid."""
        import torch

        if any(values.flags.writeable for values in host.layers.values()):
            raise ValueError('Device upload requires a sealed host grid')
        # The host retains the measured grid for safety. DWA consumes just
        # the background when present, otherwise the original occupancy.
        name = 'navigation_occupancy' if 'navigation_occupancy' in host.layers else 'occupancy'
        source = host.layers[name]
        if source.dtype != np.int8:
            raise ValueError('Expected signed occupancy cells')
        values = torch.empty(source.shape, dtype=torch.int8, pin_memory=True)
        np.copyto(values.numpy(), source)
        tensor = values.to(device, non_blocking=True)
        metrics.transfer('h2d', source.nbytes, 'flat_navigation_dwa')
        return cls.seal(host.metadata, {name: tensor})

    @classmethod
    def seal(cls, metadata, layers):
        import torch

        if not layers or any(
            not t.is_cuda or tuple(t.shape) != tuple(metadata['shape'])
            for t in layers.values()
        ):
            raise ValueError('Device layers must share the explicit grid shape')
        devices = {t.device for t in layers.values()}
        if len(devices) != 1:
            raise ValueError('A device snapshot belongs to one GPU')
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(next(iter(devices))))
        return cls(copy.deepcopy(metadata), dict(layers), ready)

    def consume(self, stream=None):
        """Trusted same-process consumers only; no producer may mutate sealed tensors."""
        import torch

        stream = stream or torch.cuda.current_stream(next(iter(self._layers.values())).device)
        stream.wait_event(self.ready)
        for tensor in self._layers.values():
            tensor.record_stream(stream)
        return dict(self._layers)
