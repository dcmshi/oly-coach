"""Make GEM-X / SOMA-X run on a non-NVIDIA torch "cuda" device (AMD ROCm).

SOMA-X 0.3.3 defaults to NVIDIA Warp kernels for skinning and for the skeleton
rotation fit. Warp only has CUDA and CPU back ends, so on ROCm
`wp.device_from_torch(cuda:0)` raises IndexError. SOMA ships a dense PyTorch
implementation of both steps; GEM just never selects it. This shim selects it at
run time without touching either package's source:

  * SOMALayer(mode="warp")                 -> mode="torch"   (dense PyTorch LBS)
  * SkeletonTransfer(use_warp_for_rotations=True) -> False   (PyTorch rotation fit)

Call install() before building any GEM model. It is a no-op when Warp has a CUDA device.
"""
from __future__ import annotations

import functools


def install(force: bool = False) -> bool:
    import warp as wp

    wp.config.quiet = True
    wp.init()
    if wp.get_cuda_device_count() > 0 and not force:
        return False

    import soma
    from soma.geometry import skeleton_transfer as st

    layer_init = soma.SOMALayer.__init__

    @functools.wraps(layer_init)
    def _layer_init(self, *args, **kwargs):
        if kwargs.get("mode", "warp") == "warp":
            kwargs["mode"] = "torch"
        return layer_init(self, *args, **kwargs)

    soma.SOMALayer.__init__ = _layer_init

    st_init = st.SkeletonTransfer.__init__

    @functools.wraps(st_init)
    def _st_init(self, *args, **kwargs):
        kwargs["use_warp_for_rotations"] = False
        return st_init(self, *args, **kwargs)

    st.SkeletonTransfer.__init__ = _st_init
    return True
