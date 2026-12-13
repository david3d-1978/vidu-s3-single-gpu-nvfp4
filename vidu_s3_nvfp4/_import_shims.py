"""Zero-invasion import shims for optional platform-specific dependencies.

Vidu-S3s engine imports flash_attn at module top level in a few files, but the
quantized sage-attention execution path never invokes it. flash-attn has no
viable Windows build, so when it is genuinely absent we register a stub module
that only raises if someone actually calls the flash path. Real flash_attn
installations are never shadowed.
"""
from __future__ import annotations

import sys
import types


def install_flash_attn_stub() -> None:
    try:
        import flash_attn  # noqa: F401
        return  # Real installation present; nothing to do.
    except ImportError:
        pass
    if "flash_attn" in sys.modules:
        return

    def _missing(*args, **kwargs):
        raise ImportError(
            "flash_attn is not installed; this attention path requires it. "
            "The quantized sage-attention path does not use flash_attn."
        )

    import importlib.machinery

    module = types.ModuleType("flash_attn")
    module.flash_attn_func = _missing
    module.flash_attn_varlen_func = _missing
    module.__vidu_stub__ = True
    module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    module.__path__ = []
    sys.modules["flash_attn"] = module
