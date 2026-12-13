"""Inference and quantization helpers for Vidu S3 Avatar and Editing Mini."""

from ._import_shims import install_flash_attn_stub

# Vidu-S3s engine imports flash_attn at module top level even though the
# quantized sage-attention path never calls it. Registering the stub here
# keeps the engine importable on platforms without a flash-attn build
# (notably Windows) without modifying any engine source file.
install_flash_attn_stub()
