# Agent Notes

## Project role

This repository is the low-level Vidu-S3 single-GPU NVFP4 runtime. It contains loaders, runners, downloaders, quantization backends, and Windows runtime support. It is code-only: do not vendor model weights into this repository.

## Model weight locations

Do not copy large model weights into this repository or its `vidu-s3-workspace` unless a test explicitly requires it.

On the primary Windows validation machine, the consolidated loccraft slim weights live under the ComfyUI model root:

```text
C:\ComfyUI_Data\models\vidu-s3\loccraft
```

Expected layout:

```text
C:\ComfyUI_Data\models\vidu-s3\loccraft\
├── diffusion_models\
│   ├── vidu_s3_avatar_mini_backbone_nvfp4.safetensors
│   └── vidu_s3_avatar_refiner_nvfp4.safetensors
├── vae\
│   └── vidu_s3_wan22_encoder_bf16.safetensors
└── text_encoders\vidu_s3_t5gemma_9b_int4\
    ├── config/tokenizer/sidecar files
    └── vidu_s3_t5gemma_9b_int4.safetensors
```

The corresponding ComfyUI model root on that machine is:

```text
C:\ComfyUI_Data\models\vidu-s3
```

This is a machine-specific development layout, not the public zero-configuration install default. The ComfyUI wrapper documents `<ComfyUI>/models/vidu-s3-nvfp4` for new installations.

## Runtime behavior notes

- Slim loccraft mode uses direct NVFP4 backbone/refiner loading, Wan encoder-only BF16, and T5Gemma W4A16 INT4.
- `scripts/download_avatar_mini.py --slim` downloads only support files and diffusion metadata, not the large official INT8/BF16 model weights.
- Official-cache fallback weights were intentionally removed from the primary validation machine to save space. If needed, they can be downloaded and converted again; do not assume `quant_cache` exists locally.
