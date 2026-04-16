# nano-vllm-ascend

NPU (Ascend) platform plugin for [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).

## Overview

`nano-vllm-ascend` enables nano-vllm to run on Huawei Ascend NPU. It is a plugin package that registers itself via Python entry_points, so nano-vllm automatically detects and uses NPU when this package is installed.

## Relationship with nano-vllm

```
nano-vllm (core package)
├── Provides LLM inference engine
├── Default: CUDA support (flash-attn)
└── Platform abstraction layer (plugin interface)

nano-vllm-ascend (this plugin)
├── Depends on: nano-vllm
├── Provides: NPU platform implementation
└── Registers via: nanovllm.platform_plugins entry_point
```

This is similar to how [vllm-ascend](https://github.com/vllm-project/vllm-ascend) relates to [vllm](https://github.com/vllm-project/vllm).

## Installation

```bash
# Install nano-vllm (core package)
pip install nano-vllm

# Install nano-vllm-ascend (NPU plugin)
pip install nano-vllm-ascend
```

## Usage

After installation, nano-vllm will automatically detect NPU if available:

```python
from nanovllm import LLM, SamplingParams

# Automatically uses NPU if available and nano-vllm-ascend is installed
llm = LLM(model="/path/to/qwen3")

# Generate text
outputs = llm.generate(["Hello, world!"], SamplingParams(max_tokens=100))
print(outputs[0]["text"])
```

### Verify Platform

```python
from nanovllm.platform import get_platform

platform = get_platform()
print(f"Running on: {platform.device_name}")  # Output: "Running on: npu"
```

## Requirements

- **Hardware**: Huawei Ascend NPU (910B, 910, etc.)
- **Software**:
  - CANN (Ascend Computing Architecture)
  - torch-npu >= 2.1.0
  - nano-vllm >= 0.2.0

## Key Implementation Details

### Device Operations
- Uses `torch.npu.*` APIs instead of `torch.cuda.*`
- Distributed backend: HCCL (instead of NCCL)

### Attention Operations
- Prefill: `torch_npu.npu_fused_infer_attention_score` with TND layout
- Decode: `torch_npu._npu_paged_attention`
- KV cache: `torch_npu._npu_reshape_and_cache`

### Graph Capture
- Uses `torch.npu.NPUGraph()` instead of `torch.cuda.CUDAGraph()`

### Block Size
- NPU requires `block_size = 128` (hard requirement)

## License

MIT License

## Acknowledgments

This project is inspired by and references:
- [vllm](https://github.com/vllm-project/vllm) - The original vLLM project
- [vllm-ascend](https://github.com/vllm-project/vllm-ascend) - NPU support for vLLM
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) - Minimal vLLM implementation
