"""nano-vllm-ascend: NPU (Ascend) platform plugin for nano-vllm.

This package provides Huawei Ascend NPU support for nano-vllm through
the platform plugin mechanism. When installed, nano-vllm will automatically
detect and use NPU if available.
"""


def register() -> str | None:
    """Register the NPU platform plugin.

    This function is called by nano-vllm's plugin system during initialization.
    It returns the platform class path if NPU is available, or None otherwise.

    Returns:
        str: Fully qualified class path "nanovllm_ascend.platform.NPUPlatform"
             if NPU is available.
        None: If NPU is not available (torch_npu not installed or no NPU device).
    """
    try:
        import torch

        # Try to import torch_npu
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            # torch_npu not installed, skip this plugin
            return None

        # Check if NPU is available
        if not torch.npu.is_available():
            return None

        # NPU is available, return the platform class path
        return "nanovllm_ascend.platform.NPUPlatform"

    except Exception:
        # Any error during detection, return None to skip this plugin
        return None


__all__ = ["register"]
