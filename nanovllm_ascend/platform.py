"""NPU Platform implementation for Huawei Ascend."""

from typing import Tuple
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

from nanovllm.platform.base import Platform


class NPUPlatform(Platform):
    """Huawei Ascend NPU platform implementation.

    This platform provides NPU-specific implementations for:
    - Device operations (set_device, mem_get_info, etc.)
    - Distributed communication (HCCL backend)
    - Attention operations (npu_fused_infer_attention_score, _npu_paged_attention)
    - Graph capture (NPUGraph)
    """

    # NPU requires block_size to be 128
    SUPPORTED_BLOCK_SIZES = [128]

    @property
    def device_name(self) -> str:
        return "npu"

    @property
    def dist_backend(self) -> str:
        return "hccl"

    # ==================== Device Operations ====================

    def set_device(self, device_id: int) -> None:
        torch.npu.set_device(device_id)

    def mem_get_info(self) -> Tuple[int, int]:
        return torch.npu.mem_get_info()

    def empty_cache(self) -> None:
        torch.npu.empty_cache()

    def synchronize(self) -> None:
        torch.npu.synchronize()

    def reset_peak_memory_stats(self) -> None:
        torch.npu.reset_peak_memory_stats()

    def get_memory_stats(self) -> dict:
        stats = torch.npu.memory_stats()
        return {
            "allocated_bytes.all.peak": stats.get("allocated_bytes.all.peak", 0),
            "allocated_bytes.all.current": stats.get("allocated_bytes.all.current", 0),
        }

    # ==================== Graph Operations ====================

    def create_graph(self):
        """Create an NPUGraph for computation graph capture."""
        if torch_npu is None:
            raise ImportError("torch_npu is required for NPU platform")
        return torch.npu.NPUGraph()

    def capture_graph(self, graph, pool):
        """Context manager for capturing NPU computation graph."""
        return torch.npu.graph(graph, pool=pool)

    # ==================== Attention Operations ====================

    def flash_attention_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        scale: float,
        block_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flash Attention for prefill phase using NPU ops.

        Uses torch_npu.npu_fused_infer_attention_score with TND layout.

        Args:
            q: Query tensor [num_tokens, num_heads, head_dim]
            k: Key tensor [num_tokens, num_kv_heads, head_dim] or cached K
            v: Value tensor [num_tokens, num_kv_heads, head_dim] or cached V
            cu_seqlens_q: Cumulative sequence lengths for queries
            cu_seqlens_k: Cumulative sequence lengths for keys
            max_seqlen_q: Maximum query sequence length
            max_seqlen_k: Maximum key sequence length
            scale: Softmax scale
            block_table: Block table for paged attention (optional)

        Returns:
            Attention output tensor [num_tokens, num_heads, head_dim]
        """
        if torch_npu is None:
            raise ImportError("torch_npu is required for NPU platform")

        num_heads = q.shape[1]
        num_kv_heads = k.shape[1] if k.dim() == 3 else k.shape[2]

        # Convert cumulative sequence lengths to actual sequence lengths
        # npu_fused_infer_attention_score expects actual_seq_lengths format
        actual_seq_lengths_q = cu_seqlens_q[1:].tolist()
        actual_seq_lengths_kv = cu_seqlens_k[1:].tolist()

        # For NPU, when using sparse_mode=3 (causal), we need to provide a 2048x2048 int8 mask
        # Create an upper triangular mask (upper triangle = 1 for masked positions)
        # This is the standard causal mask format expected by NPU FA
        if not hasattr(self, '_causal_mask') or self._causal_mask is None:
            self._causal_mask = torch.triu(
                torch.ones(2048, 2048, dtype=torch.int8, device=q.device),
                diagonal=1
            )

        output, _ = torch_npu.npu_fused_infer_attention_score(
            query=q,
            key=k,
            value=v,
            atten_mask=self._causal_mask,
            block_table=block_table,
            input_layout="TND",
            actual_seq_lengths=actual_seq_lengths_q,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            scale=scale,
            sparse_mode=3,  # Causal mask
        )

        return output

    def flash_attention_decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Paged Attention for decode phase using NPU ops.

        For 910C/A3 hardware, uses torch_npu.npu_fused_infer_attention_score as fallback
        since _npu_paged_attention is not compatible with this hardware.

        Args:
            q: Query tensor [batch_size, num_heads, head_dim]
            k_cache: Key cache [num_blocks, block_size, num_kv_heads, head_dim]
            v_cache: Value cache [num_blocks, block_size, num_kv_heads, head_dim]
            block_tables: Block tables [batch_size, max_blocks_per_seq]
            context_lens: Context lengths [batch_size]
            scale: Softmax scale

        Returns:
            Attention output tensor [batch_size, num_heads, head_dim]
        """
        if torch_npu is None:
            raise ImportError("torch_npu is required for NPU platform")

        num_heads = q.shape[1]
        num_kv_heads = k_cache.shape[2]
        batch_size = q.shape[0]
        head_dim = q.shape[2]
        max_blocks = block_tables.shape[1]
        block_size = k_cache.shape[1]

        # Create causal mask (2048x2048 int8 upper triangular) for fused attention
        if not hasattr(self, '_causal_mask') or self._causal_mask is None:
            self._causal_mask = torch.triu(
                torch.ones(2048, 2048, dtype=torch.int8, device=q.device),
                diagonal=1
            )

        output_list = []

        for batch_idx in range(batch_size):
            seq_len = context_lens[batch_idx].item()
            num_blocks_needed = (seq_len + block_size - 1) // block_size

            # Gather KV from paged cache for this batch
            batch_k_list = []
            batch_v_list = []

            for block_idx in range(num_blocks_needed):
                block_id = block_tables[batch_idx, block_idx].item()
                if block_id < 0:
                    continue

                block_k = k_cache[block_id]  # [block_size, num_kv_heads, head_dim]
                block_v = v_cache[block_id]

                batch_k_list.append(block_k)
                batch_v_list.append(block_v)

            # Stack and reshape to TND layout
            if batch_k_list:
                k_tnd = torch.cat(batch_k_list, dim=0)[:seq_len]  # [seq_len, num_kv_heads, head_dim]
                v_tnd = torch.cat(batch_v_list, dim=0)[:seq_len]
            else:
                # Empty sequence (shouldn't happen)
                k_tnd = torch.zeros(1, num_kv_heads, head_dim, dtype=q.dtype, device=q.device)
                v_tnd = torch.zeros(1, num_kv_heads, head_dim, dtype=q.dtype, device=q.device)
                seq_len = 1

            # Query for this batch
            q_batch = q[batch_idx:batch_idx+1]  # [1, num_heads, head_dim]

            # Actual sequence lengths (query has length 1, KV has seq_len)
            actual_seq_lengths = [1]
            actual_seq_lengths_kv = [seq_len]

            # Use fused attention as fallback for 910C
            output_batch, _ = torch_npu.npu_fused_infer_attention_score(
                query=q_batch,
                key=k_tnd if k_tnd.shape[0] > 0 else torch.zeros(1, num_kv_heads, head_dim, dtype=q.dtype, device=q.device),
                value=v_tnd if v_tnd.shape[0] > 0 else torch.zeros(1, num_kv_heads, head_dim, dtype=q.dtype, device=q.device),
                atten_mask=self._causal_mask,
                input_layout="TND",
                actual_seq_lengths=actual_seq_lengths,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                num_key_value_heads=num_kv_heads,
                num_heads=num_heads,
                scale=scale,
                sparse_mode=3,
            )
            output_list.append(output_batch)

        # Concatenate all batch outputs
        output = torch.cat(output_list, dim=0) if output_list else torch.empty(batch_size, num_heads, head_dim, dtype=q.dtype, device=q.device)
        return output

    def store_kv_cache(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store key-value pairs into the KV cache.

        Uses torch_npu._npu_reshape_and_cache.

        Args:
            key: Key tensor [num_tokens, num_kv_heads, head_dim]
            value: Value tensor [num_tokens, num_kv_heads, head_dim]
            k_cache: Key cache tensor
            v_cache: Value cache tensor
            slot_mapping: Slot indices for storage
        """
        if torch_npu is None:
            raise ImportError("torch_npu is required for NPU platform")

        torch_npu._npu_reshape_and_cache(
            key=key,
            value=value,
            key_cache=k_cache,
            value_cache=v_cache,
            slot_indices=slot_mapping,
        )

    def get_supported_block_sizes(self) -> list:
        """Get supported block sizes for this platform.

        NPU requires block_size to be 128.
        """
        return self.SUPPORTED_BLOCK_SIZES
