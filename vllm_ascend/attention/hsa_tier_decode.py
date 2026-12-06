# SPDX-License-Identifier: Apache-2.0

import logging
import os
import re

import torch

logger = logging.getLogger(__name__)

_WEIGHT_CACHE: dict[str, dict] = {}


def load_tier_weights(path):
    # tier_weights checkpoint produced by hsa train_distill, keyed by decoder
    # layer index: {layer_idx: (w_q_lat, w_k_lat)}. Cached process-wide: every
    # MLA layer manager reads the same file once.
    if not path:
        return {}
    if path in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[path]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"hsa_tier_weights file not found: {path}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    _WEIGHT_CACHE[path] = blob
    logger.info("loaded hsa tier weights for %d layers from %s", len(blob), path)
    return blob


def _layer_index(layer_name):
    # Layer name looks like "model.layers.17.self_attn"; the decoder layer
    # index is the last integer in the name.
    matches = re.findall(r"\d+", layer_name or "")
    if not matches:
        raise RuntimeError(f"cannot extract layer index from layer name: {layer_name!r}")
    return int(matches[-1])


class _AttnAdapter:
    # Adapts AscendMLAImpl to the hsa TierStore attn contract: vLLM linears
    # return tuples while the store expects tensors, and the store reads dims
    # as plain attributes.
    def __init__(self, impl):
        self.kv_lora_rank = impl.kv_lora_rank
        self.qk_rope_head_dim = impl.qk_rope_head_dim
        self.qk_nope_head_dim = impl.qk_nope_head_dim
        self.v_head_dim = impl.v_head_dim
        self.num_heads = impl.num_heads
        self.q_head_dim = impl.qk_head_dim
        self.kv_a_layernorm = impl.kv_a_layernorm
        kv_b_proj = impl.kv_b_proj

        def _kv_b_proj(x):
            out = kv_b_proj(x)
            return out[0] if isinstance(out, tuple) else out

        self.kv_b_proj = _kv_b_proj


class HsaTierDecodeManager:
    # Per-(layer, sequence) tier decode for MLA layers under
    # enable_hsa_tier_decode (hsa issue #14 B1). Stores raw compressed rows
    # (pre-norm latent + rope, the hsa train_distill row convention) per
    # sequence; decode replaces the paged-KV read and the fused attention
    # kernel with a two-level top-k search over the store. Sequences are
    # keyed by their first block-table entry; a store must grow by exactly
    # the number of newly processed tokens each step, otherwise the step
    # fails loudly (block-table reuse or prefix-cache sharing would silently
    # corrupt context otherwise). Mixed prefill+decode batches are rejected
    # by the attention impl; the scheduler must keep prefills and decodes in
    # separate steps under this flag.

    def __init__(
        self,
        impl,
        topk=64,
        window=512,
        block=2048,
        weights_path="",
        search_blocks=8,
    ):
        if impl.use_mla_rope:
            raise RuntimeError(
                "enable_hsa_tier_decode requires use_mla_rope=False; hsa tier "
                "weights are trained on unrotated MLA queries"
            )
        try:
            from hsa.decode.tier_store import TierStore
        except ImportError as exc:
            raise RuntimeError(
                "enable_hsa_tier_decode requires the hsa package installed in the serving environment (pip install hsa)"
            ) from exc
        self._tier_store_cls = TierStore
        self.attn = _AttnAdapter(impl)
        self.impl = impl
        self.topk = topk
        self.search_blocks = search_blocks
        self.window = window
        self.block = block
        self.layer_idx = _layer_index(impl.layer_name)
        blob = load_tier_weights(weights_path)
        if self.layer_idx not in blob:
            raise RuntimeError(f"hsa tier weights missing for layer index {self.layer_idx} in {weights_path!r}")
        w_q_lat, w_k_lat = blob[self.layer_idx]
        self.w_q_lat = w_q_lat.float()
        self.w_k_lat = w_k_lat.float()
        if self.w_q_lat.shape[0] != impl.num_heads * impl.qk_head_dim:
            raise RuntimeError(
                f"hsa tier w_q_lat shape {tuple(self.w_q_lat.shape)} does not match "
                f"{impl.num_heads} heads x qk_head_dim {impl.qk_head_dim}"
            )
        if self.w_k_lat.shape[0] != impl.kv_lora_rank + impl.qk_rope_head_dim:
            raise RuntimeError(
                f"hsa tier w_k_lat shape {tuple(self.w_k_lat.shape)} does not match "
                f"kv_lora_rank {impl.kv_lora_rank} + rope {impl.qk_rope_head_dim}"
            )
        self.stores: dict = {}
        self.last_len: dict = {}
        self.first_row_fp: dict = {}
        self._weights_device = None

    def rollback(self, key, total):
        # C4 speculative-decode rollback: drop draft-token rows that the
        # sampler rejected. Sealed pages are immutable (TierStore.truncate
        # enforces this), so the caller must roll back before the rejected
        # tokens cross a page-seal boundary (draft batches are far smaller
        # than a 2048-row page in practice).
        store = self.stores.get(key)
        if store is None:
            return
        store.truncate(total)
        self.last_len[key] = total

    def _ensure_weights(self, device):
        if self._weights_device == device:
            return
        self.w_q_lat = self.w_q_lat.to(device)
        self.w_k_lat = self.w_k_lat.to(device)
        self._weights_device = device
        logger.info("hsa tier weights for layer %s moved to %s", self.layer_idx, device)

    def _store_for(self, key):
        store = self.stores.get(key)
        if store is None:
            store = self._tier_store_cls(
                self.attn,
                self.w_k_lat,
                window=self.window,
                block=self.block,
                device=str(self._weights_device),
            )
            self.stores[key] = store
            logger.debug("hsa tier store created for layer %s key %s", self.layer_idx, key)
        return store

    def _qkv_rows(self, hidden_states):
        # Replicates the q/kv-A prolog of AscendMLAImpl._mla_preprocess for
        # the tier path: compressed kv rows are the raw kv_a output (pre-norm
        # latent + rope), queries come from q_a_layernorm + q_proj. RoPE is
        # not applied (use_mla_rope is False by construction).
        impl = self.impl
        if impl.fused_qkv_a_proj is not None:
            qkv_lora = impl.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_rows, _ = impl._split_fused_qkv_lora(qkv_lora)
            q_c = impl.q_a_layernorm(q_c)
        else:
            q_c = hidden_states
            kv_rows = impl.kv_a_proj_with_mqa(hidden_states)[0]
        q = impl.q_proj(q_c)[0].view(-1, self.attn.num_heads, self.attn.q_head_dim)
        return q, kv_rows

    def _append_checked(self, key, rows, expected_total):
        self._ensure_weights(rows.device)
        store = self._store_for(key)
        if store.total + rows.shape[0] != expected_total:
            raise RuntimeError(
                f"hsa tier store context mismatch for layer {self.layer_idx} block key {key}: "
                f"store has {store.total} rows, adding {rows.shape[0]} but sequence length is "
                f"{expected_total}; disable prefix caching and keep prefills/decodes in "
                "separate scheduler steps under enable_hsa_tier_decode"
            )
        if store.total == 0:
            # C1 cross-request guard: fingerprint the first row so a block-key
            # reuse with identical length but different content is caught on
            # the next append.
            self._fingerprint(key, store, rows[0])
        else:
            self._verify_fingerprint(key, store)
        store.append(rows)
        self.last_len[key] = expected_total

    @staticmethod
    def _row_fingerprint(row):
        f = row.float()
        return (float(f.sum()), float(f.pow(2).sum()))

    def _fingerprint(self, key, store, row):
        fp = self._row_fingerprint(row)
        prev = self.first_row_fp.get(key)
        if prev is not None and prev != fp:
            raise RuntimeError(
                f"hsa tier store content mismatch for layer {self.layer_idx} block key {key}: "
                "block key reused with different prefix content (adversarial or stale "
                "reuse); refusing to append"
            )
        self.first_row_fp[key] = fp

    def _verify_fingerprint(self, key, store):
        fp = self._row_fingerprint(store.gather_rows(torch.zeros(1, dtype=torch.long, device=store.w_k_lat.device))[0])
        if self.first_row_fp.get(key) != fp:
            raise RuntimeError(
                f"hsa tier store first-row fingerprint changed for layer {self.layer_idx} "
                f"block key {key}; store state was corrupted or key was reused"
            )

    def append_prefill(self, hidden_states, attn_metadata):
        # Pure-prefill (or chunked-prefill) step: append each prefill
        # sequence's new compressed rows. The paged cache write/read for the
        # prefill attention itself stays on the standard path.
        _, kv_rows = self._qkv_rows(hidden_states)
        qsl = attn_metadata.query_start_loc
        start = int(qsl[0])
        for j in range(attn_metadata.num_prefills):
            end = int(qsl[j + 1])
            key = int(attn_metadata.block_tables[j][0])
            expected = int(attn_metadata.seq_lens_cpu[j])
            self._append_checked(key, kv_rows[start:end], expected)
            start = end

    def decode_step(self, hidden_states, attn_metadata):
        # Pure-decode step: append each decode sequence's new compressed rows
        # (append-then-decode matches the hsa KimiTierCache semantics where
        # the current token attends to itself through the pinned window),
        # then run store.decode per sequence and return the concatenated
        # o_proj inputs [num_decode_tokens, num_heads * v_head_dim].
        q, kv_rows = self._qkv_rows(hidden_states)
        self._ensure_weights(q.device)
        qsl = attn_metadata.query_start_loc
        num_prefills = attn_metadata.num_prefills
        num_decodes = attn_metadata.num_decodes
        row = q.shape[0] - attn_metadata.num_decode_tokens
        outs = []
        for j in range(num_prefills, num_prefills + num_decodes):
            end = int(qsl[j + 1])
            key = int(attn_metadata.block_tables[j][0])
            expected = int(attn_metadata.seq_lens_cpu[j])
            self._append_checked(key, kv_rows[row:end], expected)
            store = self.stores[key]
            out = store.decode(
                q[row:end],
                self.w_q_lat,
                topk=self.topk,
                search_blocks=self.search_blocks,
            )
            outs.append(out.reshape(end - row, -1))
            row = end
        return torch.cat(outs, dim=0).to(q.dtype)
