# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_ascend.attention.hsa_tier_decode import (
    HsaTierDecodeManager,
    _layer_index,
    load_tier_weights,
)

H = 4
KV_LORA = 16
ROPE = 4
NOPE = 8
V_HEAD = 8
D_LATENT = 12


class TinyMLA(nn.Module):
    def __init__(self):
        super().__init__()
        self.kv_lora_rank = KV_LORA
        self.qk_rope_head_dim = ROPE
        self.qk_nope_head_dim = NOPE
        self.v_head_dim = V_HEAD
        self.num_heads = H
        self.qk_head_dim = NOPE + ROPE
        self.use_mla_rope = False
        self.fused_qkv_a_proj = None
        self.layer_name = "model.layers.3.self_attn"
        self.kv_a_layernorm = nn.RMSNorm(KV_LORA)
        self.kv_b_proj = nn.Linear(KV_LORA, H * (NOPE + V_HEAD), bias=False)


def _make_impl(device="cpu"):
    impl = TinyMLA().to(device)
    torch.manual_seed(7)
    w_k_lat = torch.randn(KV_LORA + ROPE, D_LATENT) * 0.2
    w_q_lat = torch.randn(H * (NOPE + ROPE), D_LATENT) * 0.05
    impl.use_mla_rope = False
    return impl, w_q_lat, w_k_lat


def _make_metadata(block_keys, seq_lens, query_lens, num_prefills=0):
    num_seqs = len(seq_lens)
    decode_tokens = sum(query_lens[num_prefills:])
    qsl = [0]
    for n in query_lens:
        qsl.append(qsl[-1] + n)
    return SimpleNamespace(
        num_prefills=num_prefills,
        num_decodes=num_seqs - num_prefills,
        num_decode_tokens=decode_tokens,
        query_start_loc=torch.tensor(qsl),
        seq_lens_cpu=torch.tensor(seq_lens),
        block_tables=torch.tensor([[k] for k in block_keys], dtype=torch.long),
    )


def _manager(impl, w_q_lat, w_k_lat, tmp_path, topk=64):
    path = tmp_path / "tier_weights.pt"
    torch.save({3: (w_q_lat, w_k_lat)}, path)
    return HsaTierDecodeManager(impl, topk=topk, window=8, block=16, weights_path=str(path))


def test_layer_index_from_name():
    assert _layer_index("model.layers.17.self_attn") == 17
    assert _layer_index("model.layers.3.self_attn") == 3
    with pytest.raises(RuntimeError, match="layer index"):
        _layer_index("model.layers.self_attn")


def test_rope_rejected(tmp_path):
    impl, w_q_lat, w_k_lat = _make_impl()
    impl.use_mla_rope = True
    path = tmp_path / "tier_weights.pt"
    torch.save({3: (w_q_lat, w_k_lat)}, path)
    with pytest.raises(RuntimeError, match="use_mla_rope"):
        HsaTierDecodeManager(impl, weights_path=str(path))


def test_missing_weights_rejected(tmp_path):
    impl, _, _ = _make_impl()
    with pytest.raises(FileNotFoundError):
        HsaTierDecodeManager(impl, weights_path=str(tmp_path / "absent.pt"))
    other_layer = tmp_path / "other_layer.pt"
    torch.save({9: (torch.randn(4, 12), torch.randn(4, 12))}, other_layer)
    with pytest.raises(RuntimeError, match="missing for layer index"):
        HsaTierDecodeManager(impl, weights_path=str(other_layer))
    with pytest.raises(FileNotFoundError):
        load_tier_weights(str(tmp_path / "absent.pt"))


def test_decode_step_matches_dense_reference(tmp_path):
    impl, w_q_lat, w_k_lat = _make_impl()
    # Emulate the non-fused prolog branch (kv_a_proj_with_mqa) with fixed
    # projections so the test drives the same _qkv_rows path as serving.
    torch.manual_seed(11)
    kv_a = nn.Linear(6, KV_LORA + ROPE, bias=False)
    q_proj = nn.Linear(6, H * (NOPE + ROPE), bias=False)
    impl.kv_a_proj_with_mqa = lambda x: (kv_a(x),)
    impl.q_proj = lambda x: (q_proj(x),)
    mgr = _manager(impl, w_q_lat, w_k_lat, tmp_path, topk=64)
    # Fill one sequence with 20 tokens via a prefill append, then decode 3
    # steps; compare each decode output against a dense reference computed
    # from the exact appended rows (top-k 64 >= total rows, so the pick is
    # every row and the result must match the dense control bit-for-bit up
    # to float order).
    hidden = torch.randn(20, 6)
    mgr.append_prefill(
        hidden,
        SimpleNamespace(
            num_prefills=1,
            num_decodes=0,
            num_decode_tokens=0,
            query_start_loc=torch.tensor([0, 20]),
            seq_lens_cpu=torch.tensor([20]),
            block_tables=torch.tensor([[101]]),
        ),
    )
    store = mgr.stores[101]
    assert store.total == 20
    _, kv_expect = mgr._qkv_rows(hidden)
    assert torch.equal(store.rows_tensor(), kv_expect)
    from hsa.decode.tier_store import expand_rows

    for step in range(3):
        md = _make_metadata([101], [21 + step], [1])
        hidden = torch.randn(1, 6)
        q_expect, _ = mgr._qkv_rows(hidden)
        outs = mgr.decode_step(hidden, md)
        assert store.total == 21 + step
        assert outs.shape == (1, H * V_HEAD)
        # Dense reference over all rows using the same expansion path.
        picked = torch.arange(store.total)
        k, v = expand_rows(store, picked)
        scores = torch.einsum("hd,nhd->hn", q_expect[0].float(), k.float()) * (NOPE + ROPE) ** -0.5
        ref = torch.einsum("hn,nhv->hv", torch.softmax(scores, dim=-1), v.float())
        assert torch.allclose(outs[0], ref.reshape(-1), atol=1e-5), step


def test_context_mismatch_raises(tmp_path):
    impl, w_q_lat, w_k_lat = _make_impl()
    mgr = _manager(impl, w_q_lat, w_k_lat, tmp_path)
    mgr._ensure_weights(torch.device("cpu"))
    rows = torch.randn(5, KV_LORA + ROPE) * 0.1
    mgr._append_checked(77, rows, 5)
    # Block-table reuse: same key reappears with a shorter sequence.
    with pytest.raises(RuntimeError, match="context mismatch"):
        mgr._append_checked(77, rows[:2], 2)


def test_decode_isolation_across_sequences(tmp_path):
    impl, w_q_lat, w_k_lat = _make_impl()
    mgr = _manager(impl, w_q_lat, w_k_lat, tmp_path, topk=4)
    torch.manual_seed(13)
    # Two sequences with distinct needle rows; the steered query for seq A
    # must recall the A needle, not the B needle.
    stream_a = torch.randn(16, KV_LORA + ROPE) * 0.1
    stream_b = torch.randn(16, KV_LORA + ROPE) * 0.1
    needle = torch.randn(KV_LORA + ROPE) * 0.1
    stream_a[2:3] = needle
    mgr._ensure_weights(stream_a.device)
    for key, stream in ((201, stream_a), (202, stream_b)):
        mgr._append_checked(key, stream, 16)
    keys = needle.unsqueeze(0).float() @ w_k_lat.float()
    zq = keys / keys.norm(dim=-1, keepdim=True)
    q_needle = (zq @ torch.linalg.pinv(w_q_lat.float())).reshape(1, H, NOPE + ROPE)
    store_a = mgr.stores[201]
    store_b = mgr.stores[202]
    out_a = store_a.decode(q_needle[0], mgr.w_q_lat, topk=4)[0, 0]
    picked_a = store_a.topk_search(q_needle[0], mgr.w_q_lat, topk=4)[0]
    assert 2 in picked_a.tolist()
    assert torch.any(out_a != store_b.decode(q_needle[0], mgr.w_q_lat, topk=4)[0, 0])
    # Sequence isolation: B's store never saw the needle.
    assert not torch.any(torch.all(store_b.rows_tensor() == needle, dim=-1)), "needle leaked into sequence B"
    assert picked_a.shape[0] <= 4 + store_a.window


def test_adversarial_same_length_reuse_rejected(tmp_path):
    # C1: alternating prefixes with identical lengths but different content
    # must be caught by the first-row fingerprint, not just the length check.
    impl, w_q_lat, w_k_lat = _make_impl()
    mgr = _manager(impl, w_q_lat, w_k_lat, tmp_path)
    mgr._ensure_weights(torch.device("cpu"))
    rows_a = torch.randn(6, KV_LORA + ROPE) * 0.1
    mgr._append_checked(501, rows_a, 6)
    mgr._append_checked(501, torch.randn(1, KV_LORA + ROPE) * 0.1, 7)
    # "New request" reuses block key 501 with a fresh store of the same
    # length but different content: the fingerprint must fire.
    mgr.stores[501] = type(mgr.stores[501])(mgr.attn, mgr.w_k_lat, window=8, block=16, device="cpu")
    with pytest.raises(RuntimeError, match="content mismatch"):
        mgr._append_checked(501, torch.randn(6, KV_LORA + ROPE) * 0.1, 6)


def test_rollback_drops_rejected_draft_rows(tmp_path):
    # C4: spec-decode rollback trims the store back to the accepted length
    # and subsequent appends continue from there.
    impl, w_q_lat, w_k_lat = _make_impl()
    mgr = _manager(impl, w_q_lat, w_k_lat, tmp_path)
    mgr._ensure_weights(torch.device("cpu"))
    rows = torch.randn(10, KV_LORA + ROPE) * 0.1
    mgr._append_checked(601, rows, 10)
    draft = torch.randn(3, KV_LORA + ROPE) * 0.1
    mgr._append_checked(601, draft, 13)
    mgr.rollback(601, 11)
    store = mgr.stores[601]
    assert store.total == 11
    assert mgr.last_len[601] == 11
    assert torch.equal(store.rows_tensor(), torch.cat([rows[:10], draft[:1]]))
    mgr._append_checked(601, torch.randn(1, KV_LORA + ROPE) * 0.1, 12)
    assert store.total == 12
