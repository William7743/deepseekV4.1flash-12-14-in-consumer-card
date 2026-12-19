"""Build a small, randomly initialized DeepSeek 4.1 architecture for state tests.

Point PYTHONPATH at gguf-py from the pinned llama.cpp checkout.
The weights have no language capability. Never use this for quality or throughput.
"""
import argparse
from pathlib import Path

import gguf
import numpy as np


def generate(path, seed=20261218, size=64, window=128, kind="state", alphabet=8, shared_tail=False,
             context_length=2048):
    if path.exists():
        raise FileExistsError(path)
    draft = kind == "draft"
    rng = np.random.default_rng(seed + (117 if draft else 0))
    dim, heads, head, rope, vocab = size, 4, 64, 32, 257
    hidden, rank, proj = size, 64, 32
    groups, experts, index_heads, index_key = 2, 8, 2, 64
    ratios = [0, 2, 2, 1]
    if shared_tail:
        # Leave a dependent layer after the last KV source. This exercises
        # graph pruning in prefill and mask construction on later layers.
        ratios.append(1)
    kv = [1, 3]
    if draft:
        ratios = [0, 0]
        kv = []
    w = gguf.GGUFWriter(path, "dflash" if draft else "deepseek41")
    w.add_name("Synthetic state test " + kind)
    if kind == "state":
        w.add_tokenizer_model("none")
    else:
        w.add_tokenizer_model("llama")
        tokens = ["<unk>", "<s>", "</s>", "<mask>", "▁"] + [
            chr(i) for i in range(33, 127)] + [f"<0x{i:02X}>" for i in range(256)]
        vocab = len(tokens)
        w.add_token_list(tokens)
        w.add_token_scores([0.] * vocab)
        w.add_token_types([2, 3, 3, 3] + [1] * 95 + [6] * 256)
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_mask_token_id(3)
        w.add_unk_token_id(0)
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
    w.add_vocab_size(vocab)
    w.add_context_length(context_length)
    w.add_block_count(len(ratios))
    w.add_embedding_length(dim)
    w.add_feed_forward_length(hidden)
    w.add_head_count(heads)
    w.add_head_count_kv(1)
    w.add_key_length(head)
    w.add_value_length(head)
    w.add_rope_dimension_count(rope)
    w.add_rope_freq_base(10000.)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_q_lora_rank(rank)
    w.add_sliding_window(window)
    w.add_expert_count(experts)
    w.add_expert_used_count(2)
    w.add_expert_shared_count(1)
    w.add_expert_feed_forward_length(hidden)
    w.add_expert_weights_scale(1.)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
    w.add_swiglu_clamp_exp([7.] * len(ratios))
    w.add_indexer_head_count(index_heads)
    w.add_indexer_key_length(index_key)
    w.add_indexer_top_k(16)
    w.add_attention_output_group_count(groups)
    w.add_attention_output_lora_rank(proj)
    w.add_attention_compress_rope_freq_base(50000.)
    w.add_hyper_connection_count(4)
    w.add_hyper_connection_sinkhorn_iterations(2)
    w.add_hyper_connection_epsilon(1e-6)
    w.add_hash_layer_count(0)
    w.add_attention_compress_ratios(ratios)
    if draft:
        w.add_target_layers([0, 1, 2])
        w.add_uint32("dflash.block_size", 5)
        w.add_bool("dflash.sample_from_anchor", True)
        w.add_bool("dflash.has_confidence_head", True)
        w.add_causal_attention(False)
        w.add_hyper_connection_single_pass(True)
    else:
        w.add_attention_kv_source_layers(kv)
        w.add_indexer_source_layers(kv)

    def tensor(key, *shape, layer=None, bias=False, constant=None):
        name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR[key]].format(bid=layer)
        name += ".bias" if bias else ".weight"
        if constant is not None:
            array = np.full(shape[::-1], constant, dtype="<f4")
        else:
            scale = 0.25 / np.sqrt(shape[0]) if len(shape) > 1 else .04
            array = rng.normal(0., scale, size=shape[::-1]).astype("<f4")
        if kind != "state" and key in ("OUTPUT", "DSPARK_MARKOV_W2"):
            # Limit the alphabet to get both matches and mismatches between
            # independently initialized models. No prompt-dependent choices.
            array[:37] = 0.
            array[37 + alphabet:] = 0.
        w.add_tensor(name, array)

    tensor("TOKEN_EMBD", dim, vocab)
    tensor("OUTPUT_NORM", dim, constant=1.)
    tensor("OUTPUT", dim, vocab)
    if draft:
        tensor("FC", 3 * dim, dim)
        tensor("ENC_OUTPUT_NORM", dim, constant=1.)
        tensor("DSPARK_MARKOV_W1", 16, vocab)
        tensor("DSPARK_MARKOV_W2", 16, vocab)
        tensor("DSPARK_CONF_PROJ", dim + 16, 1)
        tensor("DSPARK_CONF_PROJ", 1, bias=True, constant=4.)
    for i, ratio in enumerate(ratios):
        def add(name, *shape, **kwargs):
            tensor(name, *shape, layer=i, **kwargs)

        add("ATTN_NORM", dim, constant=1.)
        add("ATTN_SINKS", heads)
        add("ATTN_Q_A", dim, rank)
        add("ATTN_Q_A_NORM", rank, constant=1.)
        add("ATTN_Q_B", rank, heads * head)
        add("ATTN_KV", dim, head)
        add("ATTN_KV_NORM", head, constant=1.)
        add("ATTN_OUT_A", heads * head // groups, proj, groups)
        add("ATTN_OUT_B", groups * proj, dim)
        for part in ("ATTN", "FFN"):
            add(f"HC_{part}_FN", 4 * dim, 24)
            add(f"HC_{part}_BASE", 24)
            add(f"HC_{part}_SCALE", 3, constant=.1)
        if i in kv:
            add("ATTN_COMPRESSOR_WKV", dim, head)
            add("ATTN_COMPRESSOR_NORM", head, constant=1.)
            if ratio == 2:
                add("ATTN_COMPRESSOR_WGATE", dim, head)
            add("INDEXER_ATTN_K", head, index_key)
            add("INDEXER_K_NORM", index_key, constant=1.)
            add("INDEXER_ATTN_Q_B", rank, index_heads * index_key)
            add("INDEXER_PROJ", dim, index_heads)
        add("FFN_GATE_INP", dim, experts)
        add("FFN_EXP_PROBS_B", experts, bias=True)
        add("FFN_NORM", dim, constant=1.)
        for suffix, extra in (("EXP", (experts,)), ("SHEXP", ())):
            add("FFN_GATE_" + suffix, dim, hidden, *extra)
            add("FFN_UP_" + suffix, dim, hidden, *extra)
            add("FFN_DOWN_" + suffix, hidden, dim, *extra)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=20261218)
    cli.add_argument("--size", type=int, choices=(64, 128, 256), default=64)
    cli.add_argument("--window", type=int, default=128)
    cli.add_argument("--kind", choices=("state", "target", "draft"), default="state")
    cli.add_argument("--alphabet", type=int, choices=(2, 4, 8, 16, 32), default=8)
    cli.add_argument("--shared-tail", action="store_true")
    opt = cli.parse_args()
    generate(opt.output, opt.seed, opt.size, opt.window, opt.kind, opt.alphabet,
             opt.shared_tail)
