"""Opt-in reordering for one sequence, with graph reuse guarded at the position boundary."""
from pathlib import Path


def edit(text, before, after):
    if text.count(before) != 1:
        raise ValueError("unexpected source for " + before[:64])
    return text.replace(before, after)


def model(text):
    text = edit(text, 'class llm_graph_input_dsv41 : public llm_graph_input_i {',
                '#include "route68.h"\nclass llm_graph_input_dsv41 : public llm_graph_input_i {')
    text = edit(text, "    bool cand_csa = false;",
                "    bool cand_csa = false;\n    bool early68 = false;")
    text = edit(text, "    bool res = true;\n    for (auto * t : engram_ids)",
                "    bool res = early68 == s68_short_graph(params.ubatch);\n    for (auto * t : engram_ids)")
    text = edit(text, "    auto * inp41_ptr = inp41.get();",
                "    auto * inp41_ptr = inp41.get();\n    inp41_ptr->early68 = s68_short_graph(ubatch);")
    text = edit(text, "        ggml_build_forward_expand(gf, ffn_mix.post);",
                "        const int first68 = ggml_graph_n_nodes(gf);\n"
                "        ggml_build_forward_expand(gf, ffn_mix.post);")
    text = edit(text, "        ggml_build_forward_expand(gf, ffn_mix.comb);",
                "        ggml_build_forward_expand(gf, ffn_mix.comb);\n"
                "        const int mid68 = ggml_graph_n_nodes(gf);")
    return edit(text, '        cb(moe_out, "ffn_moe_out", il);',
                '        cb(moe_out, "ffn_moe_out", il);\n'
                '        s68_order(gf, first68, mid68, inp41_ptr->early68, il, (int) n_tokens,\n'
                '                  layer.hc_ffn_fn, layer.ffn_gate_exps);')


def install(src):
    src = Path(src)
    f = src / "src/models/deepseek41.cpp"
    new = model(f.read_text(encoding="utf8"))
    header = f.with_name("route68.h")
    if header.exists():
        raise ValueError("use a fresh source directory")
    header.write_bytes(Path(__file__).with_name(header.name).read_bytes())
    f.write_bytes(new.encode())


if __name__ == "__main__":
    import sys
    install(sys.argv[1])
