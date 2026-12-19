"""Apply the earlier I/O path to the single-slot Linux pass-cost host and device bridge."""
from pathlib import Path
import argparse
import hashlib
from graph import model, edit


HERE = Path(__file__).resolve().parent
HEADERS = ("state68.h", "plan68.h", "early68.h")


def dispatch(src):
    src = edit(src, '#include "s35-chain.h"', '''#include "s35-chain.h"
#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
static bool e68_reuse(const struct ggml_tensor *, int, const void *, const void *);
static void e68_bind(int);
#endif''')
    src = edit(src, '                e20_preflight(io_layer,ne12,src0->data,pair?pair->next_weights:NULL,rec->down);',
               '''#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (!e68_reuse(dst,io_layer,pair?pair->next_weights:NULL,rec->down))
#endif
                    e20_preflight(io_layer,ne12,src0->data,pair?pair->next_weights:NULL,rec->down);''')
    src = edit(src, '            s35_reset(pair,dst,matrix_row_counts,matrix_rows);',
               '''            s35_reset(pair,dst,matrix_row_counts,matrix_rows);
        e68_bind(s4_page_ptr[sizeof(s4_pages)+1]);''')
    src = edit(src, 'static thread_ret_t ggml_graph_compute_thread(void * data) {',
               '''#include "early68.h"
static thread_ret_t ggml_graph_compute_thread(void * data) {''')
    src = edit(src, '    struct s47_ticket ticket47 = {0};',
               '''    struct s47_ticket ticket47 = {0};
#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const bool run68 = e68_enabled() && !params.use_ref;
#endif''')
    src = edit(src, '        int n_fused = 0;\n        if (s4_tc_shared',
               '''        int n_fused = 0;
#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (run68 && node->op==GGML_OP_GET_ROWS && node->src[1] &&
            node->src[1]->ne[0]==6 && node->src[1]->type==GGML_TYPE_I32)
            e68_issue(cgraph,node_n,&params);
#endif
        if (s4_tc_shared''')
    return edit(src, '    if (ticket47.stop)s47_join(&ticket47);',
                '''#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // The graph can abort after the route but before the consuming node.
    if (run68 && !params.ith && e68.gate) e68_drain();
#endif
    if (ticket47.stop)s47_join(&ticket47);''')


def native(src):
    src = edit(src, "struct s52_read entries[s52_limit];", "struct s52_read entries[2*s52_limit];")
    src = edit(src, "    long long begin;", "    long long begin, issued68;")
    src = edit(src, "s52_tag<s52_limit && n<=946", "s52_tag<2*s52_limit && n<=946")
    return edit(src, "    if(rc==1){atomic_fetch_add(&s52.posted,1);return true;}",
                """    if(rc==1){
        if (s52_tag>=s52_limit) item->issued68=e25_us();
        atomic_fetch_add(&s52.posted,1);
        return true;
    }""")


def finish(src):
    src = edit(src, """            int a=(int)ev.data-1;
            GGML_ASSERT(a>=0 && a<s35.count*3);
            struct s52_read *op=&s52.entries[a];""",
               """            const int id=(int)ev.data-1;
            GGML_ASSERT(id>=0 && id<2*s52_limit);
            struct s52_read *op=&s52.entries[id];""")
    src = edit(src, """            const int g=a/3,k=a%3,e=s35.groups[g].expert;
            const int key=op->key,loc=op->loc;""",
               """            const int key=op->key,loc=op->loc;
            const int early = id >= s52_limit;
            // A rejected plan drains without touching the routed task queues.
            const int abandon = glu==NULL;
            GGML_ASSERT(!abandon || early);
            int a=early ? e68_dest(&e68,id,key,e20io.epoch) : id;
            if (abandon) {
                GGML_ASSERT(e68.gate && e68.epoch==e20io.epoch && id-s52_limit<3*e68.n);
                a=id-s52_limit;
            } else GGML_ASSERT(a>=0 && a<3*s35.count);
            const int g=a/3,k=a%3,e=abandon?e68.groups[g]:s35.groups[g].expert;
            if(early) {
                ++e68_stats.completed;
                e68_stats.consumed+=!abandon;
                e68_stats.rejected+=abandon;
            }""")
    return edit(src, "            e20io.pointer[k][e]=ptr;",
                "            if(abandon)continue;\n            e20io.pointer[k][e]=ptr;")


def chain(src):
    src = edit(src, """        if(s52.enabled)s52_tag=a;
        const unsigned char *data=e20_get(e,k);
        s52_tag=-1;""",
               """        const int start=e68.gate ? (int)e68.rank[e]-1 : -1;
        const unsigned char *data;
        if (start>=0) {
            // A pending early read publishes only through s52_collect.
            GGML_ASSERT(e68.map[start]==g && e68.epoch==e20io.epoch);
            data=e68.result[3*start+k];
        } else {
            if(s52.enabled)s52_tag=a;
            data=e20_get(e,k);
            s52_tag=-1;
        }""")
    return edit(src, "    if(!p->ith && s35.pc_pair) {",
                "    if(!p->ith) e68.gate=NULL;\n    if(!p->ith && s35.pc_pair) {")


def direct(src):
    src = edit(src, '#include "s52-native.h"', '#include "state68.h"\n#include "s52-native.h"')
    return edit(src, "        s52_status();", "        e68_report();\n        s52_status();")


def install(cpu, models, device=None):
    changes = {}
    for name, func in (("ggml-cpu.c", dispatch), ("s35-chain.h", chain),
                       ("s52-native.h", native), ("s52-finish.h", finish), ("s4-direct20.h", direct)):
        path = cpu / name
        changes[path] = func(path.read_text(encoding="utf8"))
    for name in HEADERS:
        changes[cpu / name] = (HERE / name).read_text(encoding="utf8")
    path = models / "deepseek41.cpp"
    txt = path.read_text(encoding="utf8")
    if 'std::getenv("S4_CONTINUATION")' not in txt or 'S4_I17_CANDIDATES' in txt:
        raise ValueError("use the corrected graph and selector")
    changes[path] = model(txt)
    changes[models / "route68.h"] = (HERE / "route68.h").read_text(encoding="utf8")
    if device is not None:
        path = device / "experts.mu"
        txt = path.read_text(encoding="utf8")
        if "s68_cpu_only" in txt or "cpu-only68.cuh" in txt or "cache.slots" not in txt:
            raise ValueError("unexpected device source")
        changes[path] = txt.rstrip() + '\n#include "cpu-only68.cuh"\n'
        changes[device / "cpu-only68.cuh"] = (HERE / "cpu-only68.cuh").read_text(encoding="utf8")
    for path, txt in changes.items():
        if path.is_symlink():
            raise ValueError("refuse to overwrite a linked input")
    for path, txt in changes.items():
        path.write_bytes(txt.encode())
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="fresh pass-cost source tree")
    parser.add_argument("device", type=Path, nargs="?", help="optional private MUSA source directory")
    cli = parser.parse_args()
    install(cli.source/"ggml/src/ggml-cpu", cli.source/"src/models", cli.device)
