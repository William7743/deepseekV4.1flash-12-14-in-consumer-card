"""Add the opt-in submission thread comparison on a private early-io source copy."""
from pathlib import Path
import shutil
from graph import edit


def helper_header(h):
    h = edit(h, "static e68_query_t e68_query;", 'static e68_query_t e68_query;\n#include "submit69.h"')
    h = edit(h, "    if (!e68.gate) return;\n    GGML_ASSERT(e20io.epoch",
             "    if (!e68.gate) return;\n    s69_join();\n    GGML_ASSERT(e20io.epoch")
    h = edit(h, "    if (!e68.gate) return false;\n    if (e68.gate != gate",
             "    if (!e68.gate) return false;\n    s69_join();\n    if (e68.gate != gate")
    h = edit(h, "    if (!params->ith) e68_prepare(cg,j,params);",
             """    const char *helpers=getenv("E69_ASYNC");
    if (helpers && helpers[0]=='1' && !helpers[1]) {
        if (!params->ith) {
            GGML_ASSERT(!e68.gate);
            e68_prepare(cg,j,params);
            if (e68.gate) s69_start();
        }
        return;
    }
    if (!params->ith) e68_prepare(cg,j,params);""")
    return h


def install(cpu):
    cpu = Path(cpu)
    host = cpu / "early68.h"
    direct = cpu / "s4-direct20.h"
    h = helper_header(host.read_text(encoding="utf8"))
    text = edit(direct.read_text(encoding="utf8"), "        e68_report();",
                """#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        s69_shutdown();
#endif
        e68_report();""")
    text = edit(text, "static void e20_clear_ring(void){",
                """#if defined(__linux__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
static void s69_shutdown(void);
#endif
static void e20_clear_ring(void){""")
    if any(p.is_symlink() for p in (host, direct, cpu / "submit69.h")):
        raise ValueError("use unlinked files in a private directory")
    shutil.copyfile(Path(__file__).with_name("submit69.h"), cpu / "submit69.h")
    host.write_bytes(h.encode())
    direct.write_bytes(text.encode())


if __name__ == "__main__":
    import sys
    install(sys.argv[1])
