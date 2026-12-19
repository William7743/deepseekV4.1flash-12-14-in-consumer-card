"""Build-time source edits for the pinned, verified early-io tree. No model access."""
import argparse
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected source at " + old[:75])
    return text.replace(old,new)


def experts(s):
    s = change(s,'extern "C" void e20_index_bytes(', '#include "device70.cuh"\nextern "C" void e20_index_bytes(')
    s = change(s,'    if (s32.rows){','    c70_report();\n    if (s32.rows){')
    s = change(s,'    float *out=copy_out?cache.device_y:cache.dout;',
               '''    const bool local70=c70_begin(layer,t,join);
    float *out=(copy_out || local70)?cache.device_y:cache.dout;''')
    s = change(s,'    if (cache.n)\n        CK(musaStreamSynchronize(cache.st));',
               '    c70_restore();\n    if (cache.n)\n        CK(musaStreamSynchronize(cache.st));')
    return s


def shared(s):
    s = change(s, '#pragma once', '#pragma once\n#include "host70.h"')
    s = change(s, '    ggml_compute_forward_glu(&local,&q);',
               '''    const int short70=e20io.is_short && e20io.is_short();
    c70_activate(&local,&q,t*2304, short70);
    if(c70.vector && short70 && c70_supported(&q)) c70.vec_shared+=(unsigned)t*2304;''')
    return change(s,'    s4_hybrid()->rows(s31.down->src[0]->data,s31.quant,s31.result,72,5120,5120,1,t,5120*4,5120*4*t,0);',
                  '''    if (c70.dense && short70 && c70.pending==-1) {
        c70.issue(s31.down->src[0]->data,s31.quant,t);
        c70.pending=t;
    } else {
        s4_hybrid()->rows(s31.down->src[0]->data,s31.quant,s31.result,72,5120,5120,1,t,5120*4,5120*4*t,0);
    }''')


def chain(s):
    s = change(s,'    int pc_pair, pc_check, pc_host;', '''    int pc_pair, pc_check, pc_host;
    int use70, on70, chunks70;''')
    s = change(s,'    s35.cpu_rows+=total; s35.gpu_rows+=cols-total;', '''    c70_setup();
    s35.use70 = 0;
    s35.on70 = e20io.is_short && e20io.is_short();
    s35.chunks70 = (s35.on70 && n>=4 && c70_on("S70_WIDE_TILES")) ? 16 : 32;
    if(s35.on70 && c70.enabled && s35.pack && c70_supported(pair->glu) && !e68.gate) {
        int check = c70.check || getenv("E35_VERIFY");
        s35.use70=c70.route(e20io.layer,pair->down->src[0]->data,s35.ids,cols/6,
                         gate->data,pair->up->data,check?s35.gpu_quant[0]:NULL);
        if(s35.use70) {
            GGML_ASSERT(s35.use70==cols-total);
            s35.assist=0;
            s35.pending=1;
        }
    }
    s35.cpu_rows+=total; s35.gpu_rows+=cols-total;''')
    s = change(s, '    ggml_compute_forward_glu(&p,&q);',
               '    c70_activate(&p,&q,2304,s35.on70);')
    s = change(s,'''    if (!p->ith){
        if(s31.glu && !s35.defer)s31_execute(p);
        s35_launch_gpu(p,pair);
        if(s31.glu && s35.defer==1)s31_execute(p);
    }''', '''    if (!p->ith){
        GGML_ASSERT(!c70.pending);
        c70.pending=-1;
        if(s31.glu && !s35.defer)s31_execute(p);
        if (!s35.use70) s35_launch_gpu(p,pair);
        else {
            c70.values+=(unsigned long long)s35.use70*2304;
            if (c70.check || getenv("E35_VERIFY")) {
                _Alignas(64) unsigned char reference[292*9];
                for (int j=0;j<6*gate->ne[2];j++) if (s35.ids[j]>=0) {
                    s35_quant_row(p,pair->glu,j,reference);
                    if(memcmp(reference,s35.gpu_quant[j],sizeof(reference)))
                        GGML_ABORT("C70 packed activation mismatch");
                    c70.checked+=sizeof(reference);
                }
            }
        }
        if(s31.glu && s35.defer==1)s31_execute(p);
        if(c70.pending==-1)c70.pending=0;
    }''')
    s = change(s, '        if(!s35.valid)++s35.fallback;', '''        if(c70.pending) {
            c70.join(s31.result,c70.pending);
            c70.pending=0;
        }
        if(!s35.valid)++s35.fallback;
        if (s35.on70) {
            c70.tasks+=(unsigned long long)3*s35.count*s35.chunks70;
            if (++c70.calls==1 || c70.calls%250==0)
                fprintf(stderr,"C72 calls=%llu tasks=%llu gpu_values=%llu packed_bytes=%llu shared_values=%llu tiles=%d\\n",
                    c70.calls,c70.tasks,c70.values,c70.checked,c70.vec_shared,s35.chunks70);
        }''')
    s = s.replace("s35_chunks","s35.chunks70").replace("enum { s35.chunks70=32, s35_max=36 };",
                                                         "enum { s35_max=36 };")
    s = change(s,'float buf[6][160];','float buf[6][320];')
    s = change(s,'step<=160 && b->count','step<=320 && b->count')
    return s


def patch(directory, changes, headers):
    written = {}
    for name,func in changes.items():
        f=directory/name
        if f.is_symlink():
            raise ValueError("linked source")
        written[name]=func(f.read_text(encoding="utf8")).encode()
    for name in headers:
        if (directory/name).exists() or (directory/name).is_symlink():
            raise FileExistsError(name)
        written[name]=(HERE/name).read_bytes().replace(b"\r\n",b"\n")
    for name, data in written.items():
        (directory/name).write_bytes(data)
        print(name,hashlib.sha256(data).hexdigest())


def install_cpu(directory):
    patch(directory,{"s31-shared.h":shared,"s35-chain.h":chain},["host70.h","vector70.h"])


def install_device(directory):
    def rows(s):
        if "dense70.cuh" in s or "s47_ab_begin" not in s:
            raise ValueError("expected unmodified early-io device build")
        return s.rstrip()+'\n#include "dense70.cuh"\n'
    patch(directory,{"experts.mu":experts,"rows.mu":rows},
          ["device70.cuh","pack70.cuh","gate70.cuh","dense70.cuh"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target",choices=["cpu","device"])
    parser.add_argument("directory",type=Path)
    cfg=parser.parse_args()
    (install_cpu if cfg.target=="cpu" else install_device)(cfg.directory)
