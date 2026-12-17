#include <time.h>
#include <sys/resource.h>
#include <stdint.h>
#include <stdio.h>
struct e20_rec {
    uint64_t start,ns;
    int32_t op,ne[3],k,rows,experts,fused,type,index;
    char name[56];
};
static int64_t e20_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}
static _Thread_local struct e20_rec *e20_buf;
static _Thread_local int e20_cap;
static _Thread_local int e20_count;
static _Thread_local FILE *e20_f;
static _Thread_local uint64_t e20_t0;
static _Thread_local struct rusage e20_before;
static _Thread_local uint64_t e20_nr;
static _Thread_local int e20_case;
static int e20_start(int n) {
    const char *dir=getenv("E20_PERF");if (!dir||!*dir)return 0;
    char name[1024];int id=0;
    snprintf(name,sizeof(name),"%s/trace",dir);
    FILE *f=fopen(name,"r");
    if(!f)return 0;
    if (fscanf(f,"%d",&id)!=1)id=0;
    fclose(f);
    if(id<1)return 0;
    if(!e20_f) {
        snprintf(name,sizeof(name),"%s/nodes.bin",dir);
        e20_f=fopen(name,"ab");GGML_ASSERT(e20_f);
    }
    if(n>e20_cap){e20_cap=n+1024;e20_buf=realloc(e20_buf,sizeof(*e20_buf)*e20_cap);GGML_ASSERT(e20_buf);}
    e20_case=id;e20_count=0;
    getrusage(RUSAGE_SELF,&e20_before);e20_t0=e20_now();
    return 1;
}
static void e20_event(int idx,int fused,const struct ggml_tensor *node,int64_t start){
    struct e20_rec *r=&e20_buf[e20_count++];
    r->start=start;r->ns=e20_now()-start;
    r->index=idx;r->op=node->op;r->fused=fused;
    for(int i=0;i<3;i++)r->ne[i]=node->ne[i];
    const bool mat=node->op==GGML_OP_MUL_MAT||node->op==GGML_OP_MUL_MAT_ID||node->op==GGML_OP_GET_ROWS;
    const struct ggml_tensor *w=node->src[0];
    r->k=w?w->ne[0]:0;r->rows=w?w->ne[1]:0;r->experts=w?w->ne[2]:0;r->type=w?(int)w->type:-1;
    const char *label=(mat&&w&&*w->name)?w->name:ggml_op_name(node->op);
    size_t b=strnlen(label,sizeof(r->name)-1);
    memcpy(r->name,label,b);memset(r->name+b,0,sizeof(r->name)-b);
}
static void e20_stop(void){
    struct rusage end;
    getrusage(RUSAGE_SELF,&end);
    uint64_t header[9]={0xAFE20AFEu,e20_case,++e20_nr,e20_t0,e20_now(),e20_count,sizeof(struct e20_rec),
                        end.ru_minflt-e20_before.ru_minflt,end.ru_majflt-e20_before.ru_majflt};
    fwrite(header,sizeof(header),1,e20_f);
    fwrite(e20_buf,sizeof(struct e20_rec),e20_count,e20_f);
    fflush(e20_f);
}
