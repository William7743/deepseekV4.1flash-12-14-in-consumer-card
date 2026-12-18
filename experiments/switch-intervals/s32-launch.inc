struct S32State {
    int physical[72];
    bool apply = false;
    bool check = false;
    unsigned long long rows=0, pairs=0, compared=0;
} s32;
static bool s32_launch(int d,int nr,int t,int count,float *out) {
    const int mode=option("E32_PAIR",0);
    if(mode<1 || mode>3 || t<2 || t>6 || count<2 || count>72 || cache.group_count ||
       cache.shadow || !cache.active || cache.pages.count || out!=cache.dout)return false;
    s4q::Duos32 groups={};
    Batch single={};
    int np=0,ns=0;
    bool used[72]={};
    // Keep logical output order and the existing gate/up split. Only the
    // locations of the physical scratch rows change.
    for (int i=0;i<count;i++) {
        if(used[i]) continue;
        const auto u=cache.routes[i];
        int j=i+1;
        while(j<count && (used[j] || cache.routes[j].slot!=u.slot))++j;
        if(j<count) {
            used[j]=true;
            groups.jobs[np++]={u.slot,u.x,cache.routes[j].x,i,j};
        } else {
            single.r[ns]=u;
            s32.physical[i]=ns++;
        }
    }
    if(np<std::max(1,option("E32_MIN",2)))return false;
    if(np*2+ns!=count)std::abort();
    for(int i=0;i<np;i++){
        auto &v=groups.jobs[i];
        s32.physical[v.y0]=ns+2*i; s32.physical[v.y1]=ns+2*i+1;
        v.y0=2*i;v.y1=2*i+1;
    }
    const bool mix=option("E32_MIX",0)!=0 && mode==1;
    if(mix){
        if(d==5120)s4q::mixed32<20,128><<<dim3(nr/64,ns+np),128,0,cache.st>>>(cache.weights,cache.dx,out,single,groups,ns);
        else s4q::mixed32<9,128><<<dim3(nr/64,ns+np),128,0,cache.st>>>(cache.weights,cache.dx,out,single,groups,ns);
    }
    if(!mix && ns){
        if(d==5120)s4q::tensor16<20,128><<<dim3(nr/64,ns),128,0,cache.st>>>(cache.weights,cache.dx,out,single);
        else s4q::tensor16<9,128><<<dim3(nr/64,ns),128,0,cache.st>>>(cache.weights,cache.dx,out,single);
    }
    float *p=out+nr*ns;
#define S32_GO(N,W) s4q::twin32<N,W,1><<<dim3(nr/(W/2),np),W,0,cache.st>>>(cache.weights,cache.dx,p,groups)
    if(mix){}else if(mode==1){
        if(d==5120){S32_GO(20,128);}else{S32_GO(9,128);}
    }else if(mode==2){
        if(d==5120){S32_GO(20,64);}else{S32_GO(9,64);}
    }else{
        if(d==5120){S32_GO(20,256);}else{S32_GO(9,256);}
    }
#undef S32_GO
    s32.apply=true;
    s32.check=getenv("E32_VERIFY")!=nullptr;
    if (s32.check) {
        Batch b={};
        std::copy_n(cache.routes,count,b.r);
        p=out+72*nr;
        if(d==5120)s4q::tensor16<20,128><<<dim3(nr/64,count),128,0,cache.st>>>(cache.weights,cache.dx,p,b);
        else s4q::tensor16<9,128><<<dim3(nr/64,count),128,0,cache.st>>>(cache.weights,cache.dx,p,b);
    }
    s32.rows+=count;
    s32.pairs+=np;
    return true;
}
