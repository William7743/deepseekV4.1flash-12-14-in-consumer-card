// The layer leader resets this queue before the existing dispatch barrier.
// Completion order can change work ownership, never FP summation order.
#include <stdatomic.h>
struct e20_waitlist {
    _Alignas(64) atomic_int io;
    _Alignas(64) atomic_int count;
    _Alignas(64) atomic_int ticket;
    _Alignas(64) atomic_int slots[72];
};
static struct e20_waitlist e20list;
static inline void e20_clear_wait(void) {
    atomic_store_explicit(&e20list.io,0,memory_order_relaxed);
    atomic_store_explicit(&e20list.count,0,memory_order_relaxed);
    atomic_store_explicit(&e20list.ticket,0,memory_order_relaxed);
    for(int i=0;i<72;i++)atomic_store_explicit(&e20list.slots[i],0,memory_order_relaxed);
}
static inline void e20_read_ready(const int *experts,int n) {
    for(;;){
        int job=atomic_fetch_add_explicit(&e20list.io,1,memory_order_relaxed);
        if(job>=n*3)return;
        int k=job%3, i=job/3,e=experts[i];
        e20io.pointer[k][e]=e20_get(e,k);
        if(k!=2) {
            int queue=atomic_fetch_add_explicit(&e20list.count,1,memory_order_relaxed);
            atomic_store_explicit(&e20list.slots[queue],k*n+i+1,memory_order_release);
        }
    }
}
static inline int e20_task_id(int index){
    int j;
    while(!(j=atomic_load_explicit(&e20list.slots[index],memory_order_acquire)))_mm_pause();
    return j-1;
}
