#pragma once
#include "plan68.h"
static struct e68_plan e68;
static struct {
    unsigned long long lookups, matched, plans, windows, submitted, completed;
    unsigned long long consumed, fallback, lead_us, rejected;
} e68_stats;

static int e68_enabled(void) {
    const char *v=getenv("E68_EARLY");
    return v && v[0]=='1' && !v[1];
}
static void e68_report(void) {
    if (!e68_stats.lookups) return;
    GGML_ASSERT(!e68.gate);
    fprintf(stderr,"E68 lookups=%llu matched=%llu plans=%llu windows=%llu submitted=%llu completed=%llu consumed=%llu fallback=%llu lead_us=%llu rejected=%llu\n",
        e68_stats.lookups, e68_stats.matched, e68_stats.plans, e68_stats.windows,
        e68_stats.submitted, e68_stats.completed, e68_stats.consumed, e68_stats.fallback,
        e68_stats.lead_us, e68_stats.rejected);
    memset(&e68_stats,0,sizeof(e68_stats));
}
