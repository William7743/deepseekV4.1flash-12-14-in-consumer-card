// Capture a graph before enabling profiling, then launch it five times.
#include <musa_runtime.h>
#include <cstdio>
extern "C" int mt_begin(const char *);
extern "C" void mt_end();
#define CHECK(expr) do { if ((expr) != musaSuccess) return __LINE__; } while (0)
__global__ void increment(int *a) { ++a[threadIdx.x + blockIdx.x * 32]; }

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int *a, result[4096] = {};
    musaStream_t stream;
    musaGraph_t graph;
    musaGraphExec_t instance;
    CHECK(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking));
    CHECK(musaMalloc(&a, sizeof(result)));
    CHECK(musaMemset(a, 0, sizeof(result)));
    CHECK(musaDeviceSynchronize());
    CHECK(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 2; ++i) increment<<<128,32,0,stream>>>(a);
    CHECK(musaStreamEndCapture(stream, &graph));
    CHECK(musaGraphInstantiate(&instance, graph, 0));
    CHECK(musaGraphDestroy(graph));
    if (mt_begin(argv[1])) return 2;
    for (int i = 0; i < 5; ++i) CHECK(musaGraphLaunch(instance, stream));
    CHECK(musaStreamSynchronize(stream));
    mt_end();
    CHECK(musaMemcpy(result, a, sizeof(result), musaMemcpyDeviceToHost));
    CHECK(musaGraphExecDestroy(instance));
    CHECK(musaFree(a));
    CHECK(musaStreamDestroy(stream));
    for (int i : result) if (i != 10) return 3;
    puts("Verified 4096 outputs, five replays of two kernels");
}
