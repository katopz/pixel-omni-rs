// metal_gemm.m — PIXEL_GEMM=metal arm: one MPSMatrixMultiplication per GEMM,
// row-major f32, shared-storage buffers, commit + wait per call.
//
// A RECORD arm, not a fast path: every call pays one command-buffer
// round-trip (~0.2 ms class on Apple GPUs), so the Rust side only routes
// GEMMs with >= 2^20 MACs here and keeps the small attention tiles native.
// Built only under `--features metal` (build.rs); the default crate stays
// zero-dependency.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <string.h>

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static dispatch_once_t g_once;

static int pxm_ready(void) {
    dispatch_once(&g_once, ^{
        g_dev = MTLCreateSystemDefaultDevice();
        if (g_dev && MPSSupportsMTLDevice(g_dev)) g_queue = [g_dev newCommandQueue];
    });
    return g_queue != nil;
}

// Copies `rows` rows of `cols` floats (stride `ld`) into a packed
// shared buffer [rows][cols].
static id<MTLBuffer> pxm_pack(const float *src, int rows, int cols, int ld) {
    id<MTLBuffer> buf = [g_dev newBufferWithLength:(NSUInteger)rows * cols * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    float *dst = (float *)buf.contents;
    if (ld == cols) {
        memcpy(dst, src, (size_t)rows * cols * sizeof(float));
    } else {
        for (int r = 0; r < rows; r++) memcpy(dst + (size_t)r * cols, src + (size_t)r * ld, (size_t)cols * sizeof(float));
    }
    return buf;
}

static MPSMatrix *pxm_matrix(id<MTLBuffer> buf, int rows, int cols) {
    MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  rowBytes:(NSUInteger)cols * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buf descriptor:d];
}

// C[m,n] = op(A)·op(B), overwriting C (row-major, ldc = n). op(A) is [m,k]
// (stored [k,m] when ta), op(B) is [k,n] (stored [n,k] when tb).
// Returns 1 on success, 0 when no Metal device / MPS is available.
__attribute__((visibility("default")))
int pxm_sgemm(int ta, int tb, int m, int n, int k,
              const float *a, int lda, const float *b, int ldb, float *c) {
    if (!pxm_ready()) return 0;
    @autoreleasepool {
        int ar = ta ? k : m, ac = ta ? m : k;
        int br = tb ? n : k, bc = tb ? k : n;
        id<MTLBuffer> ba = pxm_pack(a, ar, ac, lda);
        id<MTLBuffer> bb = pxm_pack(b, br, bc, ldb);
        id<MTLBuffer> bo = [g_dev newBufferWithLength:(NSUInteger)m * n * sizeof(float)
                                              options:MTLResourceStorageModeShared];
        MPSMatrixMultiplication *mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:g_dev
                                              transposeLeft:ta != 0
                                             transposeRight:tb != 0
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k
                                                      alpha:1.0
                                                       beta:0.0];
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        [mm encodeToCommandBuffer:cb
                       leftMatrix:pxm_matrix(ba, ar, ac)
                      rightMatrix:pxm_matrix(bb, br, bc)
                     resultMatrix:pxm_matrix(bo, m, n)];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return 0;
        memcpy(c, bo.contents, (size_t)m * n * sizeof(float));
    }
    return 1;
}
