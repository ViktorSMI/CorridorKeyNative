#pragma nv_diag_suppress 550

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int kBM = 128;
constexpr int kBN = 64;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32; // 256 threads; each warp handles 16 Q rows -> 0 spills, 2 CTAs/SM

__device__ __forceinline__ uint32_t cvtaShared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cpAsync16(void* smemDst, const void* gmemSrc) {
    const uint32_t addr = cvtaShared(smemDst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(gmemSrc) : "memory");
}

__device__ __forceinline__ void cpAsyncCommit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cpAsyncWaitAll() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ float fastExp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void ldmatrixX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smemPtr) {
    const uint32_t addr = cvtaShared(smemPtr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrixX4Trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smemPtr) {
    const uint32_t addr = cvtaShared(smemPtr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// 2x-throughput FP16 Tensor Core MMA on Ampere (sm_80), Ada (sm_89), and Blackwell (sm_120).
__device__ __forceinline__ void mmaF16M16N8K16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t packF16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t out;
    memcpy(&out, &h, 4);
    return out;
}

__device__ __forceinline__ uint32_t packBf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, 4);
    return out;
}

__device__ __forceinline__ float2 unpackF16x2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, 4);
    return __half22float2(h);
}

template <int D>
__device__ __forceinline__ void loadTileAsyncF16(
    __half* smem, const __half* gmemBase, int rowStart, int N, int tid) {
    constexpr int D_PAD = D + 8;
    constexpr int kChunksPerRow = D / 8; // 8, 10, or 12 chunks of 16 bytes (8 halfs each)
    constexpr int kTotalChunks = kBN * kChunksPerRow;
    #pragma unroll
    for (int idx = tid; idx < kTotalChunks; idx += kThreads) {
        const int r = idx / kChunksPerRow;
        const int c8 = (idx % kChunksPerRow) * 8;
        const int gr = rowStart + r;
        __half* dst = smem + r * D_PAD + c8;
        if (gr < N) cpAsync16(dst, gmemBase + static_cast<size_t>(gr) * D + c8);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
}

template <int D, bool Masked>
__device__ __forceinline__ void flashAttnImpl(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const int32_t* __restrict__ regions,
    const int32_t* __restrict__ spans,
    __nv_bfloat16* __restrict__ O,
    uint32_t N,
    uint32_t heads,
    uint32_t maskRows) {
    constexpr int D_PAD = D + 8; // 72, 88, 104 halfs -> zero shared memory bank conflicts for ldmatrix
    constexpr int kD16 = D / 16; // 4, 5, or 6
    constexpr int kD8 = D / 8;   // 8, 10, or 12
    constexpr int kSmemElems = kBN * D_PAD;

    extern __shared__ __half smem[];
    __half* smemK = smem;
    __half* smemV = smem + kSmemElems;

    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;      // 0..7
    const int laneInGroup = lane & 3; // 0..3

    const int qBlockStart = static_cast<int>(blockIdx.x) * kBM;
    const int bh = static_cast<int>(blockIdx.y);
    const size_t headOffset = static_cast<size_t>(bh) * static_cast<size_t>(N) * D;

    const __half* qHead = Q + headOffset;
    const __half* kHead = K + headOffset;
    const __half* vHead = V + headOffset;
    __nv_bfloat16* oHead = O + headOffset;

    const int warpQStart = qBlockStart + warpId * 16;
    const int row0 = warpQStart + group;
    const int row1 = warpQStart + group + 8;

    // Load pre-scaled FP16 Q[128, D] via smem into warp registers (qReg).
    {
        constexpr int kChunksPerRow = D / 8;
        constexpr int kQChunks = kBM * kChunksPerRow;
        #pragma unroll
        for (int idx = tid; idx < kQChunks; idx += kThreads) {
            const int r = idx / kChunksPerRow;
            const int c8 = (idx % kChunksPerRow) * 8;
            const int gr = qBlockStart + r;
            __half* dst = smem + r * D_PAD + c8;
            if (gr < static_cast<int>(N)) cpAsync16(dst, qHead + static_cast<size_t>(gr) * D + c8);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
        cpAsyncCommit();
        cpAsyncWaitAll();
        __syncthreads();
    }

    uint32_t qReg[kD16][4];
    {
        const int qr = warpId * 16 + (lane & 15);
        const int qc8 = (lane >> 4) * 8;
        #pragma unroll
        for (int dk = 0; dk < kD16; ++dk) {
            ldmatrixX4(qReg[dk][0], qReg[dk][1], qReg[dk][2], qReg[dk][3],
                       smem + qr * D_PAD + dk * 16 + qc8);
        }
    }
    __syncthreads();

    const int numTiles = (static_cast<int>(N) + kBN - 1) / kBN;

    // Region-mask metadata (compiled out completely when Masked == false).
    struct MaskState {
        int32_t qReg0 = -1, qReg1 = -1;
        int32_t ctaQMin = 0x7fffffff, ctaQMax = -1;
        int32_t ctaHasPad = 0;
        const int32_t* winRegions = nullptr;
        const int32_t* winSpans = nullptr;
        int32_t* smemKReg = nullptr;
    } ms;
    if constexpr (Masked) {
        ms.smemKReg = reinterpret_cast<int32_t*>(smem + 2 * kSmemElems);
        const int win = (maskRows > 0) ? ((bh / static_cast<int>(heads)) % static_cast<int>(maskRows)) : 0;
        ms.winRegions = regions + static_cast<size_t>(win) * N;
        ms.winSpans = spans + static_cast<size_t>(win) * numTiles * 2;
        if (row0 < static_cast<int>(N)) ms.qReg0 = ms.winRegions[row0];
        if (row1 < static_cast<int>(N)) ms.qReg1 = ms.winRegions[row1];
        if (tid == 0) { ms.smemKReg[0] = 0x7fffffff; ms.smemKReg[1] = -1; ms.smemKReg[2] = 0; }
        __syncthreads();
        int32_t rMin = 0x7fffffff, rMax = -1;
        int32_t hasPad = 0;
        if (row0 < static_cast<int>(N)) {
            if (ms.qReg0 >= 0) { rMin = min(rMin, ms.qReg0); rMax = max(rMax, ms.qReg0); }
            else hasPad = 1;
        }
        if (row1 < static_cast<int>(N)) {
            if (ms.qReg1 >= 0) { rMin = min(rMin, ms.qReg1); rMax = max(rMax, ms.qReg1); }
            else hasPad = 1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rMin = min(rMin, __shfl_xor_sync(0xffffffffu, rMin, off));
            rMax = max(rMax, __shfl_xor_sync(0xffffffffu, rMax, off));
            hasPad |= __shfl_xor_sync(0xffffffffu, hasPad, off);
        }
        if (lane == 0) {
            if (rMax >= 0) {
                atomicMin(&ms.smemKReg[0], rMin);
                atomicMax(&ms.smemKReg[1], rMax);
            }
            if (hasPad) atomicOr(&ms.smemKReg[2], 1);
        }
        __syncthreads();
        ms.ctaQMin = ms.smemKReg[0];
        ms.ctaQMax = ms.smemKReg[1];
        ms.ctaHasPad = ms.smemKReg[2];
        __syncthreads();
    } else {
        (void)regions; (void)spans; (void)heads; (void)maskRows; (void)ms;
    }

    // Online softmax state + full FP32 outer accumulator O[16, D] (never overflows even at N=104,448!).
    float rowMax0 = -1e30f, rowMax1 = -1e30f;
    float rowSum0 = 0.f, rowSum1 = 0.f;
    float oReg[kD8][4];
    #pragma unroll
    for (int j = 0; j < kD8; ++j) {
        oReg[j][0] = 0.f; oReg[j][1] = 0.f; oReg[j][2] = 0.f; oReg[j][3] = 0.f;
    }

    int curTile = 0;
    if constexpr (Masked) {
        if (ms.ctaQMax < 0) curTile = numTiles;
        while (curTile < numTiles) {
            const int32_t low = ms.winSpans[curTile * 2 + 0];
            const int32_t high = ms.winSpans[curTile * 2 + 1];
            if (!(high < 0 || high < ms.ctaQMin || low > ms.ctaQMax)) break;
            ++curTile;
        }
    }

    if (curTile < numTiles) {
        loadTileAsyncF16<D>(smemK, kHead, curTile * kBN, static_cast<int>(N), tid);
        cpAsyncCommit();
        cpAsyncWaitAll();
        __syncthreads();
    }

    int tileIter = 0;
    while (curTile < numTiles) {
        const int kStart = curTile * kBN;

        // Overlap V[curTile] async load with Q @ K[curTile]^T + softmax!
        loadTileAsyncF16<D>(smemV, vHead, kStart, static_cast<int>(N), tid);
        cpAsyncCommit();

        int needsElemMask = 0;
        if constexpr (Masked) {
            const int32_t low = ms.winSpans[curTile * 2 + 0];
            const int32_t high = ms.winSpans[curTile * 2 + 1];
            needsElemMask = (ms.ctaHasPad != 0) || !(low == high && ms.ctaQMin == ms.ctaQMax && low == ms.ctaQMin && low >= 0);
            if (needsElemMask && tid < kBN) {
                const int gk = kStart + tid;
                ms.smemKReg[tid] = (gk < static_cast<int>(N)) ? ms.winRegions[gk] : -1;
            }
            if (needsElemMask) __syncthreads();
        } else {
            (void)needsElemMask;
        }

        // 1. S[16, 64] = Q_scaled @ K^T (2x-rate FP16 Tensor Cores, only 16 regs!)
        uint32_t sHalf[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { sHalf[j][0] = 0u; sHalf[j][1] = 0u; }
        {
            const int kRowOff = (lane & 7) + ((lane >> 4) * 8);
            const int kColOff = ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int dk = 0; dk < kD16; ++dk) {
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t k0, k1, k2, k3;
                    ldmatrixX4(k0, k1, k2, k3, smemK + (nb * 16 + kRowOff) * D_PAD + dk * 16 + kColOff);
                    mmaF16M16N8K16(sHalf[nb * 2 + 0][0], sHalf[nb * 2 + 0][1],
                                   qReg[dk][0], qReg[dk][1], qReg[dk][2], qReg[dk][3], k0, k1);
                    mmaF16M16N8K16(sHalf[nb * 2 + 1][0], sHalf[nb * 2 + 1][1],
                                   qReg[dk][0], qReg[dk][1], qReg[dk][2], qReg[dk][3], k2, k3);
                }
            }
        }

        // 2. Online softmax directly from sHalf (no 32-float sReg array -> saves 32 regs, 0 spills even at D=96!)
        const bool isTailTile = (kStart + kBN > static_cast<int>(N));
        float tileMax0 = -1e30f, tileMax1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 r0 = unpackF16x2(sHalf[j][0]);
            const float2 r1 = unpackF16x2(sHalf[j][1]);
            float s0 = r0.x, s1 = r0.y, s2 = r1.x, s3 = r1.y;
            const int kCol0 = j * 8 + laneInGroup * 2;
            if (isTailTile) {
                if (kStart + kCol0 >= static_cast<int>(N)) { s0 = -1e30f; s2 = -1e30f; }
                if (kStart + kCol0 + 1 >= static_cast<int>(N)) { s1 = -1e30f; s3 = -1e30f; }
            }
            if constexpr (Masked) {
                if (needsElemMask) {
                    const int32_t kr0 = ms.smemKReg[kCol0];
                    const int32_t kr1 = ms.smemKReg[kCol0 + 1];
                    if (ms.qReg0 < 0 || kr0 != ms.qReg0) s0 = -1e30f;
                    if (ms.qReg0 < 0 || kr1 != ms.qReg0) s1 = -1e30f;
                    if (ms.qReg1 < 0 || kr0 != ms.qReg1) s2 = -1e30f;
                    if (ms.qReg1 < 0 || kr1 != ms.qReg1) s3 = -1e30f;
                }
            }
            tileMax0 = fmaxf(tileMax0, fmaxf(s0, s1));
            tileMax1 = fmaxf(tileMax1, fmaxf(s2, s3));
        }
        tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 1));
        tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, 2));
        tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 1));
        tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, 2));

        const float newMax0 = fmaxf(rowMax0, tileMax0);
        const float newMax1 = fmaxf(rowMax1, tileMax1);
        float alpha0 = 0.f, alpha1 = 0.f;
        if constexpr (Masked) {
            alpha0 = (rowSum0 > 0.f && newMax0 > -1e20f) ? fastExp2(rowMax0 - newMax0) : 0.f;
            alpha1 = (rowSum1 > 0.f && newMax1 > -1e20f) ? fastExp2(rowMax1 - newMax1) : 0.f;
            (void)tileIter;
        } else {
            alpha0 = (tileIter == 0) ? 0.f : fastExp2(rowMax0 - newMax0);
            alpha1 = (tileIter == 0) ? 0.f : fastExp2(rowMax1 - newMax1);
        }
        rowMax0 = newMax0;
        rowMax1 = newMax1;
        rowSum0 *= alpha0;
        rowSum1 *= alpha1;

        #pragma unroll
        for (int j = 0; j < kD8; ++j) {
            oReg[j][0] *= alpha0; oReg[j][1] *= alpha0;
            oReg[j][2] *= alpha1; oReg[j][3] *= alpha1;
        }

        uint32_t pReg[4][4];
        float tileSum0 = 0.f, tileSum1 = 0.f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            auto scoreToProb = [&](int j, float& p0, float& p1, float& p2, float& p3) {
                const float2 r0 = unpackF16x2(sHalf[j][0]);
                const float2 r1 = unpackF16x2(sHalf[j][1]);
                float s0 = r0.x, s1 = r0.y, s2 = r1.x, s3 = r1.y;
                const int kCol0 = j * 8 + laneInGroup * 2;
                bool m0 = true, m1 = true, m2 = true, m3 = true;
                if (isTailTile) {
                    if (kStart + kCol0 >= static_cast<int>(N)) { m0 = false; m2 = false; }
                    if (kStart + kCol0 + 1 >= static_cast<int>(N)) { m1 = false; m3 = false; }
                }
                if constexpr (Masked) {
                    if (needsElemMask) {
                        const int32_t kr0 = ms.smemKReg[kCol0];
                        const int32_t kr1 = ms.smemKReg[kCol0 + 1];
                        if (ms.qReg0 < 0 || kr0 != ms.qReg0) m0 = false;
                        if (ms.qReg0 < 0 || kr1 != ms.qReg0) m1 = false;
                        if (ms.qReg1 < 0 || kr0 != ms.qReg1) m2 = false;
                        if (ms.qReg1 < 0 || kr1 != ms.qReg1) m3 = false;
                    }
                    p0 = (m0 && rowMax0 > -1e20f) ? fastExp2(s0 - rowMax0) : 0.f;
                    p1 = (m1 && rowMax0 > -1e20f) ? fastExp2(s1 - rowMax0) : 0.f;
                    p2 = (m2 && rowMax1 > -1e20f) ? fastExp2(s2 - rowMax1) : 0.f;
                    p3 = (m3 && rowMax1 > -1e20f) ? fastExp2(s3 - rowMax1) : 0.f;
                } else {
                    p0 = m0 ? fastExp2(s0 - rowMax0) : 0.f;
                    p1 = m1 ? fastExp2(s1 - rowMax0) : 0.f;
                    p2 = m2 ? fastExp2(s2 - rowMax1) : 0.f;
                    p3 = m3 ? fastExp2(s3 - rowMax1) : 0.f;
                }
            };
            float p00, p01, p02, p03, p10, p11, p12, p13;
            scoreToProb(nb * 2 + 0, p00, p01, p02, p03);
            scoreToProb(nb * 2 + 1, p10, p11, p12, p13);
            tileSum0 += (p00 + p01) + (p10 + p11);
            tileSum1 += (p02 + p03) + (p12 + p13);
            pReg[nb][0] = packF16x2(p00, p01);
            pReg[nb][1] = packF16x2(p02, p03);
            pReg[nb][2] = packF16x2(p10, p11);
            pReg[nb][3] = packF16x2(p12, p13);
        }
        tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 1);
        tileSum0 += __shfl_xor_sync(0xffffffffu, tileSum0, 2);
        tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 1);
        tileSum1 += __shfl_xor_sync(0xffffffffu, tileSum1, 2);
        rowSum0 += tileSum0;
        rowSum1 += tileSum1;
        if constexpr (!Masked) ++tileIter;

        // Wait for V[curTile] to land in smemV; smemK is now free!
        cpAsyncWaitAll();
        __syncthreads();

        int nextTile = curTile + 1;
        if constexpr (Masked) {
            while (nextTile < numTiles) {
                const int32_t low = ms.winSpans[nextTile * 2 + 0];
                const int32_t high = ms.winSpans[nextTile * 2 + 1];
                if (!(high < 0 || high < ms.ctaQMin || low > ms.ctaQMax)) break;
                ++nextTile;
            }
        }
        if (nextTile < numTiles) {
            loadTileAsyncF16<D>(smemK, kHead, nextTile * kBN, static_cast<int>(N), tid);
            cpAsyncCommit();
        }

        // 3. Per-tile O_tile = P[16, 64] @ V[64, D] (2x-rate FP16 MMA, 4 temp regs -> FP32 outer oReg!)
        {
            const int vRowOff = lane & 15;
            const int vColOff = (lane >> 4) * 8;
            #pragma unroll
            for (int db = 0; db < kD16; ++db) {
                uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    uint32_t v0, v1, v2, v3;
                    ldmatrixX4Trans(v0, v1, v2, v3, smemV + (kb * 16 + vRowOff) * D_PAD + db * 16 + vColOff);
                    mmaF16M16N8K16(o0, o1, pReg[kb][0], pReg[kb][1], pReg[kb][2], pReg[kb][3], v0, v1);
                    mmaF16M16N8K16(o2, o3, pReg[kb][0], pReg[kb][1], pReg[kb][2], pReg[kb][3], v2, v3);
                }
                const float2 f0 = unpackF16x2(o0), f1 = unpackF16x2(o1);
                const float2 f2 = unpackF16x2(o2), f3 = unpackF16x2(o3);
                oReg[db * 2 + 0][0] += f0.x; oReg[db * 2 + 0][1] += f0.y;
                oReg[db * 2 + 0][2] += f1.x; oReg[db * 2 + 0][3] += f1.y;
                oReg[db * 2 + 1][0] += f2.x; oReg[db * 2 + 1][1] += f2.y;
                oReg[db * 2 + 1][2] += f3.x; oReg[db * 2 + 1][3] += f3.y;
            }
        }

        if (nextTile < numTiles) {
            cpAsyncWaitAll();
            __syncthreads();
        }
        curTile = nextTile;
    }

    const float invSum0 = (rowSum0 > 0.f) ? (1.f / rowSum0) : 0.f;
    const float invSum1 = (rowSum1 > 0.f) ? (1.f / rowSum1) : 0.f;
    if (row0 < static_cast<int>(N)) {
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(oHead + static_cast<size_t>(row0) * D);
        #pragma unroll
        for (int j = 0; j < kD8; ++j)
            dst0[j * 4 + laneInGroup] = packBf16x2(oReg[j][0] * invSum0, oReg[j][1] * invSum0);
    }
    if (row1 < static_cast<int>(N)) {
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(oHead + static_cast<size_t>(row1) * D);
        #pragma unroll
        for (int j = 0; j < kD8; ++j)
            dst1[j * 4 + laneInGroup] = packBf16x2(oReg[j][2] * invSum1, oReg[j][3] * invSum1);
    }
}

} // namespace

// In-place vectorized (128-bit) BF16 -> FP16 conversion for Q, K, V (grid.y = 3 -> sequential DRAM access).
extern "C" __global__ void bf16_to_f16_qkv_inplace(
    uint4* __restrict__ Q, size_t qLen,
    uint4* __restrict__ K, size_t kLen,
    uint4* __restrict__ V, size_t vLen,
    unsigned countVec8, float qScale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= countVec8) return;
    uint4* const buf = (blockIdx.y == 0) ? Q : ((blockIdx.y == 1) ? K : V);
    const size_t lim = (blockIdx.y == 0) ? qLen : ((blockIdx.y == 1) ? kLen : vLen);
    if (i >= lim) return;
    const float s = (blockIdx.y == 0) ? qScale : 1.f;
    auto cvt = [s](uint32_t raw) -> uint32_t {
        __nv_bfloat162 b;
        memcpy(&b, &raw, 4);
        const float2 f = __bfloat1622float2(b);
        const __half2 h = __floats2half2_rn(
            fminf(fmaxf(f.x * s, -65504.f), 65504.f),
            fminf(fmaxf(f.y * s, -65504.f), 65504.f));
        uint32_t out;
        memcpy(&out, &h, 4);
        return out;
    };
    uint4 v = buf[i];
    v.x = cvt(v.x);
    v.y = cvt(v.y);
    v.z = cvt(v.z);
    v.w = cvt(v.w);
    buf[i] = v;
}

namespace {

constexpr int kGemmBM = 128;
constexpr int kGemmBN = 128;
constexpr int kGemmBK = 32;
constexpr int kGemmStages = 3;
constexpr int kGemmThreads = 128; // 4 warps (2x2), each warp 64x64 -> 1 convert/HMMA, 48KB smem, 0 spills

template <int N>
__device__ __forceinline__ void cpAsyncWaitGroup() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t bf16x2ToF16x2(uint32_t bf) {
    const float lo = __uint_as_float(bf << 16);
    const float hi = __uint_as_float(bf & 0xffff0000u);
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ int gemmSwizzle(int row, int colChunk) {
    return colChunk ^ (row & 3);
}

// High-throughput BF16-IO GEMM executing on 2x-rate FP16 Tensor Cores (Ampere sm_80, Ada sm_89, Blackwell sm_120).
// Computes Y[M, stride] (at outputOffset) = X[M, K] @ W[N, K]^T (+ bias) (+ Y if Accumulate).
// Zero extra VRAM, zero extra passes, zero spills.
template <bool OutF32, bool Accumulate, bool HasBias>
__device__ __forceinline__ void gemmFp16TcImpl(
    const uint4* __restrict__ X,
    const uint4* __restrict__ W,
    const float* __restrict__ bias,
    void* __restrict__ Y,
    int M, int N, int K, int stride, int outputOffset) {

    const int gridM = (M + kGemmBM - 1) / kGemmBM;
    const int gridN = (N + kGemmBN - 1) / kGemmBN;
    constexpr int kGroupM = 8;
    const int groupSize = kGroupM * gridN;
    const int groupId = static_cast<int>(blockIdx.x) / groupSize;
    const int firstM = groupId * kGroupM;
    const int realGroupM = min(gridM - firstM, kGroupM);
    const int inGroup = static_cast<int>(blockIdx.x) - groupId * groupSize;
    const int bm = firstM + (inGroup % realGroupM);
    const int bn = inGroup / realGroupM;
    if (bm >= gridM || bn >= gridN) return;

    const int mStart = bm * kGemmBM;
    const int nStart = bn * kGemmBN;
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warpId >> 1; // 0..1 -> 64 rows each
    const int warpN = warpId & 1;  // 0..1 -> 64 cols each

    __shared__ uint4 smemA[kGemmStages][kGemmBM][4];
    __shared__ uint4 smemB[kGemmStages][kGemmBN][4];

    const int kChunks = K >> 3;
    const int numKTiles = (K + kGemmBK - 1) / kGemmBK;

    auto loadStage = [&](int stage, int kTile) {
        const int kChunkBase = kTile * 4;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * kGemmThreads + tid;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int sc = gemmSwizzle(r, c);
            const int gm = mStart + r;
            const int gk = kChunkBase + c;
            if (gm < M && gk < kChunks) cpAsync16(&smemA[stage][r][sc], X + static_cast<size_t>(gm) * kChunks + gk);
            else smemA[stage][r][sc] = make_uint4(0, 0, 0, 0);
            const int gn = nStart + r;
            if (gn < N && gk < kChunks) cpAsync16(&smemB[stage][r][sc], W + static_cast<size_t>(gn) * kChunks + gk);
            else smemB[stage][r][sc] = make_uint4(0, 0, 0, 0);
        }
        cpAsyncCommit();
    };

    const int prime = min(numKTiles, kGemmStages - 1);
    for (int s = 0; s < prime; ++s) loadStage(s, s);

    uint32_t acc[4][8][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[i][j][0] = 0u; acc[i][j][1] = 0u; }

    const int aLaneRow = lane & 15;
    const int aLaneCol = (lane >> 4) & 1;
    const int bLaneRow = (lane & 7) + ((lane >> 4) * 8);
    const int bLaneCol = (lane >> 3) & 1;

    for (int kt = 0; kt < numKTiles; ++kt) {
        const int stage = kt % kGemmStages;
        if (kt + kGemmStages - 1 < numKTiles) {
            loadStage((kt + kGemmStages - 1) % kGemmStages, kt + kGemmStages - 1);
            cpAsyncWaitGroup<kGemmStages - 2>();
        } else {
            cpAsyncWaitGroup<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kOff = ks * 2;
            uint32_t aReg[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = warpM * 64 + mi * 16 + aLaneRow;
                ldmatrixX4(aReg[mi][0], aReg[mi][1], aReg[mi][2], aReg[mi][3],
                           &smemA[stage][r][gemmSwizzle(r, kOff + aLaneCol)]);
                aReg[mi][0] = bf16x2ToF16x2(aReg[mi][0]);
                aReg[mi][1] = bf16x2ToF16x2(aReg[mi][1]);
                aReg[mi][2] = bf16x2ToF16x2(aReg[mi][2]);
                aReg[mi][3] = bf16x2ToF16x2(aReg[mi][3]);
            }
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int r = warpN * 64 + nb * 16 + bLaneRow;
                uint32_t b0, b1, b2, b3;
                ldmatrixX4(b0, b1, b2, b3, &smemB[stage][r][gemmSwizzle(r, kOff + bLaneCol)]);
                b0 = bf16x2ToF16x2(b0); b1 = bf16x2ToF16x2(b1);
                b2 = bf16x2ToF16x2(b2); b3 = bf16x2ToF16x2(b3);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mmaF16M16N8K16(acc[mi][nb * 2 + 0][0], acc[mi][nb * 2 + 0][1],
                                   aReg[mi][0], aReg[mi][1], aReg[mi][2], aReg[mi][3], b0, b1);
                    mmaF16M16N8K16(acc[mi][nb * 2 + 1][0], acc[mi][nb * 2 + 1][1],
                                   aReg[mi][0], aReg[mi][1], aReg[mi][2], aReg[mi][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }

    const int group = lane >> 2;
    const int laneInGroup = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = mStart + warpM * 64 + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            const int c0 = nStart + warpN * 64 + nj * 8 + laneInGroup * 2;
            if (c0 + 1 < N) {
                const float b0 = HasBias ? bias[c0] : 0.f;
                const float b1 = HasBias ? bias[c0 + 1] : 0.f;
                const float2 f0 = unpackF16x2(acc[mi][nj][0]);
                const float2 f1 = unpackF16x2(acc[mi][nj][1]);
                if constexpr (OutF32) {
                    float* yBase = static_cast<float*>(Y);
                    if (r0 < M) {
                        float* p = yBase + static_cast<size_t>(r0) * stride + outputOffset + c0;
                        float v0 = f0.x + b0, v1 = f0.y + b1;
                        if constexpr (Accumulate) { v0 += p[0]; v1 += p[1]; }
                        p[0] = v0; p[1] = v1;
                    }
                    if (r1 < M) {
                        float* p = yBase + static_cast<size_t>(r1) * stride + outputOffset + c0;
                        float v0 = f1.x + b0, v1 = f1.y + b1;
                        if constexpr (Accumulate) { v0 += p[0]; v1 += p[1]; }
                        p[0] = v0; p[1] = v1;
                    }
                } else {
                    __nv_bfloat16* yBase = static_cast<__nv_bfloat16*>(Y);
                    if (r0 < M) {
                        uint32_t* p = reinterpret_cast<uint32_t*>(yBase + static_cast<size_t>(r0) * stride + outputOffset + c0);
                        float v0 = f0.x + b0, v1 = f0.y + b1;
                        if constexpr (Accumulate) {
                            __nv_bfloat162 prev;
                            memcpy(&prev, p, 4);
                            const float2 pf = __bfloat1622float2(prev);
                            v0 += pf.x; v1 += pf.y;
                        }
                        *p = packBf16x2(v0, v1);
                    }
                    if (r1 < M) {
                        uint32_t* p = reinterpret_cast<uint32_t*>(yBase + static_cast<size_t>(r1) * stride + outputOffset + c0);
                        float v0 = f1.x + b0, v1 = f1.y + b1;
                        if constexpr (Accumulate) {
                            __nv_bfloat162 prev;
                            memcpy(&prev, p, 4);
                            const float2 pf = __bfloat1622float2(prev);
                            v0 += pf.x; v1 += pf.y;
                        }
                        *p = packBf16x2(v0, v1);
                    }
                }
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_bf16(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<false, false, false>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_bf16_bias(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<false, false, true>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_bf16_acc(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<false, true, false>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_bf16_acc_bias(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<false, true, true>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_f32(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<true, false, false>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_f32_bias(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<true, false, true>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_f32_acc(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<true, true, false>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(128, 2) void gemm_fp16tc_f32_acc_bias(
    const uint4* X, size_t, const uint4* W, size_t, const float* bias, size_t, void* Y, size_t,
    unsigned M, unsigned N, unsigned K, unsigned stride, unsigned outputOffset) {
    gemmFp16TcImpl<true, true, true>(X, W, bias, Y, int(M), int(N), int(K), int(stride), int(outputOffset));
}

extern "C" __global__ __launch_bounds__(256, 2) void fa_attn64(
    const __half* Q, size_t, const __half* K, size_t, const __half* V, size_t,
    const int32_t* regions, size_t, const int32_t* spans, size_t, __nv_bfloat16* O, size_t,
    unsigned N, unsigned heads, unsigned maskRows) {
    flashAttnImpl<64, false>(Q, K, V, regions, spans, O, N, heads, maskRows);
}

extern "C" __global__ __launch_bounds__(256, 2) void fa_attn64_masked(
    const __half* Q, size_t, const __half* K, size_t, const __half* V, size_t,
    const int32_t* regions, size_t, const int32_t* spans, size_t, __nv_bfloat16* O, size_t,
    unsigned N, unsigned heads, unsigned maskRows) {
    flashAttnImpl<64, true>(Q, K, V, regions, spans, O, N, heads, maskRows);
}

extern "C" __global__ __launch_bounds__(256, 2) void fa_attn80(
    const __half* Q, size_t, const __half* K, size_t, const __half* V, size_t,
    const int32_t* regions, size_t, const int32_t* spans, size_t, __nv_bfloat16* O, size_t,
    unsigned N, unsigned heads, unsigned maskRows) {
    flashAttnImpl<80, false>(Q, K, V, regions, spans, O, N, heads, maskRows);
}

extern "C" __global__ __launch_bounds__(256, 2) void fa_attn80_masked(
    const __half* Q, size_t, const __half* K, size_t, const __half* V, size_t,
    const int32_t* regions, size_t, const int32_t* spans, size_t, __nv_bfloat16* O, size_t,
    unsigned N, unsigned heads, unsigned maskRows) {
    flashAttnImpl<80, true>(Q, K, V, regions, spans, O, N, heads, maskRows);
}

extern "C" __global__ __launch_bounds__(256, 2) void fa_attn96(
    const __half* Q, size_t, const __half* K, size_t, const __half* V, size_t,
    const int32_t* regions, size_t, const int32_t* spans, size_t, __nv_bfloat16* O, size_t,
    unsigned N, unsigned heads, unsigned maskRows) {
    flashAttnImpl<96, false>(Q, K, V, regions, spans, O, N, heads, maskRows);
}

extern "C" __global__ __launch_bounds__(256, 2) void fa_attn96_masked(
    const __half* Q, size_t, const __half* K, size_t, const __half* V, size_t,
    const int32_t* regions, size_t, const int32_t* spans, size_t, __nv_bfloat16* O, size_t,
    unsigned N, unsigned heads, unsigned maskRows) {
    flashAttnImpl<96, true>(Q, K, V, regions, spans, O, N, heads, maskRows);
}
