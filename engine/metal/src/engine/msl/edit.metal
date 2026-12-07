// metal/src/engine/msl/edit.metal - --edit-proj: rank-1 projections on a sublayer's output row (the block output bo, before the
// hyper-connection write), y <- y - alpha_k u_k (u_k . y) for the site's directions in order.  One threadgroup (256 threads) per row.
// The same as editing every output matrix of that sublayer W <- (I - alpha u u^T) W (weight-space programming's rank-1 form), routed
// experts included, without rewriting any weight.
#include <metal_stdlib>
using namespace metal;

constant uint ETG = 256;

struct EditArgs { uint n, k, row_stride, u_off; };

kernel void edit_proj(device float* y [[buffer(0)]], device const float* u [[buffer(1)]], device const float* alpha [[buffer(2)]],
                      constant EditArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    device float* yr = y + (size_t) tg * a.row_stride;
    for (uint k = 0; k < a.k; ++k) {
        device const float* uk = u + a.u_off + (size_t) k * a.n;
        float s = 0.0f;
        for (uint i = tid; i < a.n; i += ETG) s += uk[i] * yr[i];
        s = simd_sum(s);
        if ((tid & 31) == 0) sm[tid >> 5] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d = (tid & 31) < (ETG >> 5) ? sm[tid & 31] : 0.0f;
        d = simd_sum(d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float c = alpha[a.u_off / a.n + k] * d;
        for (uint i = tid; i < a.n; i += ETG) yr[i] -= c * uk[i];
        threadgroup_barrier(mem_flags::mem_device);
    }
}
