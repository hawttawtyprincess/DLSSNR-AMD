// RDNA 3 (gfx11) FP16 cooperative matrix include for DLSSNR-AMD.
// Preserves the coopmm.glsl macro/function interface with float16_t operands,
// float32 accumulation, zero FP8 extensions (GL_EXT_float_e4m3 / SPV_EXT_float8),
// and zero gfx12-specific fragment-coordinate assumptions.

#include "coherent_act.glsl"
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#define NR_MMA_M 16
#define NR_MMA_N 16
#define NR_MMA_K 16

// Keep NR_E4M3 / fe4m3vec* macro names so shared shader code compiles cleanly
// against unpacked FP16 weights and activations in VRAM.
#define NR_E4M3 float16_t
#define NR_F16  float16_t
#define fe4m3vec2 f16vec2
#define fe4m3vec4 f16vec4

#ifndef NR_ROUND_HALF_UP
#define NR_ROUND_HALF_UP 0
#endif

#define NR_OPERAND NR_F16
#define NR_FRAG_A   coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define NR_FRAG_B   coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define NR_FRAG_ACC coopmat<float,  gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define NR_ACC_ZERO NR_FRAG_ACC(0.0)

#define NR_FRAG_A16   coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define NR_FRAG_B16   coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define NR_FRAG_ACC16 coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define NR_NARROW_ACC(acc) NR_FRAG_ACC16(acc)
#define NR_WIDEN_ACC(acc)  NR_FRAG_ACC(acc)

#define NR_LOAD_A(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)

#define NR_LOAD_B(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)

#define NR_LOAD_B_ROW(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)

#define NR_STORE_ACC(frag, arr, off, stride) \
    coopMatStore(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)

#define NR_LOAD_ACC(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutRowMajor)

#define NR_LOAD_A_COL(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)
#define NR_LOAD_ACC_COL(frag, arr, off, stride) \
    coopMatLoad(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)
#define NR_STORE_ACC_COL(frag, arr, off, stride) \
    coopMatStore(frag, arr, (off), (stride), gl_CooperativeMatrixLayoutColumnMajor)

#define NR_FRAG_E4M3 coopmat<NR_F16, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// Portable LDS staging helpers for Acc -> A/B operand handoff (avoids gfx12
// Accumulator/B register-layout equality assumptions).
#define NR_STAGE_ACC_TO_B(dst_b, lds, base_off, acc_frag) do { \
    NR_STORE_ACC((acc_frag), (lds), (base_off), 16u); \
    subgroupBarrier(); \
    NR_LOAD_B((dst_b), (lds), (base_off), 16u); \
    subgroupBarrier(); \
} while (false)

#define NR_STAGE_ACC_TO_B_ROW(dst_b, lds, base_off, acc_frag) do { \
    NR_STORE_ACC((acc_frag), (lds), (base_off), 16u); \
    subgroupBarrier(); \
    NR_LOAD_B_ROW((dst_b), (lds), (base_off), 16u); \
    subgroupBarrier(); \
} while (false)

#define NR_STAGE_ACC_TO_A(dst_a, lds, base_off, acc_frag) do { \
    NR_STORE_ACC((acc_frag), (lds), (base_off), 16u); \
    subgroupBarrier(); \
    NR_LOAD_A((dst_a), (lds), (base_off), 16u); \
    subgroupBarrier(); \
} while (false)

// On both gfx11 and gfx12 at wave32, the 16 lanes along `lane % 16` span one row
// for a fixed `(c, lane / 16)`. Never assume `row == 8*(l/16) + c` on gfx11!
#define NR_ACC_ROW_LANES 16u
#define NR_ACC_ROW_REDUCE(v) { \
    (v) += subgroupShuffleXor((v), 1u); \
    (v) += subgroupShuffleXor((v), 2u); \
    (v) += subgroupShuffleXor((v), 4u); \
    (v) += subgroupShuffleXor((v), 8u); }

#define NR_WIDEN_A16(a) (a)

#define NR_MMA(acc, a, b) acc = coopMatMulAdd(a, b, acc)

#define NR_PASTE2(a, b) a##b
#define NR_PASTE(a, b) NR_PASTE2(a, b)

#define NR_I_1(X)  X(0)
#define NR_I_2(X)  X(0) X(1)
#define NR_I_3(X)  X(0) X(1) X(2)
#define NR_I_4(X)  X(0) X(1) X(2) X(3)
#define NR_I_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_I_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_J_1(X)  X(0)
#define NR_J_2(X)  X(0) X(1)
#define NR_J_3(X)  X(0) X(1) X(2)
#define NR_J_4(X)  X(0) X(1) X(2) X(3)
#define NR_J_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_J_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_K_1(X)  X(0)
#define NR_K_2(X)  X(0) X(1)
#define NR_K_3(X)  X(0) X(1) X(2)
#define NR_K_4(X)  X(0) X(1) X(2) X(3)
#define NR_K_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_K_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_K_16(X) NR_K_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_K_32(X) NR_K_16(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) \
                              X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)

#define NR_V_1(X)  X(0)
#define NR_V_2(X)  X(0) X(1)
#define NR_V_4(X)  X(0) X(1) X(2) X(3)
#define NR_V_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_V_16(X) NR_V_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_S_1(X)  X(0)
#define NR_S_2(X)  X(0) X(1)
#define NR_S_4(X)  X(0) X(1) X(2) X(3)
#define NR_S_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_S_16(X) NR_S_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_T_1(X)  X(0)
#define NR_T_2(X)  X(0) X(1)
#define NR_T_4(X)  X(0) X(1) X(2) X(3)
#define NR_T_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_T_16(X) NR_T_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)

#define NR_FOR_I(n, X) NR_PASTE(NR_I_, n)(X)
#define NR_FOR_J(n, X) NR_PASTE(NR_J_, n)(X)
#define NR_FOR_K(n, X) NR_PASTE(NR_K_, n)(X)
#define NR_FOR_V(n, X) NR_PASTE(NR_V_, n)(X)
#define NR_FOR_S(n, X) NR_PASTE(NR_S_, n)(X)
#define NR_FOR_T(n, X) NR_PASTE(NR_T_, n)(X)

#define NR_VEC 8

#ifndef NR_QUANT_MODE
#define NR_QUANT_MODE 1
#endif
#ifndef NR_ABLATE_CVT
#define NR_ABLATE_CVT 0
#endif
#ifndef NR_ABLATE_QUANT
#define NR_ABLATE_QUANT 0
#endif
#ifndef NR_QUANT_EXPLICIT
#define NR_QUANT_EXPLICIT 0
#endif
#ifndef NR_CVT4_SPLIT
#define NR_CVT4_SPLIT 0
#endif
#ifndef NR_ACC_F16
#define NR_ACC_F16 0
#endif

// Activation clamping preserves E4M3 dynamic range [-448, 448] without emitting
// any FP8 conversion instructions.
NR_E4M3 nr_quant_e4m3(NR_F16 v) {
    return clamp(v, NR_F16(-448.0), NR_F16(448.0));
}

NR_E4M3 nr_quant_e4m3(float v) {
    return NR_F16(clamp(v, -448.0, 448.0));
}

#define NR_QUANT_PAIRED 1
#define NR_HAVE_QUANT_PAIR32 1

f16vec2 nr_quant_pair(f16vec2 v) {
    return clamp(v, f16vec2(-448.0hf), f16vec2(448.0hf));
}

f16vec2 nr_quant_pair32(vec2 x) {
    return f16vec2(clamp(x, vec2(-448.0), vec2(448.0)));
}

f16vec4 nr_quant_quad(f16vec2 a, f16vec2 b) {
    return f16vec4(nr_quant_pair(a), nr_quant_pair(b));
}

f16vec4 nr_quant_quad32(vec2 a, vec2 b) {
    return f16vec4(nr_quant_pair32(a), nr_quant_pair32(b));
}

f16vec4 nr_convert_quad(f16vec2 a, f16vec2 b) { return f16vec4(a, b); }
f16vec4 nr_convert_quad(vec2 a, vec2 b)       { return f16vec4(f16vec2(a), f16vec2(b)); }

f16vec2 nr_quant_pair_bare(f16vec2 v) { return v; }

f16vec4 nr_quant4_h(f16vec4 v) {
    return clamp(v, f16vec4(-448.0hf), f16vec4(448.0hf));
}

f16vec2 nr_quant2_h(f16vec2 v) {
    return clamp(v, f16vec2(-448.0hf), f16vec2(448.0hf));
}

#define NR_CVT4(x) f16vec4(x)

float nr_mp_cubic_silu(float x) {
    const float t = clamp(x, -4.0, 4.0);
    return x * (-0.055908203125 * abs(t) * t + 0.447265625 * t + 0.89453125);
}

#ifndef NR_ROUND_MODE
#define NR_ROUND_MODE 0
#endif

float nr_round_f16_e4m3(float x) {
    const uint u = floatBitsToUint(x);
#if NR_ROUND_HALF_UP
    return uintBitsToFloat((u + 0x1000u) & 0xFFFFE000u);
#else
    return uintBitsToFloat((u + 0x0FFFu + ((u >> 13) & 1u)) & 0xFFFFE000u);
#endif
}

float nr_round_f16_hw(float x) {
    return float(float16_t(x));
}

float nr_round_f16(float x) {
    const uint u = floatBitsToUint(x);
    const uint sgn = u & 0x80000000u;
    const int  e   = int((u >> 23) & 0xFFu) - 127;
    if (e >= 128) return x;
    if (e > 15)   return uintBitsToFloat(sgn | 0x7F800000u);
    const int shift = (e < -14) ? (-1 - e) : 13;
    if (shift > 24) return uintBitsToFloat(sgn);
    const uint m24  = (u & 0x7FFFFFu) | 0x800000u;
    const uint keep = m24 >> shift;
    const uint rest = m24 & ((1u << uint(shift)) - 1u);
    const uint tie = 1u << uint(shift - 1);
    const uint r = keep + ((rest > tie || (rest == tie && (keep & 1u) != 0u)) ? 1u : 0u);
    if (e == 15 && r == 2048u) return uintBitsToFloat(sgn | 0x7F800000u);
    const float v = ldexp(float(r), e - 23 + shift);
    return sgn != 0u ? -v : v;
}

#if defined(NR_F16_MMA) && NR_F16_MMA
f16vec2 nr_requant_pair(f16vec2 v) {
    return nr_quant_pair(v);
}
#endif
