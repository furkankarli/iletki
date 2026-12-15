// Exact 64-bit Q32.32 fixed-point subtraction with single IEEE-754 rounding to f32.
// Immune to GPU floating-point fast-math reassociation across Vulkan/DX12/Metal/WebGPU.
fn sub_q32_32(
    a_hi: vec3<i32>,
    a_lo: vec3<u32>,
    b_hi: vec3<i32>,
    b_lo: vec3<u32>,
) -> vec3<f32> {
    let borrow = select(vec3<i32>(0), vec3<i32>(1), a_lo < b_lo);
    let d_lo = a_lo - b_lo;
    let d_hi = a_hi - b_hi - borrow;
    let neg = d_hi < vec3<i32>(0);
    let neg_lo = vec3<u32>(0u) - d_lo;
    let neg_carry = select(vec3<u32>(0u), vec3<u32>(1u), d_lo != vec3<u32>(0u));
    let neg_hi = (vec3<u32>(0u) - bitcast<vec3<u32>>(d_hi)) - neg_carry;
    let mag_hi = select(bitcast<vec3<u32>>(d_hi), neg_hi, neg);
    let mag_lo = select(d_lo, neg_lo, neg);

    let lz = countLeadingZeros(mag_hi);
    let lshift = lz & vec3<u32>(31u);
    let rshift = (vec3<u32>(32u) - lz) & vec3<u32>(31u);
    let top_raw = (mag_hi << lshift) | select(vec3<u32>(0u), mag_lo >> rshift, lz != vec3<u32>(0u));
    let rem = mag_lo << lshift;
    let top = top_raw | select(vec3<u32>(0u), vec3<u32>(1u), rem != vec3<u32>(0u));
    let big_val = ldexp(vec3<f32>(top), -vec3<i32>(lz));
    let small_val = ldexp(vec3<f32>(mag_lo), vec3<i32>(-32));
    let mag = select(big_val, small_val, mag_hi == vec3<u32>(0u));
    return select(mag, -mag, neg);
}
