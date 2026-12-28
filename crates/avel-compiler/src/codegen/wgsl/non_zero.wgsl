// GPUs may flush the subnormal operands of a comparison to zero: test the bits.
fn avel_non_zero(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) != 0u;
}
