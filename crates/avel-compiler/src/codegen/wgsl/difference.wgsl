// a - b, rounded on its own. Backends compile with fast math, and would merge
// the operation with later sums, losing the digits it is there to keep. They
// cannot see through a test of its bits, here one that turns -0 into 0.
fn avel_difference(a: f32, b: f32) -> f32 {
    let bits = bitcast<u32>(a - b);
    return bitcast<f32>(select(bits, 0u, bits == 0x80000000u));
}
