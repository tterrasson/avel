use serde_json::{Value, json};

use super::*;

/// Runs one node over f32 inputs and returns the words of its outputs.
fn run(
    op: &str,
    attributes: Value,
    inputs: &[(&[u64], &[f32])],
    outputs: &[(&str, &[u64])],
) -> Vec<Vec<u32>> {
    let info = |name: String, dtype: &str, shape: &[u64]| json!({"name": name, "dtype": dtype, "shape": shape});
    let names: Vec<_> = (0..inputs.len()).map(|i| format!("x{i}")).collect();
    let declared: Vec<_> = names
        .iter()
        .zip(inputs)
        .map(|(name, (shape, _))| info(name.clone(), "f32", shape))
        .collect();
    let results: Vec<_> = outputs
        .iter()
        .enumerate()
        .map(|(i, (dtype, shape))| info(format!("y{i}"), dtype, shape))
        .collect();
    let graph = serde_json::from_value(json!({
        "formatVersion": 1,
        "opset": "core-aten/1",
        "inputs": declared,
        "outputs": results,
        "parameters": [],
        "nodes": [{"op": op, "inputs": names, "outputs": results, "attributes": attributes}],
    }))
    .unwrap();
    let shapes = names
        .iter()
        .zip(inputs)
        .map(|(name, (shape, _))| (name.clone(), shape.to_vec()))
        .collect();
    let mut plan = CpuModel::new(graph).unwrap().compile(shapes, None).unwrap();
    for (i, (_, values)) in inputs.iter().enumerate() {
        for (word, value) in plan.input_mut(i).iter_mut().zip(*values) {
            *word = value.to_bits();
        }
    }
    plan.run();
    plan.outputs().map(|(_, words)| words.to_vec()).collect()
}

fn floats(words: &[u32]) -> Vec<f32> {
    words.iter().copied().map(f32::from_bits).collect()
}

#[test]
fn relu_and_clamp_propagate_nan() {
    let x: &[f32] = &[f32::NAN, -2.0, 0.25, 2.0];
    let relu = run(
        "aten.relu.default",
        json!({}),
        &[(&[4], x)],
        &[("f32", &[4])],
    );
    let relu = floats(&relu[0]);
    assert!(relu[0].is_nan(), "{relu:?}");
    assert_eq!(relu[1..], [0.0, 0.25, 2.0]);
    let clamp = run(
        "aten.clamp.default",
        json!({"min": -1.0, "max": 1.0}),
        &[(&[4], x)],
        &[("f32", &[4])],
    );
    let clamp = floats(&clamp[0]);
    assert!(clamp[0].is_nan(), "{clamp:?}");
    assert_eq!(clamp[1..], [-1.0, 0.25, 1.0]);
}

#[test]
fn max_pools_return_the_last_nan_index_as_pytorch() {
    let x: &[f32] = &[0.0, f32::NAN, 1.0, f32::NAN, 2.0, 3.0];
    for (op, attributes) in [
        (
            "aten.max_pool2d_with_indices.default",
            json!({"kernel_size": [2, 3]}),
        ),
        (
            "aten.adaptive_max_pool2d.default",
            json!({"output_size": [1, 1]}),
        ),
    ] {
        let outputs: &[(&str, &[u64])] = &[("f32", &[1, 1, 1]), ("i64", &[1, 1, 1])];
        let out = run(op, attributes, &[(&[1, 2, 3], x)], outputs);
        assert!(f32::from_bits(out[0][0]).is_nan());
        assert_eq!(out[1], [3], "{op}");
    }
}

#[test]
fn long_sums_keep_small_terms() {
    // A single f32 accumulator stops growing at 2^24.
    let count = (1 << 24) + (1 << 20);
    let x = vec![1.0; count];
    let shape: &[u64] = &[count as u64];
    let one: &[(&str, &[u64])] = &[("f32", &[])];
    let sum = run(
        "aten.sum.dim_IntList",
        json!({"dim": [0]}),
        &[(shape, &x)],
        one,
    );
    assert_eq!(floats(&sum[0]), [count as f32]);
    let mean = run("aten.mean.dim", json!({"dim": [0]}), &[(shape, &x)], one);
    assert_eq!(floats(&mean[0]), [1.0]);
}

/// Shapes longer than an evaluation block, whose rows straddle block edges.
#[test]
fn elementwise_kernels_read_broadcast_operands_across_blocks() {
    let (rows, columns) = (5, 77);
    let x: Vec<f32> = (0..rows * columns).map(|i| i as f32).collect();
    let row: Vec<f32> = (0..rows).map(|i| 1000.0 * i as f32).collect();
    let shape: &[u64] = &[rows as u64, columns as u64];
    let out = run(
        "aten.add.Tensor",
        json!({"alpha": 2}),
        &[(shape, &x), (&[rows as u64, 1], &row)],
        &[("f32", shape)],
    );
    let expected: Vec<_> = (0..rows * columns)
        .map(|i| x[i] + 2.0 * row[i / columns])
        .collect();
    assert_eq!(floats(&out[0]), expected);

    // A transposed output is materialized through a strided copy.
    let out = run(
        "aten.permute.default",
        json!({"dims": [1, 0]}),
        &[(shape, &x)],
        &[("f32", &[columns as u64, rows as u64])],
    );
    let expected: Vec<_> = (0..rows * columns)
        .map(|i| x[i % rows * columns + i / rows])
        .collect();
    assert_eq!(floats(&out[0]), expected);
}

#[test]
fn concatenation_interleaves_inputs_along_every_axis() {
    let a: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..24).map(|i| 100.0 + i as f32).collect();
    for (axis, b_shape, shape) in [
        (0, [4, 3, 2], [6, 3, 2]),
        (1, [2, 6, 2], [2, 9, 2]),
        (2, [2, 3, 4], [2, 3, 6]),
    ] {
        let out = run(
            "aten.cat.default",
            json!({"dim": axis}),
            &[(&[2, 3, 2], &a), (&b_shape, &b)],
            &[("f32", &shape)],
        );
        let at =
            |shape: [u64; 3], [i, j, k]: [u64; 3]| ((i * shape[1] + j) * shape[2] + k) as usize;
        let mut expected = Vec::new();
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let mut index = [i, j, k];
                    expected.push(if index[axis] < [2, 3, 2][axis] {
                        a[at([2, 3, 2], index)]
                    } else {
                        index[axis] -= [2, 3, 2][axis];
                        b[at(b_shape, index)]
                    });
                }
            }
        }
        assert_eq!(floats(&out[0]), expected, "axis {axis}");
    }
}

#[test]
fn variance_and_layer_norm_keep_precision_far_from_zero() {
    let x: Vec<f32> = (0..1167).map(|i| 1000.0 + (i % 3) as f32 * 0.1).collect();
    let shape: &[u64] = &[1, 1167];
    let var = run(
        "aten.var.correction",
        json!({"dim": [1], "correction": 0}),
        &[(shape, &x)],
        &[("f32", &[1])],
    );
    // Values are 0, 0.1, 0.2 repeated equally: population variance is 0.02 / 3.
    let expected_var = 0.02 / 3.0;
    let actual_var = floats(&var[0])[0];
    assert!(
        (actual_var - expected_var).abs() < 1e-4,
        "actual={actual_var}, expected={expected_var}"
    );
    let constant = vec![1000.3f32; 768];
    let weight = vec![1.0f32; 768];
    let bias = vec![0.0f32; 768];
    let norm = run(
        "aten.native_layer_norm.default",
        json!({"normalized_shape": [768], "eps": 1e-5}),
        &[(&[1, 768], &constant), (&[768], &weight), (&[768], &bias)],
        &[("f32", &[1, 768])],
    );
    assert!(floats(&norm[0]).iter().all(|&v| v == 0.0));
}
