//! Tensor operations: element-wise, reductions, matmul, broadcasting.

use crate::tensor::Tensor;

// ── Broadcasting ───────────────────────────────────────────────────

/// Compute the broadcast shape of two shapes, following NumPy rules.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let ndim = a.len().max(b.len());
    let mut result = vec![0usize; ndim];
    for i in 0..ndim {
        let da = if i < ndim - a.len() { 1 } else { a[i - (ndim - a.len())] };
        let db = if i < ndim - b.len() { 1 } else { b[i - (ndim - b.len())] };
        assert!(
            da == db || da == 1 || db == 1,
            "shapes {:?} and {:?} are not broadcastable",
            a, b
        );
        result[i] = da.max(db);
    }
    result
}

/// Broadcast a tensor to the given shape.
pub fn broadcast_to(tensor: &Tensor, target_shape: &[usize]) -> Tensor {
    let src_ndim = tensor.ndim();
    let tgt_ndim = target_shape.len();
    assert!(tgt_ndim >= src_ndim, "cannot broadcast to fewer dimensions");

    let mut new_strides = vec![0usize; tgt_ndim];
    let pad = tgt_ndim - src_ndim;

    for i in 0..tgt_ndim {
        if i < pad {
            // Padded dimension: stride 0, size will be from target
            new_strides[i] = 0;
        } else {
            let src_dim = i - pad;
            let src_size = tensor.shape()[src_dim];
            let tgt_size = target_shape[i];
            if src_size == tgt_size {
                new_strides[i] = tensor.strides()[src_dim];
            } else if src_size == 1 {
                new_strides[i] = 0; // broadcast: stride 0
            } else {
                panic!(
                    "cannot broadcast dim {} from {} to {}",
                    i, src_size, tgt_size
                );
            }
        }
    }

    Tensor {
        storage: tensor.storage.clone(),
        shape: target_shape.to_vec(),
        strides: new_strides,
        storage_offset: tensor.storage_offset,
    }
}

// ── Element-wise binary ops ────────────────────────────────────────

fn elementwise_binary(a: &Tensor, b: &Tensor, op: fn(f32, f32) -> f32) -> Tensor {
    let out_shape = broadcast_shape(a.shape(), b.shape());
    let a_bc = broadcast_to(a, &out_shape);
    let b_bc = broadcast_to(b, &out_shape);
    let n: usize = out_shape.iter().product();
    let ndim = out_shape.len();

    let mut result = Vec::with_capacity(n);
    let mut indices = vec![0usize; ndim];

    for _ in 0..n {
        let av = a_bc.get(&indices);
        let bv = b_bc.get(&indices);
        result.push(op(av, bv));
        // increment indices
        for d in (0..ndim).rev() {
            indices[d] += 1;
            if indices[d] < out_shape[d] {
                break;
            }
            indices[d] = 0;
        }
    }

    Tensor::from_data(result, out_shape)
}

/// Element-wise addition.
pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    elementwise_binary(a, b, |x, y| x + y)
}

/// Element-wise subtraction.
pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    elementwise_binary(a, b, |x, y| x - y)
}

/// Element-wise multiplication.
pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    elementwise_binary(a, b, |x, y| x * y)
}

/// Element-wise division.
pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    elementwise_binary(a, b, |x, y| x / y)
}

/// Element-wise power.
pub fn pow(base: &Tensor, exp: &Tensor) -> Tensor {
    elementwise_binary(base, exp, |x, y| x.powf(y))
}

/// Element-wise maximum.
pub fn maximum(a: &Tensor, b: &Tensor) -> Tensor {
    elementwise_binary(a, b, |x, y| x.max(y))
}

// ── Scalar ops ─────────────────────────────────────────────────────

/// Add a scalar to every element.
pub fn add_scalar(a: &Tensor, s: f32) -> Tensor {
    let data = a.to_vec();
    let result: Vec<f32> = data.iter().map(|&x| x + s).collect();
    Tensor::from_data(result, a.shape().to_vec())
}

/// Multiply every element by a scalar.
pub fn mul_scalar(a: &Tensor, s: f32) -> Tensor {
    let data = a.to_vec();
    let result: Vec<f32> = data.iter().map(|&x| x * s).collect();
    Tensor::from_data(result, a.shape().to_vec())
}

// ── Element-wise unary ops ─────────────────────────────────────────

fn elementwise_unary(a: &Tensor, op: fn(f32) -> f32) -> Tensor {
    let data = a.to_vec();
    let result: Vec<f32> = data.iter().map(|&x| op(x)).collect();
    Tensor::from_data(result, a.shape().to_vec())
}

/// Negate every element.
pub fn neg(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| -x)
}

/// Element-wise exponential.
pub fn exp(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| x.exp())
}

/// Element-wise natural logarithm.
pub fn log(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| x.ln())
}

/// Element-wise ReLU.
pub fn relu(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| x.max(0.0))
}

/// Element-wise sigmoid.
pub fn sigmoid(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| 1.0 / (1.0 + (-x).exp()))
}

/// Element-wise tanh.
pub fn tanh(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| x.tanh())
}

/// Element-wise absolute value.
pub fn abs(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| x.abs())
}

/// Element-wise square root.
pub fn sqrt(a: &Tensor) -> Tensor {
    elementwise_unary(a, |x| x.sqrt())
}

// ── In-place ops ───────────────────────────────────────────────────

/// In-place addition: self += other (with broadcasting).
pub fn add_(target: &mut Tensor, other: &Tensor) {
    let out_shape = broadcast_shape(target.shape(), other.shape());
    assert_eq!(
        out_shape,
        target.shape(),
        "in-place op: result shape must match target shape"
    );
    let other_bc = broadcast_to(other, &out_shape);
    let n = target.numel();
    let ndim = target.ndim();
    let mut indices = vec![0usize; ndim];
    let storage = std::sync::Arc::make_mut(&mut target.storage);
    for _ in 0..n {
        let offset = {
            let mut o = target.storage_offset;
            for (i, &idx) in indices.iter().enumerate() {
                o += idx * target.strides[i];
            }
            o
        };
        storage[offset] += other_bc.get(&indices);
        for d in (0..ndim).rev() {
            indices[d] += 1;
            if indices[d] < out_shape[d] {
                break;
            }
            indices[d] = 0;
        }
    }
}

/// In-place multiplication: self *= scalar.
pub fn mul_scalar_(target: &mut Tensor, s: f32) {
    let n = target.numel();
    let ndim = target.ndim();
    let mut indices = vec![0usize; ndim];
    let storage = std::sync::Arc::make_mut(&mut target.storage);
    for _ in 0..n {
        let offset = {
            let mut o = target.storage_offset;
            for (i, &idx) in indices.iter().enumerate() {
                o += idx * target.strides[i];
            }
            o
        };
        storage[offset] *= s;
        for d in (0..ndim).rev() {
            indices[d] += 1;
            if indices[d] < target.shape[d] {
                break;
            }
            indices[d] = 0;
        }
    }
}

/// In-place subtraction: self -= other (with broadcasting).
pub fn sub_(target: &mut Tensor, other: &Tensor) {
    let neg_other = neg(other);
    add_(target, &neg_other);
}

// ── Reduction ops ──────────────────────────────────────────────────

/// Sum all elements, returning a scalar (1-element) tensor.
pub fn sum(a: &Tensor) -> Tensor {
    let s: f32 = a.to_vec().iter().sum();
    Tensor::from_data(vec![s], vec![1])
}

/// Sum along a specific dimension.
pub fn sum_dim(a: &Tensor, dim: usize, keepdim: bool) -> Tensor {
    assert!(dim < a.ndim(), "dim out of range");
    let shape = a.shape();
    let dim_size = shape[dim];

    // Build output shape
    let mut out_shape: Vec<usize> = shape.to_vec();
    out_shape[dim] = 1;

    let out_numel: usize = out_shape.iter().product();
    let ndim = a.ndim();
    let mut result = vec![0.0f32; out_numel];

    let mut indices = vec![0usize; ndim];
    for out_idx in 0..out_numel {
        // Compute indices for the output position
        let mut remaining = out_idx;
        let out_strides = Tensor::contiguous_strides(&out_shape);
        for d in 0..ndim {
            indices[d] = remaining / out_strides[d];
            remaining %= out_strides[d];
        }

        let mut s = 0.0f32;
        for k in 0..dim_size {
            indices[dim] = k;
            s += a.get(&indices);
        }
        result[out_idx] = s;
    }

    if keepdim {
        Tensor::from_data(result, out_shape)
    } else {
        let mut squeezed_shape: Vec<usize> = shape.to_vec();
        squeezed_shape.remove(dim);
        if squeezed_shape.is_empty() {
            squeezed_shape.push(1);
        }
        Tensor::from_data(result, squeezed_shape)
    }
}

/// Mean of all elements, returning a scalar tensor.
pub fn mean(a: &Tensor) -> Tensor {
    let s: f32 = a.to_vec().iter().sum();
    let n = a.numel() as f32;
    Tensor::from_data(vec![s / n], vec![1])
}

/// Mean along a specific dimension.
pub fn mean_dim(a: &Tensor, dim: usize, keepdim: bool) -> Tensor {
    let dim_size = a.shape()[dim] as f32;
    let s = sum_dim(a, dim, keepdim);
    mul_scalar(&s, 1.0 / dim_size)
}

/// Argmax along a dimension. Returns indices as f32 tensor.
pub fn argmax(a: &Tensor, dim: usize) -> Tensor {
    assert!(dim < a.ndim(), "dim out of range");
    let shape = a.shape();
    let dim_size = shape[dim];

    let mut out_shape: Vec<usize> = shape.to_vec();
    out_shape.remove(dim);
    if out_shape.is_empty() {
        out_shape.push(1);
    }

    let out_numel: usize = out_shape.iter().product();
    let ndim = a.ndim();
    let mut result = vec![0.0f32; out_numel];

    let mut outer_indices = vec![0usize; ndim];
    let out_strides = Tensor::contiguous_strides(&out_shape);

    for out_idx in 0..out_numel {
        // Decode output index
        let mut remaining = out_idx;
        let mut oi = 0;
        for d in 0..ndim {
            if d == dim {
                outer_indices[d] = 0;
                continue;
            }
            outer_indices[d] = remaining / out_strides[oi];
            remaining %= out_strides[oi];
            oi += 1;
        }

        let mut max_val = f32::NEG_INFINITY;
        let mut max_idx = 0usize;
        for k in 0..dim_size {
            outer_indices[dim] = k;
            let v = a.get(&outer_indices);
            if v > max_val {
                max_val = v;
                max_idx = k;
            }
        }
        result[out_idx] = max_idx as f32;
    }

    Tensor::from_data(result, out_shape)
}

// ── Matrix multiplication ──────────────────────────────────────────

/// Matrix multiplication of two 2-D tensors: (M, K) x (K, N) -> (M, N).
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.ndim(), 2, "matmul requires 2-D tensors");
    assert_eq!(b.ndim(), 2, "matmul requires 2-D tensors");
    let m = a.shape()[0];
    let k = a.shape()[1];
    assert_eq!(
        b.shape()[0],
        k,
        "matmul dimension mismatch: ({}, {}) x ({}, {})",
        m, k, b.shape()[0], b.shape()[1]
    );
    let n = b.shape()[1];

    let mut result = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += a.get(&[i, p]) * b.get(&[p, j]);
            }
            result[i * n + j] = s;
        }
    }

    Tensor::from_data(result, vec![m, n])
}

/// Matrix-vector multiplication: (M, K) x (K,) -> (M,).
pub fn mv(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.ndim(), 2, "mv requires a 2-D matrix");
    assert_eq!(b.ndim(), 1, "mv requires a 1-D vector");
    let m = a.shape()[0];
    let k = a.shape()[1];
    assert_eq!(b.shape()[0], k, "mv dimension mismatch");

    let mut result = vec![0.0f32; m];
    for i in 0..m {
        let mut s = 0.0f32;
        for p in 0..k {
            s += a.get(&[i, p]) * b.get(&[p]);
        }
        result[i] = s;
    }
    Tensor::from_data(result, vec![m])
}

// ── Comparison ops ─────────────────────────────────────────────────

/// Element-wise equality comparison. Returns f32 tensor (1.0 = true, 0.0 = false).
pub fn eq(a: &Tensor, b: &Tensor) -> Tensor {
    elementwise_binary(a, b, |x, y| if (x - y).abs() < 1e-6 { 1.0 } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::from_data(vec![4.0, 5.0, 6.0], vec![3]);
        let c = add(&a, &b);
        assert_eq!(c.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_sub() {
        let a = Tensor::from_data(vec![4.0, 5.0, 6.0], vec![3]);
        let b = Tensor::from_data(vec![1.0, 2.0, 3.0], vec![3]);
        let c = sub(&a, &b);
        assert_eq!(c.to_vec(), vec![3.0, 3.0, 3.0]);
    }

    #[test]
    fn test_mul() {
        let a = Tensor::from_data(vec![2.0, 3.0], vec![2]);
        let b = Tensor::from_data(vec![4.0, 5.0], vec![2]);
        let c = mul(&a, &b);
        assert_eq!(c.to_vec(), vec![8.0, 15.0]);
    }

    #[test]
    fn test_neg() {
        let a = Tensor::from_data(vec![1.0, -2.0, 3.0], vec![3]);
        let b = neg(&a);
        assert_eq!(b.to_vec(), vec![-1.0, 2.0, -3.0]);
    }

    #[test]
    fn test_exp_log() {
        let a = Tensor::from_data(vec![0.0, 1.0], vec![2]);
        let e = exp(&a);
        assert!((e.get(&[0]) - 1.0).abs() < 1e-6);
        assert!((e.get(&[1]) - std::f32::consts::E).abs() < 1e-5);

        let l = log(&e);
        assert!((l.get(&[0]) - 0.0).abs() < 1e-6);
        assert!((l.get(&[1]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_relu() {
        let a = Tensor::from_data(vec![-2.0, -1.0, 0.0, 1.0, 2.0], vec![5]);
        let r = relu(&a);
        assert_eq!(r.to_vec(), vec![0.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_sum() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let s = sum(&a);
        assert_eq!(s.to_vec(), vec![10.0]);
    }

    #[test]
    fn test_sum_dim() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        // Sum along dim 0: [1+4, 2+5, 3+6] = [5, 7, 9]
        let s0 = sum_dim(&a, 0, false);
        assert_eq!(s0.shape(), &[3]);
        assert_eq!(s0.to_vec(), vec![5.0, 7.0, 9.0]);
        // Sum along dim 1: [1+2+3, 4+5+6] = [6, 15]
        let s1 = sum_dim(&a, 1, false);
        assert_eq!(s1.shape(), &[2]);
        assert_eq!(s1.to_vec(), vec![6.0, 15.0]);
    }

    #[test]
    fn test_mean() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        let m = mean(&a);
        assert!((m.get(&[0]) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn test_matmul() {
        // [1 2] x [5 6] = [1*5+2*7  1*6+2*8] = [19 22]
        // [3 4]   [7 8]   [3*5+4*7  3*6+4*8]   [43 50]
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = Tensor::from_data(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        let c = matmul(&a, &b);
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_matmul_non_square() {
        // (2, 3) x (3, 2) = (2, 2)
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_data(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]);
        let c = matmul(&a, &b);
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_matmul_with_transposed() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_data(vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0], vec![2, 3]);
        let bt = b.t(); // (3, 2)
        let c = matmul(&a, &bt);
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_broadcasting_add() {
        // (2, 3) + (3,) -> (2, 3)
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_data(vec![10.0, 20.0, 30.0], vec![3]);
        let c = add(&a, &b);
        assert_eq!(c.shape(), &[2, 3]);
        assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    }

    #[test]
    fn test_broadcasting_mul_column() {
        // (2, 3) * (2, 1) -> (2, 3)
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_data(vec![10.0, 100.0], vec![2, 1]);
        let c = mul(&a, &b);
        assert_eq!(c.shape(), &[2, 3]);
        assert_eq!(c.to_vec(), vec![10.0, 20.0, 30.0, 400.0, 500.0, 600.0]);
    }

    #[test]
    fn test_inplace_add() {
        let mut a = Tensor::from_data(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::from_data(vec![10.0, 20.0, 30.0], vec![3]);
        add_(&mut a, &b);
        assert_eq!(a.to_vec(), vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn test_argmax() {
        let a = Tensor::from_data(vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0], vec![2, 3]);
        let idx = argmax(&a, 1);
        assert_eq!(idx.shape(), &[2]);
        assert_eq!(idx.to_vec(), vec![1.0, 2.0]); // max at col 1 and col 2
    }

    #[test]
    fn test_scalar_ops() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], vec![3]);
        let b = add_scalar(&a, 10.0);
        assert_eq!(b.to_vec(), vec![11.0, 12.0, 13.0]);
        let c = mul_scalar(&a, 2.0);
        assert_eq!(c.to_vec(), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_eq() {
        let a = Tensor::from_data(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::from_data(vec![1.0, 5.0, 3.0], vec![3]);
        let c = eq(&a, &b);
        assert_eq!(c.to_vec(), vec![1.0, 0.0, 1.0]);
    }
}
