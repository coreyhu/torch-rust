use crate::tensor::Tensor;

/// Sum all elements.
pub fn sum_all(a: &Tensor) -> Tensor {
    let s: f32 = a.to_vec().iter().sum();
    Tensor::scalar(s)
}

/// Mean of all elements.
pub fn mean_all(a: &Tensor) -> Tensor {
    let data = a.to_vec();
    let s: f32 = data.iter().sum();
    Tensor::scalar(s / data.len() as f32)
}

/// Sum along a specific axis, optionally keeping the dimension.
pub fn sum(a: &Tensor, dim: usize, keepdim: bool) -> Tensor {
    assert!(dim < a.ndim(), "sum dim {} out of range for ndim {}", dim, a.ndim());

    let mut out_shape: Vec<usize> = a.shape().to_vec();
    out_shape[dim] = 1;

    let out_numel: usize = out_shape.iter().product();
    let mut data = vec![0.0f32; out_numel];

    let ndim = a.ndim();
    let mut idx = vec![0usize; ndim];

    for _ in 0..a.numel() {
        // Compute output flat index (same as idx but dim-th is 0)
        let mut out_idx = idx.clone();
        out_idx[dim] = 0;
        let mut out_flat = 0;
        let out_strides = compute_contiguous_strides_for(&out_shape);
        for d in 0..ndim {
            out_flat += out_idx[d] * out_strides[d];
        }

        data[out_flat] += a.get(&idx);

        // Increment idx
        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < a.shape()[d] {
                break;
            }
            idx[d] = 0;
        }
    }

    if keepdim {
        Tensor::from_vec(data, out_shape)
    } else {
        let mut final_shape: Vec<usize> = a.shape().to_vec();
        final_shape.remove(dim);
        if final_shape.is_empty() {
            // Reducing a 1D tensor along dim 0 => scalar
            Tensor::scalar(data[0])
        } else {
            Tensor::from_vec(data, final_shape)
        }
    }
}

/// Mean along a specific axis, optionally keeping the dimension.
pub fn mean(a: &Tensor, dim: usize, keepdim: bool) -> Tensor {
    let s = sum(a, dim, keepdim);
    let count = a.shape()[dim] as f32;
    crate::ops::elementwise::mul_scalar(&s, 1.0 / count)
}

/// Max along a specific axis. Returns (values, argmax_indices).
pub fn max(a: &Tensor, dim: usize, keepdim: bool) -> (Tensor, Vec<usize>) {
    assert!(dim < a.ndim(), "max dim {} out of range for ndim {}", dim, a.ndim());

    let mut out_shape: Vec<usize> = a.shape().to_vec();
    out_shape[dim] = 1;
    let out_numel: usize = out_shape.iter().product();

    let mut max_vals = vec![f32::NEG_INFINITY; out_numel];
    let mut max_indices = vec![0usize; out_numel];

    let ndim = a.ndim();
    let out_strides = compute_contiguous_strides_for(&out_shape);
    let mut idx = vec![0usize; ndim];

    for _ in 0..a.numel() {
        let mut out_idx = idx.clone();
        out_idx[dim] = 0;
        let mut out_flat = 0;
        for d in 0..ndim {
            out_flat += out_idx[d] * out_strides[d];
        }

        let val = a.get(&idx);
        if val > max_vals[out_flat] {
            max_vals[out_flat] = val;
            max_indices[out_flat] = idx[dim];
        }

        for d in (0..ndim).rev() {
            idx[d] += 1;
            if idx[d] < a.shape()[d] {
                break;
            }
            idx[d] = 0;
        }
    }

    let values = if keepdim {
        Tensor::from_vec(max_vals, out_shape)
    } else {
        let mut final_shape: Vec<usize> = a.shape().to_vec();
        final_shape.remove(dim);
        if final_shape.is_empty() {
            Tensor::scalar(max_vals[0])
        } else {
            Tensor::from_vec(max_vals, final_shape)
        }
    };

    (values, max_indices)
}

/// Argmax along a specific axis.
pub fn argmax(a: &Tensor, dim: usize) -> Vec<usize> {
    let (_, indices) = max(a, dim, false);
    indices
}

fn compute_contiguous_strides_for(shape: &[usize]) -> Vec<usize> {
    crate::tensor::compute_contiguous_strides(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_all() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let s = sum_all(&t);
        assert_eq!(s.to_vec(), vec![10.0]);
    }

    #[test]
    fn test_mean_all() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let m = mean_all(&t);
        assert!((m.to_vec()[0] - 2.5).abs() < 1e-5);
    }

    #[test]
    fn test_sum_dim0() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let s = sum(&t, 0, false);
        assert_eq!(s.shape(), &[3]);
        assert_eq!(s.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_sum_dim1() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let s = sum(&t, 1, false);
        assert_eq!(s.shape(), &[2]);
        assert_eq!(s.to_vec(), vec![6.0, 15.0]);
    }

    #[test]
    fn test_sum_keepdim() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let s = sum(&t, 0, true);
        assert_eq!(s.shape(), &[1, 3]);
        assert_eq!(s.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_mean_dim() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let m = mean(&t, 0, false);
        assert_eq!(m.shape(), &[3]);
        assert!((m.get(&[0]) - 2.5).abs() < 1e-5);
        assert!((m.get(&[1]) - 3.5).abs() < 1e-5);
        assert!((m.get(&[2]) - 4.5).abs() < 1e-5);
    }

    #[test]
    fn test_max_dim() {
        let t = Tensor::from_vec(vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0], vec![2, 3]);
        let (vals, indices) = max(&t, 1, false);
        assert_eq!(vals.shape(), &[2]);
        assert_eq!(vals.to_vec(), vec![5.0, 6.0]);
        assert_eq!(indices, vec![1, 2]);
    }
}
