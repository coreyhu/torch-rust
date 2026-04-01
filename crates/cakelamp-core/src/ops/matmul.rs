use crate::tensor::Tensor;

/// Matrix multiplication: (M, K) × (K, N) -> (M, N).
/// Supports batched matmul: (..., M, K) × (..., K, N) -> (..., M, N).
pub fn mm(a: &Tensor, b: &Tensor) -> Tensor {
    assert!(a.ndim() >= 2, "mm requires at least 2D tensors, got {}D", a.ndim());
    assert!(b.ndim() >= 2, "mm requires at least 2D tensors, got {}D", b.ndim());

    let a_shape = a.shape();
    let b_shape = b.shape();

    let m = a_shape[a.ndim() - 2];
    let k = a_shape[a.ndim() - 1];
    let k2 = b_shape[b.ndim() - 2];
    let n = b_shape[b.ndim() - 1];

    assert_eq!(k, k2, "mm: inner dimensions must match: {} vs {}", k, k2);

    if a.ndim() == 2 && b.ndim() == 2 {
        // Simple 2D matmul
        return mm_2d(a, b, m, k, n);
    }

    // Batched matmul
    let a_batch = &a_shape[..a.ndim() - 2];
    let b_batch = &b_shape[..b.ndim() - 2];

    // Broadcast batch dimensions
    let batch_shape = crate::ops::broadcast::broadcast_shape(a_batch, b_batch);
    let batch_numel: usize = batch_shape.iter().product::<usize>().max(1);

    let mut out_shape = batch_shape.clone();
    out_shape.push(m);
    out_shape.push(n);

    let mut out_data = Vec::with_capacity(batch_numel * m * n);

    // Iterate over batch dimensions
    let batch_ndim = batch_shape.len();
    let mut batch_idx = vec![0usize; batch_ndim];

    for _ in 0..batch_numel {
        // Map batch_idx to a's and b's batch indices
        let a_batch_idx = map_batch_index(&batch_idx, a_batch, batch_ndim);
        let b_batch_idx = map_batch_index(&batch_idx, b_batch, batch_ndim);

        // Do the MxK @ KxN multiply for this batch element
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let mut a_idx = a_batch_idx.clone();
                    a_idx.push(i);
                    a_idx.push(p);
                    let mut b_idx = b_batch_idx.clone();
                    b_idx.push(p);
                    b_idx.push(j);
                    acc += a.get(&a_idx) * b.get(&b_idx);
                }
                out_data.push(acc);
            }
        }

        // Increment batch index
        for d in (0..batch_ndim).rev() {
            batch_idx[d] += 1;
            if batch_idx[d] < batch_shape[d] {
                break;
            }
            batch_idx[d] = 0;
        }
    }

    Tensor::from_vec(out_data, out_shape)
}

/// Simple 2D matrix multiply.
fn mm_2d(a: &Tensor, b: &Tensor, m: usize, k: usize, n: usize) -> Tensor {
    let mut data = vec![0.0f32; m * n];

    for i in 0..m {
        for p in 0..k {
            let a_val = a.get(&[i, p]);
            for j in 0..n {
                data[i * n + j] += a_val * b.get(&[p, j]);
            }
        }
    }

    Tensor::from_vec(data, vec![m, n])
}

fn map_batch_index(out_idx: &[usize], tensor_batch: &[usize], out_ndim: usize) -> Vec<usize> {
    let offset = out_ndim - tensor_batch.len();
    let mut idx = Vec::with_capacity(tensor_batch.len());
    for (i, &s) in tensor_batch.iter().enumerate() {
        let oi = out_idx[i + offset];
        if s == 1 {
            idx.push(0);
        } else {
            idx.push(oi);
        }
    }
    idx
}

/// Matrix-vector multiplication: (M, K) × (K,) -> (M,)
pub fn mv(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.ndim(), 2, "mv: first arg must be 2D");
    assert_eq!(b.ndim(), 1, "mv: second arg must be 1D");
    let m = a.shape()[0];
    let k = a.shape()[1];
    assert_eq!(k, b.shape()[0], "mv: inner dimensions must match");

    let mut data = vec![0.0f32; m];
    for i in 0..m {
        let mut acc = 0.0f32;
        for j in 0..k {
            acc += a.get(&[i, j]) * b.get(&[j]);
        }
        data[i] = acc;
    }
    Tensor::from_vec(data, vec![m])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mm_2d() {
        // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        let c = mm(&a, &b);
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_mm_non_square() {
        // (2,3) @ (3,2) = (2,2)
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let c = mm(&a, &b);
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.to_vec(), vec![22.0, 28.0, 49.0, 64.0]);
    }

    #[test]
    fn test_mm_transposed() {
        // Test matmul with a transposed input (non-contiguous)
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let at = a.t(); // (3, 2)
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let c = mm(&at, &b); // (3,2) @ (2,3) = (3,3)
        assert_eq!(c.shape(), &[3, 3]);
    }

    #[test]
    fn test_mv() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let c = mv(&a, &b);
        assert_eq!(c.shape(), &[2]);
        assert_eq!(c.to_vec(), vec![14.0, 32.0]);
    }

    #[test]
    fn test_mm_identity() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let eye = Tensor::eye(2);
        let c = mm(&a, &eye);
        assert_eq!(c.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_batched_mm() {
        // (2, 2, 3) @ (2, 3, 2) -> (2, 2, 2)
        let a = Tensor::from_vec(
            (1..=12).map(|x| x as f32).collect(),
            vec![2, 2, 3],
        );
        let b = Tensor::from_vec(
            (1..=12).map(|x| x as f32).collect(),
            vec![2, 3, 2],
        );
        let c = mm(&a, &b);
        assert_eq!(c.shape(), &[2, 2, 2]);
    }
}
