use crate::tensor::Tensor;
use crate::ops::broadcast::{broadcast_shape, broadcast_index};

/// Helper: apply a binary op element-wise with broadcasting.
fn binary_op(a: &Tensor, b: &Tensor, op: fn(f32, f32) -> f32) -> Tensor {
    let out_shape = broadcast_shape(a.shape(), b.shape());
    let out_numel: usize = out_shape.iter().product();

    let a_offset = out_shape.len() - a.ndim();
    let b_offset = out_shape.len() - b.ndim();

    let mut data = Vec::with_capacity(out_numel);
    let mut out_idx = vec![0usize; out_shape.len()];

    for _ in 0..out_numel {
        let a_idx = broadcast_index(&out_idx, a.shape(), a_offset);
        let b_idx = broadcast_index(&out_idx, b.shape(), b_offset);
        let va = if a.ndim() == 0 {
            a.storage.data[a.storage_offset]
        } else {
            a.get(&a_idx)
        };
        let vb = if b.ndim() == 0 {
            b.storage.data[b.storage_offset]
        } else {
            b.get(&b_idx)
        };
        data.push(op(va, vb));

        // Increment multi-dim index
        for d in (0..out_shape.len()).rev() {
            out_idx[d] += 1;
            if out_idx[d] < out_shape[d] {
                break;
            }
            out_idx[d] = 0;
        }
    }

    Tensor::from_vec(data, out_shape)
}

/// Helper: apply a unary op element-wise.
fn unary_op(a: &Tensor, op: impl Fn(f32) -> f32) -> Tensor {
    let data: Vec<f32> = a.to_vec().into_iter().map(op).collect();
    Tensor::from_vec(data, a.shape().to_vec())
}

// ── Binary ops ─────────────────────────────────────────────────

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x + y)
}

pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x - y)
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x * y)
}

pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x / y)
}

pub fn pow_tensor(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x.powf(y))
}

pub fn maximum(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x.max(y))
}

pub fn minimum(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| x.min(y))
}

pub fn eq_tensor(a: &Tensor, b: &Tensor) -> Tensor {
    binary_op(a, b, |x, y| if (x - y).abs() < 1e-7 { 1.0 } else { 0.0 })
}

// ── Unary ops ──────────────────────────────────────────────────

pub fn neg(a: &Tensor) -> Tensor {
    unary_op(a, |x| -x)
}

pub fn exp(a: &Tensor) -> Tensor {
    unary_op(a, |x| x.exp())
}

pub fn log(a: &Tensor) -> Tensor {
    unary_op(a, |x| x.ln())
}

pub fn sqrt(a: &Tensor) -> Tensor {
    unary_op(a, |x| x.sqrt())
}

pub fn abs(a: &Tensor) -> Tensor {
    unary_op(a, |x| x.abs())
}

pub fn relu(a: &Tensor) -> Tensor {
    unary_op(a, |x| x.max(0.0))
}

pub fn sigmoid(a: &Tensor) -> Tensor {
    unary_op(a, |x| 1.0 / (1.0 + (-x).exp()))
}

pub fn tanh_tensor(a: &Tensor) -> Tensor {
    unary_op(a, |x| x.tanh())
}

/// Scalar addition: tensor + scalar.
pub fn add_scalar(a: &Tensor, s: f32) -> Tensor {
    unary_op(a, move |x| x + s)
}

/// Scalar multiplication: tensor * scalar.
pub fn mul_scalar(a: &Tensor, s: f32) -> Tensor {
    unary_op(a, move |x| x * s)
}

/// Power with scalar exponent.
pub fn pow_scalar(a: &Tensor, p: f32) -> Tensor {
    unary_op(a, move |x| x.powf(p))
}

// ── In-place ops ───────────────────────────────────────────────

impl Tensor {
    /// In-place add: self += other (element-wise, must be same shape).
    /// This creates new storage (since storage is Arc-shared, true in-place
    /// would require Arc::make_mut or unique ownership).
    pub fn add_(&mut self, other: &Tensor) {
        let result = add(self, other);
        *self = result;
    }

    /// In-place mul: self *= other.
    pub fn mul_(&mut self, other: &Tensor) {
        let result = mul(self, other);
        *self = result;
    }

    /// In-place scalar add.
    pub fn add_scalar_(&mut self, s: f32) {
        let result = add_scalar(self, s);
        *self = result;
    }

    /// In-place scalar mul.
    pub fn mul_scalar_(&mut self, s: f32) {
        let result = mul_scalar(self, s);
        *self = result;
    }

    /// Set all elements to the given value.
    pub fn fill_(&mut self, value: f32) {
        let numel = self.numel();
        *self = Tensor::full(self.shape.clone(), value);
        let _ = numel; // suppress unused warning
    }

    /// Zero out all elements.
    pub fn zero_(&mut self) {
        self.fill_(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], vec![3]);
        let c = add(&a, &b);
        assert_eq!(c.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_mul() {
        let a = Tensor::from_vec(vec![2.0, 3.0], vec![2]);
        let b = Tensor::from_vec(vec![4.0, 5.0], vec![2]);
        let c = mul(&a, &b);
        assert_eq!(c.to_vec(), vec![8.0, 15.0]);
    }

    #[test]
    fn test_broadcast_add() {
        // [2, 3] + [3] -> [2, 3]
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0], vec![3]);
        let c = add(&a, &b);
        assert_eq!(c.shape(), &[2, 3]);
        assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    }

    #[test]
    fn test_broadcast_scalar() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::scalar(10.0);
        let c = add(&a, &b);
        assert_eq!(c.to_vec(), vec![11.0, 12.0, 13.0]);
    }

    #[test]
    fn test_neg() {
        let a = Tensor::from_vec(vec![1.0, -2.0, 3.0], vec![3]);
        let b = neg(&a);
        assert_eq!(b.to_vec(), vec![-1.0, 2.0, -3.0]);
    }

    #[test]
    fn test_relu() {
        let a = Tensor::from_vec(vec![-1.0, 0.0, 1.0, 2.0], vec![4]);
        let b = relu(&a);
        assert_eq!(b.to_vec(), vec![0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_exp_log() {
        let a = Tensor::from_vec(vec![0.0, 1.0], vec![2]);
        let e = exp(&a);
        assert!((e.get(&[0]) - 1.0).abs() < 1e-5);
        assert!((e.get(&[1]) - std::f32::consts::E).abs() < 1e-4);

        let l = log(&e);
        assert!((l.get(&[0]) - 0.0).abs() < 1e-5);
        assert!((l.get(&[1]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_in_place_add() {
        let mut a = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0], vec![3]);
        a.add_(&b);
        assert_eq!(a.to_vec(), vec![11.0, 22.0, 33.0]);
    }
}
