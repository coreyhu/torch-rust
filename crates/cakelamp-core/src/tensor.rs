use std::fmt;
use std::sync::Arc;

/// Shared storage for tensor data (f32 only).
#[derive(Debug, Clone)]
pub struct Storage {
    pub data: Arc<Vec<f32>>,
}

impl Storage {
    pub fn new(data: Vec<f32>) -> Self {
        Storage {
            data: Arc::new(data),
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// A multi-dimensional tensor backed by a flat Vec<f32>.
///
/// Element at index (i0, i1, ..., in) is at:
///   storage[storage_offset + i0*stride[0] + i1*stride[1] + ... + in*stride[n]]
///
/// Views (transpose, reshape) share storage and just change strides/offset.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub(crate) storage: Storage,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) storage_offset: usize,
}

impl Tensor {
    // ── Construction ──────────────────────────────────────────────

    /// Create a tensor from raw data, shape, strides, and offset.
    pub fn from_raw(data: Vec<f32>, shape: Vec<usize>, strides: Vec<usize>, offset: usize) -> Self {
        Tensor {
            storage: Storage::new(data),
            shape,
            strides,
            storage_offset: offset,
        }
    }

    /// Create a tensor from a flat vec and a shape. Computes contiguous (row-major) strides.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            numel,
            "data length {} != shape product {}",
            data.len(),
            numel
        );
        let strides = compute_contiguous_strides(&shape);
        Tensor {
            storage: Storage::new(data),
            shape,
            strides,
            storage_offset: 0,
        }
    }

    /// Scalar tensor (0-dim).
    pub fn scalar(value: f32) -> Self {
        Tensor::from_vec(vec![value], vec![])
    }

    /// All zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Tensor::from_vec(vec![0.0; numel], shape)
    }

    /// All ones.
    pub fn ones(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Tensor::from_vec(vec![1.0; numel], shape)
    }

    /// Fill with a constant.
    pub fn full(shape: Vec<usize>, value: f32) -> Self {
        let numel: usize = shape.iter().product();
        Tensor::from_vec(vec![value; numel], shape)
    }

    /// Uniform random in [0, 1).
    pub fn rand(shape: Vec<usize>) -> Self {
        use rand::Rng;
        let numel: usize = shape.iter().product();
        let mut rng = rand::thread_rng();
        let data: Vec<f32> = (0..numel).map(|_| rng.gen::<f32>()).collect();
        Tensor::from_vec(data, shape)
    }

    /// Standard normal random.
    pub fn randn(shape: Vec<usize>) -> Self {
        use rand::Rng;
        let numel: usize = shape.iter().product();
        let mut rng = rand::thread_rng();
        // Box-Muller transform
        let data: Vec<f32> = (0..numel)
            .map(|_| {
                let u1: f64 = rng.gen::<f64>().max(1e-10);
                let u2: f64 = rng.gen::<f64>();
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect();
        Tensor::from_vec(data, shape)
    }

    /// Create an identity matrix of size n×n.
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0f32; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Tensor::from_vec(data, vec![n, n])
    }

    /// Arange [start, end) with step.
    pub fn arange(start: f32, end: f32, step: f32) -> Self {
        let mut data = Vec::new();
        let mut v = start;
        while v < end {
            data.push(v);
            v += step;
        }
        let len = data.len();
        Tensor::from_vec(data, vec![len])
    }

    // ── Accessors ─────────────────────────────────────────────────

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn storage_offset(&self) -> usize {
        self.storage_offset
    }

    /// Check if the tensor has contiguous (row-major C) layout.
    pub fn is_contiguous(&self) -> bool {
        let expected = compute_contiguous_strides(&self.shape);
        self.strides == expected
    }

    /// Get a single element by multi-dimensional index.
    pub fn get(&self, idx: &[usize]) -> f32 {
        assert_eq!(idx.len(), self.ndim(), "index dims != tensor dims");
        let mut offset = self.storage_offset;
        for (i, &ix) in idx.iter().enumerate() {
            assert!(ix < self.shape[i], "index {} out of bounds for dim {} (size {})", ix, i, self.shape[i]);
            offset += ix * self.strides[i];
        }
        self.storage.data[offset]
    }

    /// Get the flat index into storage for a multi-dimensional index.
    fn flat_index(&self, idx: &[usize]) -> usize {
        let mut offset = self.storage_offset;
        for (i, &ix) in idx.iter().enumerate() {
            offset += ix * self.strides[i];
        }
        offset
    }

    /// Return all data as a flat contiguous Vec<f32>.
    pub fn to_vec(&self) -> Vec<f32> {
        if self.ndim() == 0 {
            return vec![self.storage.data[self.storage_offset]];
        }
        let numel = self.numel();
        let mut result = Vec::with_capacity(numel);
        let mut idx = vec![0usize; self.ndim()];
        for _ in 0..numel {
            result.push(self.storage.data[self.flat_index(&idx)]);
            // increment index (last dim fastest)
            for d in (0..self.ndim()).rev() {
                idx[d] += 1;
                if idx[d] < self.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        result
    }

    /// Return a contiguous copy of this tensor.
    pub fn contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            return self.clone();
        }
        let data = self.to_vec();
        Tensor::from_vec(data, self.shape.clone())
    }

    // ── View operations (share storage) ───────────────────────────

    /// Reshape the tensor (must be contiguous or compatible strides).
    pub fn reshape(&self, new_shape: Vec<usize>) -> Tensor {
        let new_numel: usize = new_shape.iter().product();
        assert_eq!(
            self.numel(),
            new_numel,
            "reshape: old numel {} != new numel {}",
            self.numel(),
            new_numel
        );
        // If contiguous, just change shape/strides (view)
        if self.is_contiguous() {
            let strides = compute_contiguous_strides(&new_shape);
            Tensor {
                storage: self.storage.clone(),
                shape: new_shape,
                strides,
                storage_offset: self.storage_offset,
            }
        } else {
            // Must copy
            let data = self.to_vec();
            Tensor::from_vec(data, new_shape)
        }
    }

    /// Transpose two dimensions (returns a view).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Tensor {
        assert!(dim0 < self.ndim() && dim1 < self.ndim());
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Tensor {
            storage: self.storage.clone(),
            shape,
            strides,
            storage_offset: self.storage_offset,
        }
    }

    /// Transpose a 2D tensor (convenience, returns a view).
    pub fn t(&self) -> Tensor {
        assert_eq!(self.ndim(), 2, "t() requires 2D tensor");
        self.transpose(0, 1)
    }

    /// Unsqueeze: insert a dimension of size 1 at the given position.
    pub fn unsqueeze(&self, dim: usize) -> Tensor {
        assert!(dim <= self.ndim(), "unsqueeze dim out of range");
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        // stride for a size-1 dim doesn't matter for indexing, use 0 or neighbour stride
        let s = if dim < self.strides.len() {
            self.strides[dim]
        } else if !self.strides.is_empty() {
            1
        } else {
            1
        };
        shape.insert(dim, 1);
        strides.insert(dim, s);
        Tensor {
            storage: self.storage.clone(),
            shape,
            strides,
            storage_offset: self.storage_offset,
        }
    }

    /// Squeeze: remove all dimensions of size 1 (or a specific dim).
    pub fn squeeze(&self, dim: Option<usize>) -> Tensor {
        let mut shape = Vec::new();
        let mut strides = Vec::new();
        for (i, (&s, &st)) in self.shape.iter().zip(self.strides.iter()).enumerate() {
            match dim {
                Some(d) if i == d && s == 1 => continue,
                Some(_) => {
                    shape.push(s);
                    strides.push(st);
                }
                None if s == 1 => continue,
                None => {
                    shape.push(s);
                    strides.push(st);
                }
            }
        }
        Tensor {
            storage: self.storage.clone(),
            shape,
            strides,
            storage_offset: self.storage_offset,
        }
    }
}

/// Compute contiguous (row-major) strides for a given shape.
pub fn compute_contiguous_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return vec![];
    }
    let mut strides = vec![0usize; shape.len()];
    strides[shape.len() - 1] = 1;
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.to_vec();
        write!(f, "Tensor(shape={:?}, data={:?})", self.shape, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_vec() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.strides(), &[3, 1]);
        assert_eq!(t.numel(), 6);
        assert!(t.is_contiguous());
    }

    #[test]
    fn test_get() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_eq!(t.get(&[0, 0]), 1.0);
        assert_eq!(t.get(&[0, 2]), 3.0);
        assert_eq!(t.get(&[1, 0]), 4.0);
        assert_eq!(t.get(&[1, 2]), 6.0);
    }

    #[test]
    fn test_zeros_ones() {
        let z = Tensor::zeros(vec![2, 3]);
        assert_eq!(z.to_vec(), vec![0.0; 6]);
        let o = Tensor::ones(vec![3, 2]);
        assert_eq!(o.to_vec(), vec![1.0; 6]);
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let r = t.reshape(vec![3, 2]);
        assert_eq!(r.shape(), &[3, 2]);
        assert_eq!(r.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_transpose() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let tr = t.t();
        assert_eq!(tr.shape(), &[3, 2]);
        assert!(!tr.is_contiguous());
        assert_eq!(tr.get(&[0, 0]), 1.0);
        assert_eq!(tr.get(&[1, 0]), 2.0);
        assert_eq!(tr.get(&[0, 1]), 4.0);
        assert_eq!(tr.get(&[2, 1]), 6.0);
    }

    #[test]
    fn test_contiguous() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let tr = t.t();
        let c = tr.contiguous();
        assert!(c.is_contiguous());
        assert_eq!(c.shape(), &[3, 2]);
        assert_eq!(c.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_scalar() {
        let s = Tensor::scalar(3.14);
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.numel(), 1);
        assert_eq!(s.to_vec(), vec![3.14]);
    }

    #[test]
    fn test_unsqueeze_squeeze() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let u = t.unsqueeze(0);
        assert_eq!(u.shape(), &[1, 3]);
        let s = u.squeeze(Some(0));
        assert_eq!(s.shape(), &[3]);
    }
}
