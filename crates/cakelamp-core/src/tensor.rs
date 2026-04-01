use std::sync::Arc;

/// A multi-dimensional tensor backed by a flat `Vec<f32>` storage.
///
/// Views (transpose, reshape, slice) share storage via `Arc` and only
/// change shape / strides / offset metadata.
#[derive(Debug, Clone)]
pub struct Tensor {
    /// Shared backing storage.
    pub(crate) storage: Arc<Vec<f32>>,
    /// Shape of the tensor (e.g. [2, 3] for a 2x3 matrix).
    pub(crate) shape: Vec<usize>,
    /// Strides for each dimension (number of elements to skip).
    pub(crate) strides: Vec<usize>,
    /// Offset into storage where this tensor's data begins.
    pub(crate) storage_offset: usize,
}

impl Tensor {
    // ── Constructors ───────────────────────────────────────────────

    /// Create a tensor from raw data and shape.
    pub fn from_data(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            expected,
            "data length {} does not match shape {:?} (expected {})",
            data.len(),
            shape,
            expected
        );
        let strides = Self::contiguous_strides(&shape);
        Tensor {
            storage: Arc::new(data),
            shape,
            strides,
            storage_offset: 0,
        }
    }

    /// Create a tensor filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self::from_data(vec![0.0; n], shape)
    }

    /// Create a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self::from_data(vec![1.0; n], shape)
    }

    /// Create a tensor filled with a constant value.
    pub fn full(shape: Vec<usize>, value: f32) -> Self {
        let n: usize = shape.iter().product();
        Self::from_data(vec![value; n], shape)
    }

    /// Create a tensor with random values in [0, 1).
    pub fn rand(shape: Vec<usize>) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng.gen::<f32>()).collect();
        Self::from_data(data, shape)
    }

    /// Create a tensor with random values from a standard normal distribution.
    pub fn randn(shape: Vec<usize>) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let n: usize = shape.iter().product();
        // Box-Muller transform for normal distribution
        let data: Vec<f32> = (0..n)
            .map(|_| {
                let u1: f64 = rng.gen::<f64>().max(1e-10);
                let u2: f64 = rng.gen::<f64>();
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
            })
            .collect();
        Self::from_data(data, shape)
    }

    /// Create an identity matrix of size n x n.
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0f32; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self::from_data(data, vec![n, n])
    }

    /// Create a 1-D tensor with values from start to end (exclusive) with step.
    pub fn arange(start: f32, end: f32, step: f32) -> Self {
        let mut data = Vec::new();
        let mut v = start;
        while v < end {
            data.push(v);
            v += step;
        }
        let len = data.len();
        Self::from_data(data, vec![len])
    }

    // ── Accessors ──────────────────────────────────────────────────

    /// Shape of the tensor.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Strides of the tensor.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Returns whether this tensor is contiguous in memory.
    pub fn is_contiguous(&self) -> bool {
        self.strides == Self::contiguous_strides(&self.shape)
    }

    /// Get element at a multi-dimensional index.
    pub fn get(&self, indices: &[usize]) -> f32 {
        assert_eq!(indices.len(), self.ndim(), "index ndim mismatch");
        let offset = self.linear_offset(indices);
        self.storage[offset]
    }

    /// Set element at a multi-dimensional index (requires unique ownership or CoW).
    pub fn set(&mut self, indices: &[usize], value: f32) {
        assert_eq!(indices.len(), self.ndim(), "index ndim mismatch");
        let offset = self.linear_offset(indices);
        Arc::make_mut(&mut self.storage)[offset] = value;
    }

    /// Return a new contiguous tensor with the same data.
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            return self.clone();
        }
        let data = self.to_vec();
        Self::from_data(data, self.shape.clone())
    }

    /// Flatten to a Vec<f32> in row-major order.
    ///
    /// Fast path: if the tensor is contiguous, this is a direct memcpy
    /// from storage (no index arithmetic needed).
    pub fn to_vec(&self) -> Vec<f32> {
        let n = self.numel();
        let ndim = self.ndim();
        if ndim == 0 {
            return vec![self.storage[self.storage_offset]];
        }
        // Fast path: contiguous tensor — direct slice copy
        if self.is_contiguous() {
            return self.storage[self.storage_offset..self.storage_offset + n].to_vec();
        }
        // General path: strided access with index arithmetic
        let mut result = Vec::with_capacity(n);
        let mut indices = vec![0usize; ndim];
        for _ in 0..n {
            result.push(self.storage[self.linear_offset(&indices)]);
            for d in (0..ndim).rev() {
                indices[d] += 1;
                if indices[d] < self.shape[d] {
                    break;
                }
                indices[d] = 0;
            }
        }
        result
    }

    // ── View operations ────────────────────────────────────────────

    /// Reshape the tensor. The new shape must have the same number of elements.
    /// If the tensor is contiguous, this is a zero-copy view.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        let new_numel: usize = new_shape.iter().product();
        assert_eq!(
            self.numel(),
            new_numel,
            "cannot reshape tensor of {} elements to shape {:?} ({} elements)",
            self.numel(),
            new_shape,
            new_numel
        );
        let t = self.contiguous();
        let strides = Self::contiguous_strides(&new_shape);
        Tensor {
            storage: t.storage,
            shape: new_shape,
            strides,
            storage_offset: t.storage_offset,
        }
    }

    /// Transpose dimensions `dim0` and `dim1`. Zero-copy view.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        assert!(dim0 < self.ndim() && dim1 < self.ndim(), "dim out of range");
        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);
        Tensor {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            storage_offset: self.storage_offset,
        }
    }

    /// Transpose a 2-D tensor (convenience for .transpose(0, 1)).
    pub fn t(&self) -> Self {
        assert_eq!(self.ndim(), 2, "t() requires a 2-D tensor");
        self.transpose(0, 1)
    }

    /// Unsqueeze: insert a dimension of size 1 at the given position.
    pub fn unsqueeze(&self, dim: usize) -> Self {
        assert!(dim <= self.ndim(), "dim out of range for unsqueeze");
        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        // stride for size-1 dim doesn't matter, but use a reasonable value
        let stride_val = if dim < self.strides.len() {
            self.strides[dim]
        } else if !self.strides.is_empty() {
            1
        } else {
            1
        };
        new_shape.insert(dim, 1);
        new_strides.insert(dim, stride_val);
        Tensor {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            storage_offset: self.storage_offset,
        }
    }

    /// Squeeze: remove all dimensions of size 1, or a specific dim.
    pub fn squeeze(&self, dim: Option<usize>) -> Self {
        let mut new_shape = Vec::new();
        let mut new_strides = Vec::new();
        for (i, &s) in self.shape.iter().enumerate() {
            let should_remove = match dim {
                Some(d) => i == d && s == 1,
                None => s == 1,
            };
            if !should_remove {
                new_shape.push(s);
                new_strides.push(self.strides[i]);
            }
        }
        if new_shape.is_empty() {
            new_shape.push(1);
            new_strides.push(1);
        }
        Tensor {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: new_strides,
            storage_offset: self.storage_offset,
        }
    }

    // ── Internal helpers ───────────────────────────────────────────

    /// Compute the flat storage index from multi-dim indices.
    fn linear_offset(&self, indices: &[usize]) -> usize {
        let mut offset = self.storage_offset;
        for (i, &idx) in indices.iter().enumerate() {
            debug_assert!(idx < self.shape[i], "index out of bounds");
            offset += idx * self.strides[i];
        }
        offset
    }

    /// Compute contiguous (row-major) strides for a shape.
    pub(crate) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let ndim = shape.len();
        if ndim == 0 {
            return vec![];
        }
        let mut strides = vec![1usize; ndim];
        for i in (0..ndim - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        if self.shape != other.shape {
            return false;
        }
        self.to_vec() == other.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_data() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.strides(), &[3, 1]);
        assert_eq!(t.numel(), 6);
        assert_eq!(t.ndim(), 2);
        assert!(t.is_contiguous());
    }

    #[test]
    fn test_get_set() {
        let mut t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        assert_eq!(t.get(&[0, 0]), 1.0);
        assert_eq!(t.get(&[0, 1]), 2.0);
        assert_eq!(t.get(&[1, 0]), 3.0);
        assert_eq!(t.get(&[1, 1]), 4.0);
        t.set(&[1, 1], 42.0);
        assert_eq!(t.get(&[1, 1]), 42.0);
    }

    #[test]
    fn test_zeros_ones() {
        let z = Tensor::zeros(vec![3, 3]);
        assert_eq!(z.to_vec(), vec![0.0; 9]);
        let o = Tensor::ones(vec![2, 2]);
        assert_eq!(o.to_vec(), vec![1.0; 4]);
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let r = t.reshape(vec![3, 2]);
        assert_eq!(r.shape(), &[3, 2]);
        assert_eq!(r.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_transpose() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let tr = t.t();
        assert_eq!(tr.shape(), &[3, 2]);
        assert!(!tr.is_contiguous());
        assert_eq!(tr.get(&[0, 0]), 1.0);
        assert_eq!(tr.get(&[0, 1]), 4.0);
        assert_eq!(tr.get(&[1, 0]), 2.0);
        assert_eq!(tr.get(&[2, 1]), 6.0);
    }

    #[test]
    fn test_transpose_contiguous() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let tr = t.t().contiguous();
        assert!(tr.is_contiguous());
        assert_eq!(tr.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_unsqueeze_squeeze() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0], vec![3]);
        let u = t.unsqueeze(0);
        assert_eq!(u.shape(), &[1, 3]);
        let s = u.squeeze(None);
        assert_eq!(s.shape(), &[3]);
    }

    #[test]
    fn test_eye() {
        let e = Tensor::eye(3);
        assert_eq!(e.get(&[0, 0]), 1.0);
        assert_eq!(e.get(&[0, 1]), 0.0);
        assert_eq!(e.get(&[1, 1]), 1.0);
        assert_eq!(e.get(&[2, 2]), 1.0);
    }

    #[test]
    fn test_arange() {
        let t = Tensor::arange(0.0, 5.0, 1.0);
        assert_eq!(t.shape(), &[5]);
        assert_eq!(t.to_vec(), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_shared_storage_after_transpose() {
        let t = Tensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let tr = t.t();
        // They share the same Arc
        assert!(Arc::ptr_eq(&t.storage, &tr.storage));
    }
}
