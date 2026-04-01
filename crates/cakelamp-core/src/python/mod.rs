//! PyO3 bindings for cakelamp-core tensor operations.

use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use crate::tensor::Tensor;
use crate::ops;

/// Python-visible wrapper around the Rust Tensor.
#[pyclass(name = "RustTensor")]
#[derive(Clone)]
pub struct PyTensor {
    pub inner: Tensor,
}

#[pymethods]
impl PyTensor {
    /// Create a tensor from a flat list of floats and a shape.
    #[new]
    fn new(data: Vec<f32>, shape: Vec<usize>) -> PyResult<Self> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {:?} (expected {})",
                data.len(), shape, expected
            )));
        }
        Ok(PyTensor {
            inner: Tensor::from_data(data, shape),
        })
    }

    /// Create a tensor filled with zeros.
    #[staticmethod]
    fn zeros(shape: Vec<usize>) -> Self {
        PyTensor { inner: Tensor::zeros(shape) }
    }

    /// Create a tensor filled with ones.
    #[staticmethod]
    fn ones(shape: Vec<usize>) -> Self {
        PyTensor { inner: Tensor::ones(shape) }
    }

    /// Create a tensor filled with a constant.
    #[staticmethod]
    fn full(shape: Vec<usize>, value: f32) -> Self {
        PyTensor { inner: Tensor::full(shape, value) }
    }

    /// Create a tensor with random values in [0, 1).
    #[staticmethod]
    fn rand(shape: Vec<usize>) -> Self {
        PyTensor { inner: Tensor::rand(shape) }
    }

    /// Create a tensor with random normal values.
    #[staticmethod]
    fn randn(shape: Vec<usize>) -> Self {
        PyTensor { inner: Tensor::randn(shape) }
    }

    /// Create an identity matrix.
    #[staticmethod]
    fn eye(n: usize) -> Self {
        PyTensor { inner: Tensor::eye(n) }
    }

    /// Create a 1D range tensor.
    #[staticmethod]
    fn arange(start: f32, end: f32, step: f32) -> Self {
        PyTensor { inner: Tensor::arange(start, end, step) }
    }

    /// Shape as a list.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    /// Strides as a list.
    #[getter]
    fn strides(&self) -> Vec<usize> {
        self.inner.strides().to_vec()
    }

    /// Number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    /// Total number of elements.
    fn numel(&self) -> usize {
        self.inner.numel()
    }

    /// Whether tensor is contiguous.
    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    /// Flatten to a Python list.
    fn tolist(&self) -> Vec<f32> {
        self.inner.to_vec()
    }

    /// Get element by index.
    fn get(&self, indices: Vec<usize>) -> PyResult<f32> {
        if indices.len() != self.inner.ndim() {
            return Err(PyValueError::new_err("index ndim mismatch"));
        }
        Ok(self.inner.get(&indices))
    }

    /// Set element by index.
    fn set(&mut self, indices: Vec<usize>, value: f32) -> PyResult<()> {
        if indices.len() != self.inner.ndim() {
            return Err(PyValueError::new_err("index ndim mismatch"));
        }
        self.inner.set(&indices, value);
        Ok(())
    }

    /// Reshape (view if contiguous).
    fn reshape(&self, shape: Vec<usize>) -> Self {
        PyTensor { inner: self.inner.reshape(shape) }
    }

    /// Transpose two dims.
    fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        PyTensor { inner: self.inner.transpose(dim0, dim1) }
    }

    /// Transpose 2D tensor.
    fn t(&self) -> PyResult<Self> {
        if self.inner.ndim() != 2 {
            return Err(PyValueError::new_err("t() requires a 2D tensor"));
        }
        Ok(PyTensor { inner: self.inner.t() })
    }

    /// Make contiguous.
    fn contiguous(&self) -> Self {
        PyTensor { inner: self.inner.contiguous() }
    }

    /// Unsqueeze.
    fn unsqueeze(&self, dim: usize) -> Self {
        PyTensor { inner: self.inner.unsqueeze(dim) }
    }

    /// Squeeze.
    fn squeeze(&self, dim: Option<usize>) -> Self {
        PyTensor { inner: self.inner.squeeze(dim) }
    }

    // ── Operations ─────────────────────────────────────

    fn add(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::add(&self.inner, &other.inner) }
    }

    fn sub(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::sub(&self.inner, &other.inner) }
    }

    fn mul(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::mul(&self.inner, &other.inner) }
    }

    fn div(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::div(&self.inner, &other.inner) }
    }

    fn neg(&self) -> Self {
        PyTensor { inner: ops::neg(&self.inner) }
    }

    fn exp(&self) -> Self {
        PyTensor { inner: ops::exp(&self.inner) }
    }

    fn log(&self) -> Self {
        PyTensor { inner: ops::log(&self.inner) }
    }

    fn relu(&self) -> Self {
        PyTensor { inner: ops::relu(&self.inner) }
    }

    fn sigmoid(&self) -> Self {
        PyTensor { inner: ops::sigmoid(&self.inner) }
    }

    fn tanh_(&self) -> Self {
        PyTensor { inner: ops::tanh(&self.inner) }
    }

    fn abs(&self) -> Self {
        PyTensor { inner: ops::abs(&self.inner) }
    }

    fn sqrt(&self) -> Self {
        PyTensor { inner: ops::sqrt(&self.inner) }
    }

    fn pow(&self, exp: &PyTensor) -> Self {
        PyTensor { inner: ops::pow(&self.inner, &exp.inner) }
    }

    fn maximum(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::maximum(&self.inner, &other.inner) }
    }

    fn add_scalar(&self, s: f32) -> Self {
        PyTensor { inner: ops::add_scalar(&self.inner, s) }
    }

    fn mul_scalar(&self, s: f32) -> Self {
        PyTensor { inner: ops::mul_scalar(&self.inner, s) }
    }

    fn matmul(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::matmul(&self.inner, &other.inner) }
    }

    fn mv(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::mv(&self.inner, &other.inner) }
    }

    fn sum_all(&self) -> Self {
        PyTensor { inner: ops::sum(&self.inner) }
    }

    fn sum_dim(&self, dim: usize, keepdim: bool) -> Self {
        PyTensor { inner: ops::sum_dim(&self.inner, dim, keepdim) }
    }

    fn mean_all(&self) -> Self {
        PyTensor { inner: ops::mean(&self.inner) }
    }

    fn mean_dim(&self, dim: usize, keepdim: bool) -> Self {
        PyTensor { inner: ops::mean_dim(&self.inner, dim, keepdim) }
    }

    fn argmax(&self, dim: usize) -> Self {
        PyTensor { inner: ops::argmax(&self.inner, dim) }
    }

    fn eq_tensor(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::eq(&self.inner, &other.inner) }
    }

    // In-place ops
    fn add_inplace(&mut self, other: &PyTensor) {
        ops::add_(&mut self.inner, &other.inner);
    }

    fn sub_inplace(&mut self, other: &PyTensor) {
        ops::sub_(&mut self.inner, &other.inner);
    }

    fn mul_scalar_inplace(&mut self, s: f32) {
        ops::mul_scalar_(&mut self.inner, s);
    }

    fn __repr__(&self) -> String {
        let data = self.inner.to_vec();
        let shape = self.inner.shape();
        if data.len() <= 10 {
            format!("RustTensor(data={:?}, shape={:?})", data, shape)
        } else {
            format!("RustTensor(shape={:?}, numel={})", shape, data.len())
        }
    }
}

/// Register the Python module.
#[pymodule]
pub fn _cakelamp_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    Ok(())
}
