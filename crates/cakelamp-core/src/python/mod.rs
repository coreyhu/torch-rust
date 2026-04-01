//! PyO3 bindings for cakelamp-core tensors and ops.

use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use crate::tensor::Tensor;
use crate::ops;

/// Python-visible Tensor class wrapping the Rust Tensor.
#[pyclass(name = "Tensor")]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: Tensor,
}

#[pymethods]
impl PyTensor {
    /// Create a tensor from a flat list and shape.
    #[new]
    #[pyo3(signature = (data, shape))]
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

    /// Create a tensor with random values from standard normal.
    #[staticmethod]
    fn randn(shape: Vec<usize>) -> Self {
        PyTensor { inner: Tensor::randn(shape) }
    }

    /// Create an identity matrix.
    #[staticmethod]
    fn eye(n: usize) -> Self {
        PyTensor { inner: Tensor::eye(n) }
    }

    /// Create a 1-D tensor with values from start to end.
    #[staticmethod]
    #[pyo3(signature = (start, end, step=1.0))]
    fn arange(start: f32, end: f32, step: f32) -> Self {
        PyTensor { inner: Tensor::arange(start, end, step) }
    }

    // ── Properties ─────────────────────────────────────────────────

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    #[getter]
    fn strides(&self) -> Vec<usize> {
        self.inner.strides().to_vec()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    #[getter]
    fn numel(&self) -> usize {
        self.inner.numel()
    }

    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    /// Flatten to a Python list.
    fn tolist(&self) -> Vec<f32> {
        self.inner.to_vec()
    }

    /// Get a single element by index tuple.
    fn item(&self) -> PyResult<f32> {
        if self.inner.numel() != 1 {
            return Err(PyValueError::new_err(
                "item() requires a single-element tensor"
            ));
        }
        Ok(self.inner.to_vec()[0])
    }

    // ── View ops ───────────────────────────────────────────────────

    fn reshape(&self, shape: Vec<usize>) -> Self {
        PyTensor { inner: self.inner.reshape(shape) }
    }

    fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        PyTensor { inner: self.inner.transpose(dim0, dim1) }
    }

    fn t(&self) -> Self {
        PyTensor { inner: self.inner.t() }
    }

    fn unsqueeze(&self, dim: usize) -> Self {
        PyTensor { inner: self.inner.unsqueeze(dim) }
    }

    #[pyo3(signature = (dim=None))]
    fn squeeze(&self, dim: Option<usize>) -> Self {
        PyTensor { inner: self.inner.squeeze(dim) }
    }

    fn contiguous(&self) -> Self {
        PyTensor { inner: self.inner.contiguous() }
    }

    // ── Unary ops ──────────────────────────────────────────────────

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

    fn tanh(&self) -> Self {
        PyTensor { inner: ops::tanh(&self.inner) }
    }

    fn abs(&self) -> Self {
        PyTensor { inner: ops::abs(&self.inner) }
    }

    fn sqrt(&self) -> Self {
        PyTensor { inner: ops::sqrt(&self.inner) }
    }

    // ── Reduction ops ──────────────────────────────────────────────

    #[pyo3(signature = (dim=None, keepdim=false))]
    fn sum(&self, dim: Option<usize>, keepdim: bool) -> Self {
        match dim {
            Some(d) => PyTensor { inner: ops::sum_dim(&self.inner, d, keepdim) },
            None => PyTensor { inner: ops::sum(&self.inner) },
        }
    }

    #[pyo3(signature = (dim=None, keepdim=false))]
    fn mean(&self, dim: Option<usize>, keepdim: bool) -> Self {
        match dim {
            Some(d) => PyTensor { inner: ops::mean_dim(&self.inner, d, keepdim) },
            None => PyTensor { inner: ops::mean(&self.inner) },
        }
    }

    fn argmax(&self, dim: usize) -> Self {
        PyTensor { inner: ops::argmax(&self.inner, dim) }
    }

    // ── Matrix ops ─────────────────────────────────────────────────

    fn matmul(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::matmul(&self.inner, &other.inner) }
    }

    fn mm(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::matmul(&self.inner, &other.inner) }
    }

    fn mv(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::mv(&self.inner, &other.inner) }
    }

    // ── Operator overloading ───────────────────────────────────────

    fn __add__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::add(&self.inner, &other.inner) }
    }

    fn __radd__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::add(&other.inner, &self.inner) }
    }

    fn __sub__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::sub(&self.inner, &other.inner) }
    }

    fn __rsub__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::sub(&other.inner, &self.inner) }
    }

    fn __mul__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::mul(&self.inner, &other.inner) }
    }

    fn __rmul__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::mul(&other.inner, &self.inner) }
    }

    fn __truediv__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::div(&self.inner, &other.inner) }
    }

    fn __neg__(&self) -> Self {
        PyTensor { inner: ops::neg(&self.inner) }
    }

    fn __matmul__(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::matmul(&self.inner, &other.inner) }
    }

    fn __repr__(&self) -> String {
        let data = self.inner.to_vec();
        let shape = self.inner.shape();
        if data.len() <= 20 {
            format!("Tensor(data={:?}, shape={:?})", data, shape)
        } else {
            format!(
                "Tensor(data=[{}, {}, ... {} more], shape={:?})",
                data[0], data[1],
                data.len() - 2,
                shape
            )
        }
    }

    fn __len__(&self) -> usize {
        if self.inner.ndim() == 0 { 1 } else { self.inner.shape()[0] }
    }

    // ── In-place ops ───────────────────────────────────────────────

    fn add_(&mut self, other: &PyTensor) {
        ops::add_(&mut self.inner, &other.inner);
    }

    fn sub_(&mut self, other: &PyTensor) {
        ops::sub_(&mut self.inner, &other.inner);
    }

    fn mul_scalar_(&mut self, s: f32) {
        ops::mul_scalar_(&mut self.inner, s);
    }

    // ── Comparison ─────────────────────────────────────────────────

    fn eq(&self, other: &PyTensor) -> Self {
        PyTensor { inner: ops::eq(&self.inner, &other.inner) }
    }

    // ── Data access ────────────────────────────────────────────────

    /// Get raw flat data as list.
    #[getter]
    fn data(&self) -> Vec<f32> {
        self.inner.to_vec()
    }
}

// ── Module-level functions ─────────────────────────────────────────

/// Matrix multiplication function.
#[pyfunction]
fn matmul(a: &PyTensor, b: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::matmul(&a.inner, &b.inner) }
}

/// Element-wise addition.
#[pyfunction]
fn add(a: &PyTensor, b: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::add(&a.inner, &b.inner) }
}

/// Element-wise multiplication.
#[pyfunction]
fn mul(a: &PyTensor, b: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::mul(&a.inner, &b.inner) }
}

/// Element-wise exp.
#[pyfunction]
fn exp(a: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::exp(&a.inner) }
}

/// Element-wise log.
#[pyfunction]
fn log(a: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::log(&a.inner) }
}

/// ReLU activation.
#[pyfunction]
fn relu(a: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::relu(&a.inner) }
}

/// Sigmoid activation.
#[pyfunction]
fn sigmoid(a: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::sigmoid(&a.inner) }
}

/// Sum reduction.
#[pyfunction]
#[pyo3(signature = (a, dim=None, keepdim=false))]
fn sum(a: &PyTensor, dim: Option<usize>, keepdim: bool) -> PyTensor {
    match dim {
        Some(d) => PyTensor { inner: ops::sum_dim(&a.inner, d, keepdim) },
        None => PyTensor { inner: ops::sum(&a.inner) },
    }
}

/// Mean reduction.
#[pyfunction]
#[pyo3(signature = (a, dim=None, keepdim=false))]
fn mean(a: &PyTensor, dim: Option<usize>, keepdim: bool) -> PyTensor {
    match dim {
        Some(d) => PyTensor { inner: ops::mean_dim(&a.inner, d, keepdim) },
        None => PyTensor { inner: ops::mean(&a.inner) },
    }
}

/// Maximum of two tensors element-wise.
#[pyfunction]
fn maximum(a: &PyTensor, b: &PyTensor) -> PyTensor {
    PyTensor { inner: ops::maximum(&a.inner, &b.inner) }
}

/// Register the Python module.
pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(add, m)?)?;
    m.add_function(wrap_pyfunction!(mul, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(relu, m)?)?;
    m.add_function(wrap_pyfunction!(sigmoid, m)?)?;
    m.add_function(wrap_pyfunction!(sum, m)?)?;
    m.add_function(wrap_pyfunction!(mean, m)?)?;
    m.add_function(wrap_pyfunction!(maximum, m)?)?;
    Ok(())
}
