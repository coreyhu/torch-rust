pub mod tensor;
pub mod ops;

#[cfg(feature = "python")]
pub mod python;

pub use tensor::Tensor;

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// The Python module entry point.
#[cfg(feature = "python")]
#[pymodule]
fn _cakelamp_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register_module(m)?;
    Ok(())
}
