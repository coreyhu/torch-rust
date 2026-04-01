/// Compute the broadcasted output shape for two input shapes.
/// Follows NumPy-style broadcasting rules.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let max_ndim = a.len().max(b.len());
    let mut result = Vec::with_capacity(max_ndim);

    for i in 0..max_ndim {
        let da = if i < max_ndim - a.len() {
            1
        } else {
            a[i - (max_ndim - a.len())]
        };
        let db = if i < max_ndim - b.len() {
            1
        } else {
            b[i - (max_ndim - b.len())]
        };
        if da == db {
            result.push(da);
        } else if da == 1 {
            result.push(db);
        } else if db == 1 {
            result.push(da);
        } else {
            panic!(
                "shapes {:?} and {:?} are not broadcast-compatible (dim {} has sizes {} vs {})",
                a, b, i, da, db
            );
        }
    }
    result
}

/// Broadcast an index from output shape back to a tensor's original shape.
/// For dims where the tensor has size 1, the index is clamped to 0.
pub fn broadcast_index(out_idx: &[usize], shape: &[usize], ndim_offset: usize) -> Vec<usize> {
    let mut idx = Vec::with_capacity(shape.len());
    for (i, &s) in shape.iter().enumerate() {
        let out_i = out_idx[i + ndim_offset];
        if s == 1 {
            idx.push(0);
        } else {
            idx.push(out_i);
        }
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_broadcast_same() {
        assert_eq!(broadcast_shape(&[3, 4], &[3, 4]), vec![3, 4]);
    }

    #[test]
    fn test_broadcast_scalar() {
        assert_eq!(broadcast_shape(&[3, 4], &[]), vec![3, 4]);
        assert_eq!(broadcast_shape(&[], &[2, 3]), vec![2, 3]);
    }

    #[test]
    fn test_broadcast_expand() {
        assert_eq!(broadcast_shape(&[3, 1], &[1, 4]), vec![3, 4]);
        assert_eq!(broadcast_shape(&[5, 3, 1], &[4]), vec![5, 3, 4]);
    }

    #[test]
    #[should_panic]
    fn test_broadcast_incompatible() {
        broadcast_shape(&[3, 4], &[3, 5]);
    }
}
