//! Elementwise and reduction kernels over one batch.

use rayon::prelude::*;
use rh_core::{scalar_from_f64, CoreError};

use crate::scalar::CpuScalar;
use crate::PARALLEL_VECTOR_WORK;

pub(crate) fn residual<T: CpuScalar>(
    x_design: &[T],
    n_rows: usize,
    n_parameters: usize,
    beta: &[T],
    y: &[T],
    output: &mut [T],
) {
    debug_assert_eq!(output.len(), n_rows);
    let stride = x_design.len() / n_rows;
    debug_assert!(stride == n_parameters || stride + 1 == n_parameters);
    debug_assert_eq!(beta.len(), n_parameters);
    // Finite rows are guaranteed by BatchView validation. An all-zero
    // iterate (typically the first one) projects every such row to zero.
    if beta.iter().all(|value| *value == T::zero()) {
        output.copy_from_slice(y);
        return;
    }
    let project = |row: &[T]| {
        if stride == n_parameters {
            dot(row, beta)
        } else {
            dot_with_intercept(row, beta)
        }
    };
    // Keep latency-sized calls on the current thread. For larger matrices,
    // partition by rows: this avoids the packing cost of treating GEMV as a
    // degenerate GEMM and gives each worker a long, contiguous dot product.
    if n_rows.saturating_mul(n_parameters) < PARALLEL_VECTOR_WORK {
        for ((row, target), result) in x_design
            .chunks_exact(stride)
            .zip(y.iter())
            .zip(output.iter_mut())
        {
            *result = *target - project(row);
        }
    } else {
        output
            .par_iter_mut()
            .enumerate()
            .for_each(|(row_index, result)| {
                let offset = row_index * stride;
                *result = y[row_index] - project(&x_design[offset..offset + stride]);
            });
    }
}

pub(crate) fn huber_loss<T: CpuScalar>(value: T, tau: T) -> T {
    let absolute = num_traits::Float::abs(value);
    if absolute <= tau {
        (T::one() / (T::one() + T::one())) * value * value
    } else {
        tau * absolute - (T::one() / (T::one() + T::one())) * tau * tau
    }
}

pub(crate) fn huber_score<T: CpuScalar>(value: T, tau: T) -> T {
    if value < -tau {
        -tau
    } else if value > tau {
        tau
    } else {
        value
    }
}

pub(crate) fn smoothed_curvature<T: CpuScalar>(
    residual: &[T],
    tau: f64,
    bandwidth: f64,
    output: &mut [T],
) -> Result<(), CoreError> {
    let tau = scalar_from_f64::<T>(tau)?;
    let h = scalar_from_f64::<T>(bandwidth.min(tau.to_f64().unwrap_or(bandwidth)))?;
    let half = T::one() / (T::one() + T::one());
    for (value, curvature) in residual.iter().zip(output.iter_mut()) {
        *curvature = if *value < -tau - h {
            T::zero()
        } else if *value <= -tau + h {
            half + (*value + tau) / (h + h)
        } else if *value < tau - h {
            T::one()
        } else if *value <= tau + h {
            half - (*value - tau) / (h + h)
        } else {
            T::zero()
        };
    }
    Ok(())
}

/// Independent partial sums kept by [`dot`].
///
/// A single running sum is one chain of dependent floating-point additions.
/// The compiler may not reorder them, so it could neither vectorize the loop
/// nor start an element before the previous add finished; only out-of-order
/// overlap between neighbouring rows hid any of that latency. Separate lanes
/// break the chain and let LLVM vectorize with baseline SIMD, which made the
/// residual/prediction row kernel 1.3x-3.3x (f64) and 2x-4.9x (f32) faster on
/// a single thread. Wider lanes or AVX measured no better, because the tail
/// and memory traffic then dominate.
///
/// The lane count and the pairwise combination below fix the summation
/// order, so the result is deterministic and independent of the host and of
/// the thread count. It is not the order the single running sum used, so
/// results differ from engines before this change in the last bits.
pub(crate) const DOT_LANES: usize = 8;

pub(crate) fn dot<T: CpuScalar>(left: &[T], right: &[T]) -> T {
    let length = left.len().min(right.len());
    dot_lanes::<T, false>(&left[..length], &right[..length])
}

pub(crate) fn dot_with_intercept<T: CpuScalar>(row: &[T], beta: &[T]) -> T {
    debug_assert_eq!(row.len() + 1, beta.len());
    if beta.len() % DOT_LANES == 0 {
        dot_lanes::<T, true>(row, &beta[..row.len() + 1])
    } else {
        dot(row, beta) + beta[row.len()]
    }
}

fn dot_lanes<T: CpuScalar, const COMPLETE_LAST_LANE: bool>(left: &[T], right: &[T]) -> T {
    let bias = if COMPLETE_LAST_LANE {
        right[left.len()]
    } else {
        T::zero()
    };
    let right = &right[..left.len()];
    let mut lanes = [T::zero(); DOT_LANES];
    let left_chunks = left.chunks_exact(DOT_LANES);
    let right_chunks = right.chunks_exact(DOT_LANES);
    let (left_tail, right_tail) = (left_chunks.remainder(), right_chunks.remainder());
    for (left_chunk, right_chunk) in left_chunks.zip(right_chunks) {
        for lane in 0..DOT_LANES {
            lanes[lane] += left_chunk[lane] * right_chunk[lane];
        }
    }
    // Appending a one to seven tail entries makes a complete SIMD block.
    // Adding the bias after the fold in that case would change rounding.
    if COMPLETE_LAST_LANE {
        for lane in 0..DOT_LANES - 1 {
            lanes[lane] += left_tail[lane] * right_tail[lane];
        }
        lanes[DOT_LANES - 1] += bias;
    }
    let mut width = DOT_LANES;
    while width > 1 {
        width /= 2;
        for lane in 0..width {
            let upper = lanes[lane + width];
            lanes[lane] += upper;
        }
    }
    let mut sum = lanes[0];
    if !COMPLETE_LAST_LANE {
        for (left_value, right_value) in left_tail.iter().zip(right_tail.iter()) {
            sum += *left_value * *right_value;
        }
    }
    sum
}

pub(crate) fn norm<T: CpuScalar>(values: &[T]) -> T {
    num_traits::Float::sqrt(dot(values, values))
}

pub(crate) fn sign<T: CpuScalar>(value: T) -> T {
    if value > T::zero() {
        T::one()
    } else if value < T::zero() {
        -T::one()
    } else {
        T::zero()
    }
}

pub(crate) fn soft_threshold<T: CpuScalar>(value: T, threshold: T) -> T {
    let remainder = num_traits::Float::abs(value) - threshold;
    sign(value)
        * if remainder > T::zero() {
            remainder
        } else {
            T::zero()
        }
}
