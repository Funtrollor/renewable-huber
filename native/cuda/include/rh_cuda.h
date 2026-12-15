#ifndef RENEWABLE_HUBER_RH_CUDA_H
#define RENEWABLE_HUBER_RH_CUDA_H

/*
 * Narrow C ABI for the renewable-huber CUDA engine.
 *
 * This header deliberately contains only fixed-width scalar types, caller
 * owned host buffers, and opaque handles.  It is safe to include from Rust,
 * C, C++, and a Python extension without exposing CUDA, C++, or Rust types
 * across the ABI boundary.  Every public struct begins with abi_version
 * followed by struct_size so future ABI additions can be detected rather
 * than misinterpreted.
 */

#include <stdint.h>

#if defined(RH_CUDA_STATIC)
#  define RH_CUDA_API
#elif defined(_WIN32)
#  if defined(RH_CUDA_BUILD)
#    define RH_CUDA_API __declspec(dllexport)
#  else
#    define RH_CUDA_API __declspec(dllimport)
#  endif
#else
#  define RH_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define RH_CUDA_ABI_VERSION UINT32_C(2)

typedef int32_t RhCudaStatus;
#define RH_CUDA_STATUS_SUCCESS ((RhCudaStatus)0)
#define RH_CUDA_STATUS_INVALID_ARGUMENT ((RhCudaStatus)1)
#define RH_CUDA_STATUS_UNAVAILABLE ((RhCudaStatus)2)
#define RH_CUDA_STATUS_ALLOCATION_FAILED ((RhCudaStatus)3)
#define RH_CUDA_STATUS_CUDA_ERROR ((RhCudaStatus)4)
#define RH_CUDA_STATUS_CUBLAS_ERROR ((RhCudaStatus)5)
#define RH_CUDA_STATUS_CUSOLVER_ERROR ((RhCudaStatus)6)
#define RH_CUDA_STATUS_NUMERICAL_ERROR ((RhCudaStatus)7)
#define RH_CUDA_STATUS_INTERNAL_ERROR ((RhCudaStatus)8)

typedef int32_t RhCudaDType;
#define RH_CUDA_DTYPE_FLOAT32 ((RhCudaDType)1)
#define RH_CUDA_DTYPE_FLOAT64 ((RhCudaDType)2)

/* Penalty applied by one update; see RhCudaUpdateConfig. */
typedef int32_t RhCudaPenalty;
#define RH_CUDA_PENALTY_NONE ((RhCudaPenalty)0)
#define RH_CUDA_PENALTY_L1 ((RhCudaPenalty)1)

/* Where a caller-owned input buffer lives; see RhCudaPrediction. */
typedef int32_t RhCudaMemory;
#define RH_CUDA_MEMORY_HOST ((RhCudaMemory)0)
#define RH_CUDA_MEMORY_DEVICE ((RhCudaMemory)1)

/*
 * Optional engine tuning flags carried in RhCudaEngineOptions::reserved0.
 * Zero preserves the strict, backward-compatible execution contract. CUDA
 * Graph capture is best effort and falls back to ordinary stream launches.
 * FAST_MATH enables TF32 only for float32 dense linear algebra; reductions,
 * convergence decisions, and float64 engines remain strict. L1_REFINE
 * stabilizes the final proximal steps on float64 engines only.
 */
#define RH_CUDA_ENGINE_FLAG_CUDA_GRAPHS (UINT64_C(1) << 0)
#define RH_CUDA_ENGINE_FLAG_FAST_MATH (UINT64_C(1) << 1)
#define RH_CUDA_ENGINE_FLAG_L1_REFINE (UINT64_C(1) << 2)
#define RH_CUDA_ENGINE_FLAG_KNOWN_MASK \
    (RH_CUDA_ENGINE_FLAG_CUDA_GRAPHS | RH_CUDA_ENGINE_FLAG_FAST_MATH | RH_CUDA_ENGINE_FLAG_L1_REFINE)

/* Opaque, single-device owner of state, CUDA handles, and reusable buffers. */
typedef struct RhCudaEngine RhCudaEngine;

typedef struct RhCudaEngineOptions {
    uint32_t abi_version;
    uint32_t struct_size;
    RhCudaDType dtype;
    int32_t device_id;
    int64_t n_parameters;
    uint64_t reserved0;
} RhCudaEngineOptions;

/*
 * Caller-owned read-only host state. coefficients is a contiguous vector of
 * n_parameters values and information is a contiguous row-major square
 * n_parameters by n_parameters matrix.  Renewed information is normally
 * symmetric, but a portable checkpoint may contain a general finite matrix;
 * the engine preserves and solves against all of its entries.  The engine
 * explicitly converts this portable row-major layout to and from its internal
 * column-major representation.
 */
typedef struct RhCudaHostStateView {
    uint32_t abi_version;
    uint32_t struct_size;
    const void* coefficients;
    const void* information;
    int64_t n_samples_seen;
    int64_t batch_count;
    double previous_lambda;
    double weight_sum;
} RhCudaHostStateView;

/* Caller-owned writable buffers and metadata for a device-to-host state copy. */
typedef struct RhCudaHostState {
    uint32_t abi_version;
    uint32_t struct_size;
    void* coefficients;
    void* information;
    int64_t n_samples_seen;
    int64_t batch_count;
    double previous_lambda;
    double weight_sum;
} RhCudaHostState;

/*
 * Immutable configuration for one update.  n_features_in counts the columns
 * of the caller's feature matrix, excluding any intercept, and it fixes the
 * engine's intercept contract: n_parameters must equal n_features_in when the
 * model has no intercept, or n_features_in + 1 when it has one.  No other
 * relationship between the two is accepted.
 *
 * penalty selects the solver.  RH_CUDA_PENALTY_NONE runs the damped Newton
 * transition and ignores lambda_scale.  RH_CUDA_PENALTY_L1 runs the LAMM
 * proximal-gradient transition with
 *
 *     lambda = lambda_scale * tau * sqrt(log(max(n_features_in, 2)) / N)
 *
 * where N is the cumulative effective weight after this batch.  The trailing
 * intercept coordinate, when present, is never penalized.  The committed
 * lambda becomes the state's previous_lambda only after a successful update.
 * Any other penalty value, a non-zero reserved0, or a negative or non-finite
 * lambda_scale is rejected before any device work is enqueued.
 */
typedef struct RhCudaUpdateConfig {
    uint32_t abi_version;
    uint32_t struct_size;
    int64_t n_features_in;
    int64_t max_iter;
    double tau;
    double bandwidth_scale;
    double tolerance;
    double ridge;
    RhCudaPenalty penalty;
    int32_t reserved0;
    double lambda_scale;
} RhCudaUpdateConfig;

/*
 * Host-fed C-contiguous batch.  x_design is row-major with n_rows rows and
 * n_columns columns, where n_columns must be either of:
 *
 *   n_parameters   - the design matrix is already expanded and is copied as
 *                    is.  When the model has an intercept the caller owns its
 *                    construction and must place it in the trailing column.
 *   n_features_in  - unexpanded features.  The engine appends the intercept
 *                    itself, on device, as a trailing all-ones column.  This
 *                    requires the intercept contract n_parameters ==
 *                    n_features_in + 1 and is the path the Python CUDA
 *                    backend takes, so that no host-side copy is needed to
 *                    widen the batch.
 *
 * Both widths produce identical results; they differ only in where the
 * intercept column is materialized.
 *
 * y and sample_weight, when non-null, are contiguous vectors of n_rows in
 * the engine dtype.  sample_weight has the same frequency-weight semantics
 * as the Python reference.  Passing NULL means all weights are one.
 */
typedef struct RhCudaHostBatch {
    uint32_t abi_version;
    uint32_t struct_size;
    const void* x_design;
    const void* y;
    const void* sample_weight;
    int64_t n_rows;
    int64_t n_columns;
    /* Python validates and computes this scalar before crossing the ABI. */
    double batch_weight;
} RhCudaHostBatch;

/*
 * Device-resident, C-contiguous batch. Pointers must address allocations on
 * the engine's CUDA device and contain values in the engine dtype. The caller
 * (normally a DLPack consumer) retains ownership until this call returns.
 *
 * n_columns follows exactly the same contract as RhCudaHostBatch: either
 * n_parameters for an already-expanded design, or n_features_in to have the
 * engine append the trailing all-ones intercept column itself.  On this path
 * the narrow form reads the caller's device memory directly, without an
 * intermediate staging copy.
 */
typedef struct RhCudaDeviceBatch {
    uint32_t abi_version;
    uint32_t struct_size;
    const void* x_design;
    const void* y;
    const void* sample_weight;
    int64_t n_rows;
    int64_t n_columns;
    double batch_weight;
} RhCudaDeviceBatch;

/*
 * Prediction request.  x_design is a C-contiguous row-major matrix with n_rows
 * rows in the engine dtype, resident where input_location says: host memory,
 * or device memory on the engine's CUDA device (a DLPack producer's storage,
 * read in place and never staged through the host).  prediction is always a
 * caller-owned host buffer of n_rows values.
 *
 * n_columns follows the batch contract: either n_parameters for an already
 * expanded design, or n_features_in to have the engine append the trailing
 * all-ones intercept column on device.  n_features_in obeys the same intercept
 * invariant as RhCudaUpdateConfig.  reserved0 must be zero.
 */
typedef struct RhCudaPrediction {
    uint32_t abi_version;
    uint32_t struct_size;
    const void* x_design;
    void* prediction;
    int64_t n_rows;
    int64_t n_columns;
    int64_t n_features_in;
    RhCudaMemory input_location;
    int32_t reserved0;
} RhCudaPrediction;

typedef struct RhCudaDiagnostics {
    uint32_t abi_version;
    uint32_t struct_size;
    int64_t iterations;
    int32_t converged;
    int32_t used_regularized_fallback;
    double objective;
    double lambda_value;
    double bandwidth;
} RhCudaDiagnostics;

typedef struct RhCudaRuntimeInfo {
    uint32_t abi_version;
    uint32_t struct_size;
    int32_t runtime_version;
    int32_t driver_version;
    int32_t device_count;
    int32_t reserved0;
} RhCudaRuntimeInfo;

/* Engine-local tuning state and cumulative graph-use counters. */
typedef struct RhCudaEngineFeatures {
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t requested_flags;
    uint64_t enabled_flags;
    uint64_t graph_captures;
    uint64_t graph_replays;
    uint64_t graph_fallbacks;
} RhCudaEngineFeatures;

RH_CUDA_API uint32_t rh_cuda_abi_version(void);
/* Thread-local failure text for calls which fail before an engine exists. */
RH_CUDA_API const char* rh_cuda_last_error(void);
RH_CUDA_API RhCudaStatus rh_cuda_is_available(int32_t* available);
RH_CUDA_API RhCudaStatus rh_cuda_device_count(int32_t* count);
RH_CUDA_API RhCudaStatus rh_cuda_runtime_info(RhCudaRuntimeInfo* info);

RH_CUDA_API RhCudaStatus rh_cuda_engine_create(
    const RhCudaEngineOptions* options,
    RhCudaEngine** out_engine
);
RH_CUDA_API RhCudaStatus rh_cuda_engine_destroy(RhCudaEngine* engine);

/* Restore a portable host checkpoint into the engine's persistent device state. */
RH_CUDA_API RhCudaStatus rh_cuda_engine_restore(
    RhCudaEngine* engine,
    const RhCudaHostStateView* state
);

/* Copy persistent device state into caller-owned contiguous host buffers. */
RH_CUDA_API RhCudaStatus rh_cuda_engine_copy_state(
    RhCudaEngine* engine,
    RhCudaHostState* state
);

/* Execute one complete batch transition for the configured penalty. */
RH_CUDA_API RhCudaStatus rh_cuda_engine_update_host(
    RhCudaEngine* engine,
    const RhCudaHostBatch* batch,
    const RhCudaUpdateConfig* config,
    RhCudaDiagnostics* diagnostics
);

/*
 * Execute one update and export the committed state using the same stream
 * completion.  This avoids a second device synchronization for callers that
 * need a portable checkpoint after every batch.  The caller owns all output
 * buffers, exactly as for rh_cuda_engine_copy_state.
 */
RH_CUDA_API RhCudaStatus rh_cuda_engine_update_host_with_state(
    RhCudaEngine* engine,
    const RhCudaHostBatch* batch,
    const RhCudaUpdateConfig* config,
    RhCudaDiagnostics* diagnostics,
    RhCudaHostState* state
);

/* Return the engine stream handle for DLPack producer/consumer synchronization. */
RH_CUDA_API RhCudaStatus rh_cuda_engine_stream(
    RhCudaEngine* engine,
    uintptr_t* stream
);

/* Device-input equivalent of rh_cuda_engine_update_host_with_state. */
RH_CUDA_API RhCudaStatus rh_cuda_engine_update_device_with_state(
    RhCudaEngine* engine,
    const RhCudaDeviceBatch* batch,
    const RhCudaUpdateConfig* config,
    RhCudaDiagnostics* diagnostics,
    RhCudaHostState* state
);

/* Predict from host or device input into a caller-owned host buffer. */
RH_CUDA_API RhCudaStatus rh_cuda_engine_predict(
    RhCudaEngine* engine,
    const RhCudaPrediction* request
);

RH_CUDA_API RhCudaStatus rh_cuda_engine_synchronize(RhCudaEngine* engine);

RH_CUDA_API RhCudaStatus rh_cuda_engine_features(
    RhCudaEngine* engine,
    RhCudaEngineFeatures* features
);

/* Returned storage is owned by the engine and stays valid until its next API call. */
RH_CUDA_API const char* rh_cuda_engine_last_error(const RhCudaEngine* engine);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RENEWABLE_HUBER_RH_CUDA_H */
