//! This crate provides a harness for framework agnostic dynamic inference batching. Dynamic
//! inference batching is useful for increasing utilization of an external device and increasing
//! throughput of expensive ML inference. Any framework can be used in this harness.
//!
//! Dynamic inference batching is the technique of queueing up many requests, and performing
//! inference across many examples at once, rather than per example. A batch runs as soon as it is
//! it can be scheduled based on the configurations. This is useful for stateless
//! inference, things like image models, generating embeddings, etc. This crate does not currently
//! support continuous batching.
//!
//! For high throughput ML services, single example inference can lead to lower throughput and low
//! device utilization.
//!
//! This crate is built upon `tokio` primitives and works with both the multi-thread and the
//! current-thread runtime. Each worker runs inference on its own dedicated OS thread, so
//! inference never blocks the async runtime. It handles graceful termination and rebuilds the
//! predictor when inference panics.
//!
//! To use, implement a type to hold inference state, such as model weights or an instance of a
//! model type in the framework the model is implemented in. Implement the [`Predictor`] trait on
//! that type. This trait requires a defined input type, output type, and an error type that can
//! bubble up when inference fails. Implement [`Predictor::predict_batch`], which takes ownership
//! of the buffered inference inputs as a `Vec` and returns a `Result<Vec<Output>, Error>`.
//!
//! Pass [`get_batcher`] a factory closure that builds the predictor for a given worker index. It
//! is called on each worker's inference thread, so a predictor can bind to a device (for example
//! `worker % n_gpus`) and does not need to be `Clone` or `Send`. The factory is called again to
//! rebuild the predictor after a panic, so load or download model weights once outside the
//! factory and capture them in the closure (for example as an `Arc`). The factory returns a
//! `Result`; if it keeps failing at startup, its error is returned from [`get_batcher`] as
//! [`StartupError::WorkerStartFailure`].
//!
//! Within a service endpoint handler, [`Batchinf`] can be used as service state. It is cheap to
//! clone. This type handles all inference input dispatch and returns the inference result back to
//! the caller as a `Result<Output, `[`BatchinfError`]`>`.
//!
//! To add observability, implement the [`BatcherMetrics`] trait and pass it to
//! [`BatcherConfigBuilder::metrics`]. Every hook defaults to a no-op, so implement only the ones
//! you need.
//!
//! # Logging
//!
//! The crate emits [`tracing`](https://docs.rs/tracing) events under the `batchinf` target. It
//! does not install a subscriber or read any environment variables itself. It is configurable
//! based on your needs.
//! With `tracing-subscriber`'s `EnvFilter`, for example, run with `RUST_LOG=batchinf=info`,
//! or add `batchinf=info` to your existing filter.
//!
//! | Level | What is logged |
//! |---|---|
//! | `error` | A worker stopped serving: its predictor could not be rebuilt, or its batching task failed. |
//! | `warn` | [`Predictor::predict_batch`] panicked (with the panic message), a predictor factory call failed (with the error and the delay before the next attempt), a worker could not start, or a [`BatcherMetrics`] hook panicked (with the hook's name and the panic message). |
//! | `info` | Worker lifecycle: batching tasks and inference threads starting and exiting, predictors built and rebuilt. |
//! | `debug` | Per batch: when a batch starts filling and why it fired (full, or timed out). Shutdown cutting a startup or rebuild short. |
//! | `trace` | Per batch: inference starting and results being returned. |
//!
//! Every event from a worker carries a `worker_id` field dictating which worker observed the
//! behavior. Events from the batching task are inside a `batchinf_accumulator` span, and events from the inference thread inside a
//! `batchinf_inference` span. Your own `tracing` calls inside [`Predictor::predict_batch`] run in
//! the inference thread's span too, so they are tagged with the worker as well.
//! [`BatcherMetrics`] hooks run on a separate metrics thread, inside a `batchinf_metrics` span: a
//! warning for a hook that panicked carries the `worker_id` of the worker that raised the event,
//! except for [`on_request_timeout`](BatcherMetrics::on_request_timeout), which comes from the
//! caller.
//!
//! # Quick Start
//!
//! ```no_run
//! use batchinf::{BatcherConfig, Predictor, get_batcher};
//! use std::num::{NonZeroU8, NonZeroU32};
//! use std::sync::Arc;
//! use std::time::Duration;
//!
//! #[derive(Clone)]
//! struct EchoModel;
//!
//! #[derive(Debug, Clone)]
//! struct ModelError;
//!
//! impl std::fmt::Display for ModelError {
//!     fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
//!         write!(f, "model error")
//!     }
//! }
//!
//! impl std::error::Error for ModelError {}
//!
//! impl Predictor for EchoModel {
//!     type Input = Vec<f32>;
//!     type Output = Vec<f32>;
//!     type Error = ModelError;
//!
//!     fn predict_batch(&mut self, inputs: Vec<Vec<f32>>) -> Result<Vec<Vec<f32>>, ModelError> {
//!         // Run your model here. Each output must correspond to the input at the same index.
//!         Ok(inputs)
//!     }
//! }
//!
//! #[tokio::main(flavor = "multi_thread")]
//! async fn main() {
//!     let batcher = get_batcher(
//!         // Called on each worker's inference thread to build that worker's predictor.
//!         Arc::new(|_worker_id| Ok::<_, ModelError>(EchoModel)),
//!         // Batches of up to 32 requests; a partial batch fires after 10ms. Every other option,
//!         // including the metrics hook, has a default, see `BatcherConfig::builder`.
//!         BatcherConfig::builder(NonZeroU32::new(32).unwrap(), Duration::from_millis(10))
//!             .pool_size(NonZeroU8::new(1).unwrap())
//!             .build(),
//!     )
//!     .await
//!     .expect("workers failed to start");
//!
//!     match batcher.predict(vec![1.0_f32, 2.0, 3.0]).await {
//!         Ok(embedding) => println!("{embedding:?}"),
//!         Err(e) => eprintln!("Error: {e}"),
//!     }
//! }
//! ```

pub(crate) mod batcher;
pub(crate) mod config;
pub(crate) mod error;
pub(crate) mod observability;
pub(crate) mod pool;
pub(crate) mod predictor;
pub(crate) mod setup;
pub(crate) mod shutdown;
pub(crate) mod state;
pub(crate) mod time;
pub(crate) mod types;
pub(crate) mod worker;

pub use batcher::Batchinf;
pub use config::{BatcherConfig, BatcherConfigBuilder};
pub use error::{BatchConfigError, BatchinfError, StartupError};
pub use observability::{BatchTrigger, BatcherMetrics};
pub use predictor::{Predictor, PredictorFactory};
pub use setup::get_batcher;
pub use shutdown::ShutdownWaiter;
pub use state::{PredictorStatus, WorkerSnapshot, WorkerStatus};
