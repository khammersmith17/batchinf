pub(crate) mod emission;
pub(crate) use emission::{InfBatchMetrics, MetricsHandle, construct_panic_message};
use tokio::time::Duration;

/// Enum describing what triggered a batch to fire.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum BatchTrigger {
    /// The batch reached `batch_size` requests.
    Capacity,
    /// `batch_timeout` elapsed since the first request of the batch, before it filled up.
    Timeout,
    /// When a Predictor is idle and a preferred batch size is satisfied.
    PreferredSize,
    /// When the sum of inference requests weights, as defined by
    /// [Predictor::input_weight](crate::predictor::Predictor::input_weight), exceeds the configured max.
    MaxWeight,
}

/// Hooks for reporting batcher metrics to any backend. Implement this trait and pass it to
/// [`BatcherConfigBuilder::metrics`](`crate::BatcherConfigBuilder::metrics`).
///
/// Every method defaults to a no-op, so implement only the hooks you need.
///
/// # Contract
///
/// Every hook is called on one dedicated metrics thread, `batchinf-metrics`, one call at a time.
/// Where an event happens, on a worker's batching task or inference thread or in the caller's
/// `predict_with_timeout`, it is only queued, without waiting; the metrics thread then calls the
/// hook. So a hook never runs on the async runtime or on an inference thread, and a slow hook
/// never delays batching or inference.
///
/// That has some consequences:
///
/// - **Hooks run asynchronously.** A hook can run after the request that caused it has returned
///   to its caller, so do not expect a metric to be up to date the moment
///   [`predict`](`crate::Batchinf::predict`) returns. Once the
///   [`ShutdownWaiter`](`crate::ShutdownWaiter`) resolves, every queued event has been delivered.
/// - **Order.** Events from one worker arrive in the order they happened, apart from counted
///   events (see below). Events from different workers, and timeouts from callers, are
///   interleaved.
/// - **Slow hooks lose events.** If hooks fall behind until the queue holds
///   [`metrics_queue_size`](`crate::BatcherConfig::metrics_queue_size`) events, new events are
///   dropped until there is room, without notice. Two kinds are never dropped:
///   [`on_worker_panic`](Self::on_worker_panic) and
///   [`on_request_timeout`](Self::on_request_timeout). When the queue is full they are counted
///   instead, and delivered once the metrics thread catches up, so they can arrive after events
///   that happened later. A blocked hook also delays shutdown, since the
///   [`ShutdownWaiter`](`crate::ShutdownWaiter`) waits for every queued and counted event to be
///   delivered.
/// - **Thread safety.** The implementation is shared with the metrics thread through an `Arc`, so
///   it must be `Send + Sync`, and the hooks take `&self`.
///
/// A panic in a hook is caught and logged as a warning, inside a `batchinf_metrics` span, that
/// names the hook and carries the panic message and the `worker_id` of the worker the event came
/// from. A counted worker panic has no `worker_id`, so the warning for it has none either; the
/// predictor's own panic is still logged with its worker. Only that call's event is lost: the metrics thread carries on with the next, and the
/// workers and callers are not affected. Hooks should still not panic: the default panic hook
/// prints every panic to stderr, and in builds with `panic = "abort"` a panic cannot be caught
/// and aborts the process.
#[allow(unused_variables)]
pub trait BatcherMetrics: Send + Sync + 'static {
    /// Fires when a batch is handed to the inference thread. Takes in the trigger type,
    /// [BatchTrigger]. This may provide some information that can help tune the batch size and
    /// the timeout for a batch.
    ///
    /// A batch that is failed instead of run, because its worker's predictor panicked or died, is
    /// not reported. If the inference thread is busy with a batch already queued, this fires
    /// once there is room, which can be a while after the batch filled or timed out.
    ///
    /// `batch_size` is the number of requests accumulated when the batch fired or the size of the
    /// preferred batch. Requests that were cancelled while waiting are removed just before inference,
    /// so the size reported by [`on_batch_complete_ok`](BatcherMetrics::on_batch_complete_ok) and
    /// [`on_batch_complete_err`](BatcherMetrics::on_batch_complete_err) can be smaller, and a
    /// batch whose requests were all cancelled reports no completion at all.
    fn on_batch_trigger(&self, batch_size: usize, trigger: BatchTrigger) {}

    /// Fires after a batch completes successfully.
    ///
    /// `latency` is the wall-clock time spent inside
    /// [`Predictor::predict_batch`](`crate::predictor::Predictor::predict_batch`) only. It excludes
    /// time queued in the batcher and result delivery, so it reflects the cost of the predictor
    /// implementation at this batch size. Use it to profile and tune the predictor; measure
    /// per-request latency around [`Batchinf::predict`](`crate::batcher::Batchinf::predict`)
    /// instead.
    fn on_batch_complete_ok(&self, batch_size: usize, latency: tokio::time::Duration) {}

    /// Fires after a batch completes with an error: either
    /// [`Predictor::predict_batch`](`crate::predictor::Predictor::predict_batch`) returned `Err`,
    /// or it returned a different number of outputs than inputs.
    ///
    /// `latency` is measured the same way as in
    /// [`on_batch_complete_ok`](BatcherMetrics::on_batch_complete_ok): time spent inside
    /// `predict_batch` only. Slow failures, such as device timeouts or out-of-memory errors at
    /// large batch sizes, show up here.
    fn on_batch_complete_err(&self, batch_size: usize, latency: tokio::time::Duration) {}

    /// Fires when a call to
    /// [`Batchinf::predict_with_timeout`](`crate::batcher::Batchinf::predict_with_timeout`) times
    /// out, whether the request was still waiting for room in a worker's queue, was queued, or was
    /// already running.
    fn on_request_timeout(&self) {}

    /// Reports the number of requests waiting in one worker's queue, not yet pulled into a batch.
    ///
    /// Emitted per worker at batch boundaries: when a batch is handed to the inference thread,
    /// and again once the hand-off completes, which captures any backlog that built up while the
    /// inference thread was busy or rebuilding. Nothing is emitted while a worker is idle, so
    /// treat this as a gauge that keeps its last value. Aggregate across workers as needed: the
    /// maximum shows whether any single worker is backed up, the sum shows total backlog.
    fn on_queue_depth(&self, worker_id: u8, queue_depth: usize) {}

    /// Fires when
    /// [`Predictor::predict_batch`](`crate::predictor::Predictor::predict_batch`) panics. The
    /// event is queued before the predictor is rebuilt from the factory, but like every hook, it
    /// runs on the metrics thread, so the rebuild may already be under way or finished.
    fn on_worker_panic(&self) {}

    /// Fires when a request is scheduled for inference after the batch it falls in is triggered. Provides the
    /// duration that the request sat in the queue. This includes requests that were cancelled from
    /// a timeout when calling [`Batchinf::predict_with_timeout`](`crate::batcher::Batchinf::predict_with_timeout`).
    ///
    /// In the case of a cancelled request from a timeout, the metric emitted is the duration the
    /// request would have waited if not cancelled.
    ///
    /// The duration measured is between the request being submitted and when it
    /// is scheduled for inference, thus it includes the time waiting for a slot in the queue plus
    /// the time sitting in the queue.
    ///
    /// A batch's durations are delivered together, as one event, with one call per request. A
    /// panic in one call loses only that request's duration; the rest of the batch is still
    /// reported.
    fn on_request_queue_duration(&self, queued_time: Duration) {}
}

// Implementations are not required to be `Debug`, since metrics backends often hold handles that
// are not. Implementing it on the trait object instead keeps `#[derive(Debug)]` working on every
// type that holds an `Arc<dyn BatcherMetrics>`, such as `BatcherConfig`.
impl std::fmt::Debug for dyn BatcherMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("dyn BatcherMetrics")
    }
}
