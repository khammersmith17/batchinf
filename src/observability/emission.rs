use super::{BatchTrigger, BatcherMetrics};
use crate::{shutdown::ShutdownSender, types::QueuedTimeBuffer};
use std::{
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread::Builder,
};
use tokio::{
    sync::mpsc::{Receiver, Sender, channel, error::TrySendError},
    time::{Duration, Instant},
};
use tracing::{error, info_span};

/// Extracts the message from a caught panic's payload, for logging.
pub(crate) fn construct_panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("<unable to coerce panic message to string>")
}

pub(crate) mod emitters {
    use super::{BatchTrigger, BatcherMetrics, InfBatchMetrics, construct_panic_message};
    use crate::types::QueuedTimeBuffer;

    use tokio::time::Instant;

    // Callback names to log when a callback panics.
    const ON_BATCH_TRIGGER: &str = "on_batch_trigger";
    const ON_BATCH_COMPLETE_OK: &str = "on_batch_complete_ok";
    const ON_BATCH_COMPLETE_ERR: &str = "on_batch_complete_err";
    const ON_REQUEST_TIMEOUT: &str = "on_request_timeout";
    const ON_QUEUE_DEPTH: &str = "on_queue_depth";
    const ON_WORKER_PANIC: &str = "on_worker_panic";
    const ON_REQUEST_QUEUE_DURATION: &str = "on_request_queue_duration";

    /// User defined code that could panic.
    /// Take in a closure that wraps the observability callback and captures a possible panic.
    /// A caught panic is logged with the callback's name, the panic message, and the worker the
    /// event came from, if any.
    fn catch_emission_panic<F: FnOnce()>(hook: &'static str, worker_id: Option<u8>, f: F) {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
            // `None` records no `worker_id` field at all.
            tracing::warn!(
                hook,
                worker_id,
                panic = construct_panic_message(&*payload),
                "BatcherMetrics callback panicked; the panic was caught"
            );
        }
    }

    pub(crate) fn emit_request_queue_duration(
        obs: &dyn BatcherMetrics,
        worker_id: u8,
        queued_times: QueuedTimeBuffer,
        dispatched_ts: Instant,
    ) {
        // Caught per request, so a panic loses only that request's duration, not the rest of the
        // batch's.
        for ts in queued_times.into_iter() {
            let queued_duration = dispatched_ts.duration_since(ts);
            catch_emission_panic(ON_REQUEST_QUEUE_DURATION, Some(worker_id), || {
                obs.on_request_queue_duration(queued_duration)
            });
        }
    }

    // The only event without a worker: it happens on the caller's side.
    pub(crate) fn emit_on_request_timeout(obs: &dyn BatcherMetrics) {
        catch_emission_panic(ON_REQUEST_TIMEOUT, None, || obs.on_request_timeout());
    }

    pub(crate) fn emit_batch_start(
        obs: &dyn BatcherMetrics,
        worker_id: u8,
        trigger_type: BatchTrigger,
        size: usize,
    ) {
        catch_emission_panic(ON_BATCH_TRIGGER, Some(worker_id), || {
            obs.on_batch_trigger(size, trigger_type)
        });
    }

    pub(crate) fn emit_inference_ok(
        obs: &dyn BatcherMetrics,
        worker_id: u8,
        metrics: InfBatchMetrics,
    ) {
        let InfBatchMetrics { size, latency } = metrics;
        catch_emission_panic(ON_BATCH_COMPLETE_OK, Some(worker_id), || {
            obs.on_batch_complete_ok(size, latency)
        });
    }

    pub(crate) fn emit_inference_err(
        obs: &dyn BatcherMetrics,
        worker_id: u8,
        metrics: InfBatchMetrics,
    ) {
        let InfBatchMetrics { size, latency } = metrics;
        catch_emission_panic(ON_BATCH_COMPLETE_ERR, Some(worker_id), || {
            obs.on_batch_complete_err(size, latency)
        });
    }

    pub(crate) fn emit_worker_panic(obs: &dyn BatcherMetrics, worker_id: Option<u8>) {
        catch_emission_panic(ON_WORKER_PANIC, worker_id, || obs.on_worker_panic());
    }

    pub(crate) fn emit_queue_depth(obs: &dyn BatcherMetrics, worker_id: u8, depth: usize) {
        catch_emission_panic(ON_QUEUE_DEPTH, Some(worker_id), || {
            obs.on_queue_depth(worker_id, depth)
        });
    }
}

pub(crate) struct InfBatchMetrics {
    pub(crate) size: usize,
    pub(crate) latency: tokio::time::Duration,
}

/// One [`BatcherMetrics`] hook call, sent to the metrics task instead of calling the hook where the
/// event happens. Each variant carries that hook's arguments, and every event raised by a worker
/// carries its `worker_id`, so a panic in the hook is logged against that worker.
#[derive(Debug)]
pub(crate) enum MetricsEvent {
    /// [`BatcherMetrics::on_batch_trigger`]: a batch was handed to the inference thread.
    BatchTrigger {
        worker_id: u8,
        batch_size: usize,
        trigger: BatchTrigger,
    },
    /// [`BatcherMetrics::on_batch_complete_ok`]: a batch completed successfully.
    BatchCompleteOk {
        worker_id: u8,
        batch_size: usize,
        latency: Duration,
    },
    /// [`BatcherMetrics::on_batch_complete_err`]: a batch completed with an error.
    BatchCompleteErr {
        worker_id: u8,
        batch_size: usize,
        latency: Duration,
    },
    /// [`BatcherMetrics::on_queue_depth`]: the number of requests waiting in a worker's queue.
    QueueDepth { worker_id: u8, depth: usize },
    /// [`BatcherMetrics::on_request_queue_duration`], once per entry in `queued`: when each
    /// request in a batch was submitted, and when the batch was handed off. The durations are
    /// worked out on the metrics task, so the batching task only moves the timestamps.
    QueueDurations {
        worker_id: u8,
        queued: QueuedTimeBuffer,
        dispatched: Instant,
    },
    /// [`BatcherMetrics::on_request_timeout`]: a `predict_with_timeout` call timed out. Raised by
    /// the caller, not a worker, so it has no `worker_id`.
    RequestTimeout,
    /// [`BatcherMetrics::on_worker_panic`]: `predict_batch` panicked.
    WorkerPanic { worker_id: u8 },
}

#[derive(Debug, Default)]
struct PendingCounts {
    timeout: AtomicU64,
    panic: AtomicU64,
}

#[derive(Debug, Clone)]
pub(crate) struct MetricsHandle {
    tx: Option<Sender<MetricsEvent>>,
    pending: Arc<PendingCounts>,
}

impl MetricsHandle {
    pub(crate) fn new(
        obs: Option<Arc<dyn BatcherMetrics>>,
        size: NonZeroUsize,
        shutdown_tx: ShutdownSender,
    ) -> MetricsHandle {
        let pending = Arc::new(PendingCounts::default());
        let Some(obs) = obs else {
            return MetricsHandle { tx: None, pending };
        };
        let (tx, rx) = channel::<MetricsEvent>(size.get());
        let pending_rx = Arc::clone(&pending);

        let spawned = Builder::new()
            .name("batchinf-metrics".into())
            .spawn(move || {
                // Capture the shutdown sender so all metrics are emitted on graceful shutdown.
                metrics_thread(rx, obs, pending_rx);
                // When metrics thread exits, drop the sender so the application can exit.
                drop(shutdown_tx);
            });
        match spawned {
            // The thread exits once every handle, and so every sender, has been dropped.
            Ok(_detached) => MetricsHandle {
                tx: Some(tx),
                pending,
            },
            Err(err) => {
                // Without the thread nothing would receive the events, so run without metrics
                // rather than fail every `submit`.
                error!(error = %err, "could not start the metrics thread; metrics are disabled");
                MetricsHandle { tx: None, pending }
            }
        }
    }

    /// [`BatcherMetrics::on_batch_trigger`].
    #[inline]
    pub(crate) fn batch_trigger(&self, worker_id: u8, trigger: BatchTrigger, batch_size: usize) {
        self.submit(MetricsEvent::BatchTrigger {
            worker_id,
            batch_size,
            trigger,
        });
    }

    /// [`BatcherMetrics::on_batch_complete_ok`].
    #[inline]
    pub(crate) fn batch_complete_ok(&self, worker_id: u8, metrics: InfBatchMetrics) {
        let InfBatchMetrics { size, latency } = metrics;
        self.submit(MetricsEvent::BatchCompleteOk {
            worker_id,
            batch_size: size,
            latency,
        });
    }

    /// [`BatcherMetrics::on_batch_complete_err`].
    #[inline]
    pub(crate) fn batch_complete_err(&self, worker_id: u8, metrics: InfBatchMetrics) {
        let InfBatchMetrics { size, latency } = metrics;
        self.submit(MetricsEvent::BatchCompleteErr {
            worker_id,
            batch_size: size,
            latency,
        });
    }

    /// [`BatcherMetrics::on_queue_depth`].
    #[inline]
    pub(crate) fn queue_depth(&self, worker_id: u8, depth: usize) {
        self.submit(MetricsEvent::QueueDepth { worker_id, depth });
    }

    /// [`BatcherMetrics::on_request_queue_duration`], for each request in a batch handed off at
    /// `dispatched`.
    #[inline]
    pub(crate) fn queue_durations(
        &self,
        worker_id: u8,
        queued: QueuedTimeBuffer,
        dispatched: Instant,
    ) {
        self.submit(MetricsEvent::QueueDurations {
            worker_id,
            queued,
            dispatched,
        });
    }

    /// [`BatcherMetrics::on_request_timeout`].
    #[inline]
    pub(crate) fn request_timeout(&self) {
        self.submit(MetricsEvent::RequestTimeout);
    }

    /// [`BatcherMetrics::on_worker_panic`].
    #[inline]
    pub(crate) fn worker_panic(&self, worker_id: u8) {
        self.submit(MetricsEvent::WorkerPanic { worker_id });
    }

    fn submit(&self, event: MetricsEvent) {
        if let Some(ref handle) = self.tx
            && let Err(e) = handle.try_send(event)
        {
            match e {
                TrySendError::Full(event) => match event {
                    MetricsEvent::RequestTimeout => {
                        self.pending.timeout.fetch_add(1, Ordering::Relaxed);
                    }
                    MetricsEvent::WorkerPanic { .. } => {
                        self.pending.panic.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {} // other metrics are dropped
                },
                TrySendError::Closed(_) => {}
            }
        }
    }
}

/// Metrics emission loop, dispatched on a std Thread when the user provides an observability
/// implementation.
fn metrics_thread(
    mut rx: Receiver<MetricsEvent>,
    obs: Arc<dyn BatcherMetrics>,
    pending_counts: Arc<PendingCounts>,
) {
    // Logs from this thread, such as a caught hook panic, are inside this span. The worker an
    // event came from is on the log event itself, as `worker_id`.
    let _span = info_span!("batchinf_metrics").entered();
    let obs: &dyn BatcherMetrics = &*obs;
    while let Some(event) = rx.blocking_recv() {
        match event {
            MetricsEvent::BatchTrigger {
                worker_id,
                batch_size,
                trigger,
            } => emitters::emit_batch_start(obs, worker_id, trigger, batch_size),
            MetricsEvent::BatchCompleteOk {
                worker_id,
                batch_size,
                latency,
            } => emitters::emit_inference_ok(
                obs,
                worker_id,
                InfBatchMetrics {
                    size: batch_size,
                    latency,
                },
            ),
            MetricsEvent::BatchCompleteErr {
                worker_id,
                batch_size,
                latency,
            } => emitters::emit_inference_err(
                obs,
                worker_id,
                InfBatchMetrics {
                    size: batch_size,
                    latency,
                },
            ),
            MetricsEvent::QueueDepth { worker_id, depth } => {
                emitters::emit_queue_depth(obs, worker_id, depth)
            }
            MetricsEvent::QueueDurations {
                worker_id,
                queued,
                dispatched,
            } => emitters::emit_request_queue_duration(obs, worker_id, queued, dispatched),
            MetricsEvent::RequestTimeout => emitters::emit_on_request_timeout(obs),
            MetricsEvent::WorkerPanic { worker_id } => {
                emitters::emit_worker_panic(obs, Some(worker_id))
            }
        }
        drain_pending_metrics(&pending_counts, obs);
    }

    // Drain again after metrics loop exits.
    drain_pending_metrics(&pending_counts, obs);
}

fn drain_pending_metrics(pending: &PendingCounts, obs: &dyn BatcherMetrics) {
    let n = pending.panic.swap(0, Ordering::Relaxed);
    for _ in 0..n {
        // Worker id is unknown here, but that is ok.
        emitters::emit_worker_panic(obs, None);
    }

    let n = pending.timeout.swap(0, Ordering::Relaxed);
    for _ in 0..n {
        emitters::emit_on_request_timeout(obs);
    }
}
