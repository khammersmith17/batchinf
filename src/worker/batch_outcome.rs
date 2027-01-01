use super::buffer::WorkerBuffer;
use crate::{observability::BatchTrigger, predictor::Predictor, types::PreferredBatchSize};

/// Describes why a batch was not filled.
#[derive(PartialEq)]
pub(super) enum BatchEarlyReturnType {
    Crash,
    Shutdown,
}

/// Describes the trigger for an entire batch.
pub(super) enum EntireBatchOutcome {
    Capacity,
    Timeout,
}

impl From<EntireBatchOutcome> for BatchTrigger {
    fn from(outcome: EntireBatchOutcome) -> BatchTrigger {
        match outcome {
            EntireBatchOutcome::Capacity => BatchTrigger::Capacity,
            EntireBatchOutcome::Timeout => BatchTrigger::Timeout,
        }
    }
}

/// Describes the outcome of a batch fill.
pub(super) enum BatchOutcome {
    /// All queued requests where scheduled for inference.
    EntireBatch(EntireBatchOutcome),
    /// Conditions for a preferred batch size were met.
    PreferredSize(PreferredBatchSize),
    BatchWeight,
    /// Returned early and the batch was not filled.
    EarlyExit(BatchEarlyReturnType),
}

/// How accumulating a batch ended.
pub(super) enum BatchStatus<P: Predictor> {
    /// The batch is ready to hand to the inference thread.
    Ready {
        buffer: WorkerBuffer<P>,
        trigger: BatchTrigger,
    },
    /// All requests are flushed back to the caller as Err when the batch cannot be processed
    /// successfully. This will be due to a predictor crash.
    Flushed,
    /// The request channel closed, so the worker is shutting down. Any requests left in the
    /// batch were already cancelled, since a live request holds a handle that keeps the channel
    /// open.
    ///
    /// Also occurs when the predictor crashes, but no requests have been queued.
    /// To a caller, it means that work cannot continue on this worker, either due to a graceful
    /// or forced shutdown.
    Exit,
}

/// How handing a ready batch to the inference thread ended.
pub(super) enum BatchHandoffResult {
    /// The batch is in the job channel.
    Sent,
    /// The predictor stopped being `Alive` while the batch waited for the job slot, so the batch
    /// and every request waiting in the request channel were failed with `InternalError`.
    Flushed,
    /// The job channel's receiver is gone: the inference thread has exited, either because its
    /// predictor is `Dead` or because it panicked outside `predict_batch`.
    Dead,
}
