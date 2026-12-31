use crate::{
    error::BatchinfError,
    observability::{InfBatchMetrics, MetricsHandle},
    predictor::Predictor,
    types::{InferenceResult, OutputSender},
};
use std::sync::Arc;

/// Send the output back out to user code through the oneshot sender.
/// Delegates to sending errors when the batch is unsuccessful.
pub(super) fn send_output<P: Predictor>(
    output: InferenceResult<P>,
    senders: Vec<OutputSender<P>>,
    metrics: InfBatchMetrics,
    obs: &MetricsHandle,
    worker_id: u8,
) {
    // When user defined predict errors, dispatch to error handler.
    let batch = match output {
        // Ensure that the predictors output buffer matches the number of senders we have.
        // This is a user error, so the user defined error is overridden.
        Ok(b) if b.len() != senders.len() => {
            send_errors::<P>(
                BatchinfError::InvalidPredictorOutput,
                senders,
                metrics,
                obs,
                worker_id,
            );
            return;
        }
        Ok(b) => b,
        // User defined error, so P::Error is propagated forward.
        Err(e) => {
            let err = Arc::new(e);
            send_errors::<P>(
                BatchinfError::InferenceError(err),
                senders,
                metrics,
                obs,
                worker_id,
            );
            return;
        }
    };

    obs.batch_complete_ok(worker_id, metrics);

    for (res, send) in batch.into_iter().zip(senders) {
        // Ignoring error here as receiver might have been closed due to timeout,
        // which is a valid state.
        let _ = send.send(Ok(res));
    }
}

/// Send `error` to all callers in the batch.
pub(super) fn send_errors<P: Predictor>(
    error: BatchinfError<P::Error>,
    senders: Vec<OutputSender<P>>,
    metrics: InfBatchMetrics,
    obs: &MetricsHandle,
    worker_id: u8,
) {
    obs.batch_complete_err(worker_id, metrics);
    for sender in senders.into_iter() {
        let e = Err(error.clone());
        // Ignoring error here as receiver might have been closed due to timeout,
        // which is a valid state.
        let _ = sender.send(e);
    }
}

/// Send `BatchinfError::InternalError` when a worker crashes to all waiting senders.
pub(super) fn send_errors_on_crash<P: Predictor>(senders: Vec<OutputSender<P>>) {
    let error = BatchinfError::InternalError;
    for sender in senders.into_iter() {
        let e = Err(error.clone());
        // Ignoring error here as receiver might have been closed due to timeout,
        // which is a valid state.
        let _ = sender.send(e);
    }
}
