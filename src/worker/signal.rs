use crate::types::Notifier;
use std::sync::Arc;

#[derive(Debug)]
pub(super) struct PredictorSignals {
    // Signal to accumulator thread when predictor panics so queued requests are discarded and
    // forward Err back to the caller.
    pub(super) panic_signal: Notifier,
    // Signal to notify accumulator when the predictor is idle and is ready for work.
    pub(super) idle_signal: Notifier,
    // Signal to request routers when the predictor can/cannot accept work.
    pub(super) router_signal: Notifier,
}

impl Clone for PredictorSignals {
    fn clone(&self) -> Self {
        PredictorSignals {
            panic_signal: Arc::clone(&self.panic_signal),
            idle_signal: Arc::clone(&self.idle_signal),
            router_signal: Arc::clone(&self.router_signal),
        }
    }
}
