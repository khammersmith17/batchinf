use crate::{
    error::{BatchinfError, StartupError},
    observability::BatchTrigger,
    predictor::Predictor,
    worker::buffer::WorkerBuffer,
};
use std::{num::NonZeroU32, sync::Arc};

use tokio::sync::{
    Notify,
    mpsc::{Receiver as TokioReceiver, Sender as TokioSender},
    oneshot::Sender as OneshotSender,
};

pub(crate) type Notifier = Arc<Notify>;

// Oneshot channel type to send inference results back to callers.
pub(crate) type OutputSender<P> =
    OneshotSender<Result<<P as Predictor>::Output, BatchinfError<<P as Predictor>::Error>>>;
// Typed channel for funneling inference requests to worker pools.
pub(crate) type InputReceiver<P> = TokioReceiver<
    FunnelMessage<<P as Predictor>::Input, <P as Predictor>::Output, <P as Predictor>::Error>,
>;
// The result of a batch.
pub(crate) type InferenceResult<P> = Result<Vec<<P as Predictor>::Output>, <P as Predictor>::Error>;
// Channel that forwads batches that are ready for inference.
pub(crate) type JobSender<P> = TokioSender<WorkerBuffer<P>>;

/// Reports the outcome of a worker's first predictor build to `get_batcher`.
pub(crate) type StartAckSender<E> = TokioSender<Result<(), StartupError<E>>>;

/// Construction of the message that is routed to a worker's queue.
pub(crate) struct FunnelMessage<Input, Output, Error: Send + Sync + std::error::Error + 'static> {
    pub(crate) input: Input,
    pub(crate) tx: OneshotSender<Result<Output, BatchinfError<Error>>>,
}

// Result of a try_push, where queueing an inference request is retryable.
pub(crate) type TryPushResult<Input, Output, Error> =
    Result<(), (FunnelMessage<Input, Output, Error>, BatchinfError<Error>)>;

#[derive(Debug, Clone, Copy)]
pub(crate) struct PreferredBatchSizes {
    size: usize,
    // Store the sizes inline.
    batch_sizes: [usize; Self::MAX_PREFERRED_BATCH_SIZES],
}

/// Represents a preferred batch size configuration.
pub(crate) struct PreferredBatchSize {
    pub(crate) size_idx: usize,
    pub(crate) size: usize,
}

impl From<PreferredBatchSize> for BatchTrigger {
    fn from(_outcome: PreferredBatchSize) -> BatchTrigger {
        BatchTrigger::PreferredSize
    }
}

const _: () = assert!(PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES == u8::BITS as usize);
impl PreferredBatchSizes {
    pub(crate) const MAX_PREFERRED_BATCH_SIZES: usize = 8_usize;

    /// Assumes that preferred_sizes contains only unique values and is sorted.
    /// This should be validated when building the config.
    pub(crate) fn new(preferred_sizes: Vec<NonZeroU32>) -> PreferredBatchSizes {
        let size = preferred_sizes.len();
        let mut batch_sizes = [0_usize; Self::MAX_PREFERRED_BATCH_SIZES];
        preferred_sizes
            .into_iter()
            .enumerate()
            .for_each(|(i, s)| batch_sizes[i] = s.get() as usize);
        PreferredBatchSizes { size, batch_sizes }
    }

    /// Determines if a preferred batch size is met by the `current_size`.
    #[inline]
    pub(crate) fn is_preferred_size_met(&self, current_size: usize) -> Option<PreferredBatchSize> {
        let point = self.batch_sizes[..self.size].partition_point(|&size| size <= current_size);
        if point == 0 {
            return None;
        }
        Some(PreferredBatchSize {
            size: self.batch_sizes[point - 1],
            size_idx: point - 1,
        })
    }

    /// The position of `size` in the sorted preferred sizes, if applicable.
    #[inline]
    pub(crate) fn position(&self, size: usize) -> Option<usize> {
        self.batch_sizes[..self.size].binary_search(&size).ok()
    }
}
