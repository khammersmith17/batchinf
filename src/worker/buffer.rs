use crate::{
    predictor::Predictor,
    types::{FunnelMessage, InferenceBatch, InputBuffer, QueuedTimeBuffer, SenderBuffer},
};

/// Buffer for inference input and the senders.
///
/// Inference requests and sender to hand back are element wise pairs.
pub(crate) struct WorkerBuffer<P: Predictor> {
    sender_buffer: SenderBuffer<P>,
    input_buffer: InputBuffer<P>,
    queued_time_buffer: QueuedTimeBuffer,
    // Prefix sum of the cumulitive batch weight.
    cum_weight: Vec<u64>,
}

impl<P: Predictor> WorkerBuffer<P> {
    pub(super) fn new(cap: usize) -> WorkerBuffer<P> {
        WorkerBuffer {
            sender_buffer: Vec::with_capacity(cap),
            input_buffer: Vec::with_capacity(cap),
            queued_time_buffer: Vec::with_capacity(cap),
            cum_weight: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(super) fn swap_replace(&mut self) -> WorkerBuffer<P> {
        let cap = self.cap();
        std::mem::replace(self, WorkerBuffer::new(cap))
    }

    pub(super) fn push(&mut self, msg: FunnelMessage<P::Input, P::Output, P::Error>) {
        let FunnelMessage {
            input,
            tx,
            queue_ts,
            weight,
        } = msg;
        self.sender_buffer.push(tx);
        self.input_buffer.push(input);
        self.queued_time_buffer.push(queue_ts);
        // Large assigned weights _could_ overflow.
        self.cum_weight
            .push(self.current_weight().saturating_add(weight));
        self.assert_buffer_lengths();
    }

    #[inline]
    pub(super) fn current_weight(&self) -> u64 {
        *self.cum_weight.last().unwrap_or(&0_u64)
    }

    /// When a buffer reaches the max batch weight, it is overflowed by a single request that
    /// violates the constraint, so all requests except the most recently queued request are taken.
    #[inline]
    pub(super) fn take_on_weight_spill(&mut self) -> WorkerBuffer<P> {
        let curr_size = self.len();
        if curr_size == 1_usize {
            self.swap_replace()
        } else {
            self.take_front(curr_size - 1)
        }
    }

    /// Take a subset of a batch when a preferred batch size is satisfied, returning the first
    /// `batch_size` items.
    pub(super) fn take_front(&mut self, batch_size: usize) -> WorkerBuffer<P> {
        let mut new = Self::new(self.cap());
        // Move the remaining inference requests to the new copy, draining from the current buffer.
        new.sender_buffer
            .extend(self.sender_buffer.drain(batch_size..));
        new.input_buffer
            .extend(self.input_buffer.drain(batch_size..));
        new.queued_time_buffer
            .extend(self.queued_time_buffer.drain(batch_size..));
        // Remove the triggered batches cum weight from the leftover samples.
        let live_weight = self.cum_weight[batch_size - 1];
        new.cum_weight
            .extend(self.cum_weight.drain(batch_size..).map(|w| w - live_weight));

        // Replace the current buffer with the new buffer.
        std::mem::replace(self, new)
    }

    fn assert_buffer_lengths(&self) {
        debug_assert!(
            self.input_buffer.len() == self.sender_buffer.len()
                && self.sender_buffer.len() == self.queued_time_buffer.len()
                && self.queued_time_buffer.len() == self.cum_weight.len()
        );
    }

    // Returns the number of items in the buffer.
    pub(super) fn len(&self) -> usize {
        self.assert_buffer_lengths();
        self.input_buffer.len()
    }

    // Returns the capacity of the buffer.
    #[inline]
    fn cap(&self) -> usize {
        self.assert_buffer_lengths();
        self.input_buffer.capacity()
    }

    // Returns true if the buffer is empty.
    pub(super) fn is_empty(&self) -> bool {
        self.assert_buffer_lengths();
        self.input_buffer.is_empty()
    }

    // Consumes the buffer, returning the inputs and their result senders in matching order.
    pub(super) fn split(self) -> (InferenceBatch<P>, QueuedTimeBuffer) {
        let Self {
            input_buffer,
            sender_buffer,
            queued_time_buffer,
            ..
        } = self;
        let batch = InferenceBatch {
            input_buffer,
            sender_buffer,
        };
        (batch, queued_time_buffer)
    }
}

#[cfg(test)]
mod test_buffer {
    use super::WorkerBuffer;
    use crate::{predictor::Predictor, types::FunnelMessage};

    #[derive(Debug)]
    struct DummyError;

    impl std::fmt::Display for DummyError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Error")
        }
    }

    impl std::error::Error for DummyError {}

    struct Dummy;

    impl Predictor for Dummy {
        type Input = usize;
        type Output = usize;
        type Error = DummyError;

        fn predict_batch(
            &mut self,
            input: Vec<Self::Input>,
        ) -> Result<Vec<Self::Output>, Self::Error> {
            Ok(input)
        }
    }
    #[test]
    fn test_filter_event_count() {
        let size = 24_usize;
        // only even idxs
        let mut buffer: WorkerBuffer<Dummy> = WorkerBuffer::new(size);

        let mut recv_vec = Vec::new();

        for i in 0..size {
            let (tx, rx) = tokio::sync::oneshot::channel::<
                Result<usize, crate::error::BatchinfError<DummyError>>,
            >();
            buffer.push(FunnelMessage::new(i, tx, 1));
            if i % 2 == 0 {
                recv_vec.push(rx)
            }
        }
        // Requests are filtered on the inference thread, after the buffer is split.
        let (mut batch, _queued_times) = buffer.split();
        batch.filter_canceled();
        let mut input_buffer = batch.input_buffer;
        let base: Vec<usize> = (0..size).filter(|v| v % 2 == 0).collect();
        input_buffer.sort();
        assert_eq!(base, input_buffer);
    }

    #[test]
    fn test_filter_odd_count() {
        let size = 25_usize;
        // only even idxs
        let mut buffer: WorkerBuffer<Dummy> = WorkerBuffer::new(size);

        let mut recv_vec = Vec::new();

        for i in 0..size {
            let (tx, rx) = tokio::sync::oneshot::channel::<
                Result<usize, crate::error::BatchinfError<DummyError>>,
            >();
            buffer.push(FunnelMessage::new(i, tx, 1));
            if i % 2 == 1 {
                recv_vec.push(rx)
            }
        }
        // Requests are filtered on the inference thread, after the buffer is split.
        let (mut batch, _queued_times) = buffer.split();
        batch.filter_canceled();
        let mut input_buffer = batch.input_buffer;
        let base: Vec<usize> = (0..size).filter(|v| v % 2 == 1).collect();
        input_buffer.sort();
        assert_eq!(base, input_buffer);
    }

    #[test]
    fn test_filter_uneven() {
        let size = 50_usize;
        // only even idxs
        let mut buffer: WorkerBuffer<Dummy> = WorkerBuffer::new(size);

        let mut recv_vec = Vec::new();

        for i in 0..size {
            let (tx, rx) = tokio::sync::oneshot::channel::<
                Result<usize, crate::error::BatchinfError<DummyError>>,
            >();
            buffer.push(FunnelMessage::new(i, tx, 1));
            if i % 3 == 0 {
                recv_vec.push(rx)
            }
        }
        // Requests are filtered on the inference thread, after the buffer is split.
        let (mut batch, _queued_times) = buffer.split();
        batch.filter_canceled();
        let mut input_buffer = batch.input_buffer;
        let base: Vec<usize> = (0..size).filter(|v| v % 3 == 0).collect();
        input_buffer.sort();
        assert_eq!(base, input_buffer);
    }

    #[test]
    fn test_all_canceled() {
        let size = 50_usize;
        // only even idxs
        let mut buffer: WorkerBuffer<Dummy> = WorkerBuffer::new(size);

        for i in 0..size {
            let (tx, _) = tokio::sync::oneshot::channel::<
                Result<usize, crate::error::BatchinfError<DummyError>>,
            >();
            buffer.push(FunnelMessage::new(i, tx, 1));
        }
        // Requests are filtered on the inference thread, after the buffer is split.
        let (mut batch, _queued_times) = buffer.split();
        batch.filter_canceled();
        let mut input_buffer = batch.input_buffer;
        let base: Vec<usize> = vec![];
        input_buffer.sort();

        assert_eq!(base, input_buffer);
    }

    // Splitting at a preferred size keeps the front's prefix sums, and resets the leftovers' sums
    // relative to the last item sent, so the leftovers' batch starts from their own weight.
    #[test]
    fn test_take_front_splits_the_weight_prefix_sum() {
        let weights = [3_u64, 5, 2, 4];
        let mut buffer: WorkerBuffer<Dummy> = WorkerBuffer::new(weights.len());
        let mut receivers = Vec::new();
        for (i, &weight) in weights.iter().enumerate() {
            let (tx, rx) = tokio::sync::oneshot::channel::<
                Result<usize, crate::error::BatchinfError<DummyError>>,
            >();
            buffer.push(FunnelMessage::new(i, tx, weight));
            receivers.push(rx);
        }
        assert_eq!(buffer.cum_weight, vec![3, 8, 10, 14]);
        assert_eq!(buffer.current_weight(), 14);

        let front = buffer.take_front(2);

        assert_eq!(
            front.cum_weight,
            vec![3, 8],
            "the front keeps its prefix sums"
        );
        assert_eq!(front.current_weight(), 8);
        assert_eq!(front.input_buffer, vec![0, 1]);
        assert_eq!(
            buffer.cum_weight,
            vec![2, 6],
            "the leftovers' sums should start from their own weights"
        );
        assert_eq!(buffer.current_weight(), 6);
        assert_eq!(buffer.input_buffer, vec![2, 3]);
    }
}
