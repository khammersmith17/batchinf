use crate::{error::BatchConfigError, observability::BatcherMetrics, types::PreferredBatchSizes};
use std::{
    num::{NonZeroU8, NonZeroU32, NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Duration,
};

/// Checks that the preferred batch sizes fit the inline storage and are strictly ascending.
fn validate_preferred_batch_sizes(
    sizes: &[NonZeroU32],
    batch_size: NonZeroU32,
) -> Result<(), BatchConfigError> {
    if sizes.len() > PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES {
        return Err(BatchConfigError::TooManyPreferredBatchSizes {
            count: sizes.len(),
            max: PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES,
        });
    }

    for pair in sizes.windows(2) {
        if pair[0] == pair[1] {
            return Err(BatchConfigError::DuplicatePreferredBatchSize(pair[0].get()));
        }
        if pair[0] > pair[1] {
            return Err(BatchConfigError::UnsortedPreferredBatchSizes);
        }
    }

    if let Some(&largest) = sizes.last()
        && largest > batch_size
    {
        return Err(BatchConfigError::PreferredBatchSizeTooLarge {
            size: largest.get(),
            batch_size: batch_size.get(),
        });
    }

    Ok(())
}

/// Config that defines the batching semantics. An inference batch will fire at the first occurrence
/// when the next batch can be scheduled as a result of a trigger condition.
///
/// This is either when the size of timeout is reached, or when a preferred size is satisfied and the
/// predictor goes idle. In this case, a batch of the largest preferred size that is satisifed will
/// be scheduled for inference. These parameters are per worker.
///
/// The timeout can also be thought of as the upper bound time a particular inference request will
/// sit in the queue.
///
/// A batch size trigger fires when a worker's queue is full, this is the result of a preferred
/// batch size never being met while the predictor was idle.
///
/// Batch size is defined per worker in the pool. Multiple pool workers may be beneficial when the
/// machine you are running your server on has multiple devices, to maximize utilization.
///
/// Pool size defines the number of workers that inference requests will be distributed across.
///
/// Inference requests use a load aware round robin algorithm. It is a best effort round robin
/// implementation to try and distribute load and not send inference requests to a busy worker if
/// possible.
///
/// # Construction
///
/// Create a config with [`BatcherConfig::builder`], which takes the two settings every batcher
/// needs and supplies defaults for the rest:
///
/// ```
/// use batchinf::BatcherConfig;
/// use std::num::{NonZeroU8, NonZeroU32};
/// use std::time::Duration;
///
/// let config = BatcherConfig::builder(NonZeroU32::new(32).unwrap(), Duration::from_millis(10))
///     .pool_size(NonZeroU8::new(2).unwrap())
///     .startup_timeout(Duration::from_secs(120))
///     .build();
///
/// assert_eq!(config.pool_size.get(), 2);
/// // Unset options keep their defaults.
/// assert_eq!(config.queue_size.get(), 32);
/// ```
///
/// The struct is `#[non_exhaustive]` as other configurations may be added in later versions.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BatcherConfig {
    /// Duration to wait before firing a batch that has not reached `batch_size`.
    pub batch_timeout: Duration,
    /// Batch size per inference run.
    pub batch_size: NonZeroU32,
    /// Batch sizes the predictor runs best at. Empty by default. They must be in ascending order,
    /// with no duplicates, no larger than [`batch_size`](BatcherConfig::batch_size), and there can
    /// be at most 8 of them; [`get_batcher`](`crate::get_batcher`) returns
    /// [`StartupError::InvalidConfig`](`crate::StartupError::InvalidConfig`) otherwise.
    /// Inference will be scheduled when the queue can satisfy a preferred batch size and the
    /// predictor is idle. The largest possible preferred batch size will be scheduled.
    pub preferred_batch_sizes: Vec<NonZeroU32>,
    /// Upper bound on a batch's total weight: the sum of
    /// [`Predictor::input_weight`](`crate::Predictor::input_weight`) over its requests. The
    /// default, `u64::MAX`, means in practice no weight limit.
    /// [`batch_size`](BatcherConfig::batch_size) limits how many requests are in a batch; this
    /// limits how heavy they are together, for inputs whose cost varies, such as tensors of
    /// different sizes.
    ///
    /// The limit is checked as each request is added to a batch, before `batch_size` and the
    /// preferred sizes:
    ///
    /// - **Over the limit:** when a request takes the total over the limit, the batch goes out
    ///   without it, reported as [`BatchTrigger::MaxWeight`](`crate::BatchTrigger::MaxWeight`).
    ///   The request held back starts the next batch, whose timeout counts from its arrival.
    /// - **Exactly at the limit:** the batch is not sent yet. It goes out when a further request
    ///   would take it over the limit, when it reaches `batch_size`, or at its timeout.
    /// - **A single request heavier than the limit** is not rejected. It goes out in a batch by
    ///   itself, when the next request arrives or at its timeout, so the predictor must still be
    ///   able to handle it.
    ///
    /// Only takes effect if the predictor implements `input_weight`. Its default returns `0` for
    /// every input, so without it a batch never reaches this limit.
    pub max_batch_weight: NonZeroU64,
    /// The number of workers defined in the pool. Useful when the device has multiple GPUs.
    pub pool_size: NonZeroU8,
    /// Capacity of each worker's request queue: the number of requests that can wait for a
    /// worker before it is considered full. When every live worker's queue is full,
    /// [`Batchinf::predict`](`crate::Batchinf::predict`) returns
    /// [`BatchinfError::QueueFullError`](`crate::BatchinfError::QueueFullError`).
    pub queue_size: NonZeroU32,
    /// Number of times a worker retries the predictor factory after a failed call, so the
    /// factory is called at most `worker_start_retries + 1` times. `0` means a single attempt.
    /// A factory call fails when it returns `Err` or panics. Applies both at startup and when
    /// rebuilding the
    /// predictor after [`Predictor::predict_batch`](`crate::Predictor::predict_batch`) panics.
    pub worker_start_retries: u8,
    /// Time a worker waits after the first failed factory call before retrying. The wait
    /// doubles after each further failure, up to
    /// [`max_worker_retry_wait`](BatcherConfig::max_worker_retry_wait).
    pub worker_start_backoff_start: Duration,
    /// Upper bound on the wait between two factory calls. A
    /// [`worker_start_backoff_start`](BatcherConfig::worker_start_backoff_start) above this
    /// value is clamped to it.
    pub max_worker_retry_wait: Duration,
    /// How long [`get_batcher`](`crate::get_batcher`) waits for every worker to build its
    /// predictor before returning [`StartupError::Timeout`](`crate::StartupError::Timeout`).
    /// Set it above the worst case for one worker: the factory's run time multiplied by
    /// `worker_start_retries + 1`, plus the waits in between. Otherwise a slow start that would
    /// have succeeded is cut off.
    pub startup_timeout: Duration,
    /// Optional metrics hook, called as batches fire and complete. `None` disables metrics. See
    /// [`BatcherMetrics`] for what is reported and the rules an implementation must follow.
    pub metrics: Option<Arc<dyn BatcherMetrics>>,
    /// Capacity of the queue of metrics events waiting for the metrics thread, which calls the
    /// [`metrics`](BatcherConfig::metrics) hooks. Events are queued when they happen, without
    /// waiting, so a hook that falls behind never slows batching or inference. When the queue is
    /// full, new events are dropped instead, except worker panics and request timeouts, which are
    /// counted and delivered later. Raise it if your hooks do slow work, such as network export,
    /// and events are being dropped. Unused when `metrics` is `None`.
    pub metrics_queue_size: NonZeroUsize,
}

impl BatcherConfig {
    /// Default for [`pool_size`](BatcherConfig::pool_size): a single worker.
    pub const DEFAULT_POOL_SIZE: NonZeroU8 = NonZeroU8::MIN;
    /// Default for [`worker_start_retries`](BatcherConfig::worker_start_retries).
    pub const DEFAULT_WORKER_START_RETRIES: u8 = 3;
    /// Default for [`worker_start_backoff_start`](BatcherConfig::worker_start_backoff_start).
    pub const DEFAULT_WORKER_START_BACKOFF_START: Duration = Duration::from_millis(100);
    /// Default for [`max_worker_retry_wait`](BatcherConfig::max_worker_retry_wait).
    pub const DEFAULT_MAX_WORKER_RETRY_WAIT: Duration = Duration::from_secs(5);
    /// Default for [`startup_timeout`](BatcherConfig::startup_timeout).
    pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
    /// Default for [`metrics_queue_size`](BatcherConfig::metrics_queue_size).
    pub const DEFAULT_METRICS_QUEUE_SIZE: NonZeroUsize = NonZeroUsize::new(1024).unwrap();
    /// Default for [`max_batch_weight`](BatcherConfig::max_batch_weight): `u64::MAX`, so in
    /// practice no weight limit.
    pub const DEFAULT_MAX_BATCH_WEIGHT: NonZeroU64 = NonZeroU64::MAX;

    /// Starts building a config from the two settings that have no sensible default: how many
    /// requests go into a batch, and how long a partial batch waits before it fires.
    ///
    /// Every other option starts at its default and can be changed with the builder's methods:
    ///
    /// | Option | Default |
    /// |---|---|
    /// | [`pool_size`](BatcherConfigBuilder::pool_size) | 1 worker |
    /// | [`queue_size`](BatcherConfigBuilder::queue_size) | the same as `batch_size`, one batch of backlog per worker |
    /// | [`preferred_batch_sizes`](BatcherConfigBuilder::preferred_batch_sizes) | none |
    /// | [`max_batch_weight`](BatcherConfigBuilder::max_batch_weight) | `u64::MAX`, no weight limit in practice |
    /// | [`worker_start_retries`](BatcherConfigBuilder::worker_start_retries) | 3 |
    /// | [`worker_start_backoff_start`](BatcherConfigBuilder::worker_start_backoff_start) | 100 ms |
    /// | [`max_worker_retry_wait`](BatcherConfigBuilder::max_worker_retry_wait) | 5 s |
    /// | [`startup_timeout`](BatcherConfigBuilder::startup_timeout) | 60 s |
    /// | [`metrics`](BatcherConfigBuilder::metrics) | none, metrics disabled |
    /// | [`metrics_queue_size`](BatcherConfigBuilder::metrics_queue_size) | 1024 events |
    pub fn builder(batch_size: NonZeroU32, batch_timeout: Duration) -> BatcherConfigBuilder {
        BatcherConfigBuilder {
            batch_size,
            batch_timeout,
            preferred_batch_sizes: None,
            max_batch_weight: Self::DEFAULT_MAX_BATCH_WEIGHT,
            pool_size: Self::DEFAULT_POOL_SIZE,
            queue_size: None,
            worker_start_retries: Self::DEFAULT_WORKER_START_RETRIES,
            worker_start_backoff_start: Self::DEFAULT_WORKER_START_BACKOFF_START,
            max_worker_retry_wait: Self::DEFAULT_MAX_WORKER_RETRY_WAIT,
            startup_timeout: Self::DEFAULT_STARTUP_TIMEOUT,
            metrics: None,
            metrics_queue_size: Self::DEFAULT_METRICS_QUEUE_SIZE,
        }
    }

    /// Checks the settings that have constraints between them. Called by
    /// [`get_batcher`](`crate::get_batcher`), so a config whose `pub` fields were changed after
    /// [`build`](BatcherConfigBuilder::build) is checked too.
    pub(crate) fn validate(&self) -> Result<(), BatchConfigError> {
        validate_preferred_batch_sizes(&self.preferred_batch_sizes, self.batch_size)
    }
}

/// Builder for [`BatcherConfig`]. Created by [`BatcherConfig::builder`].
///
/// Each method sets one option on the builder in place and returns `&mut Self`, so calls can be
/// chained in one expression or made one at a time on a builder held in a variable. Finish with
/// [`build`](BatcherConfigBuilder::build), which does not consume the builder.
///
/// ```
/// use batchinf::BatcherConfig;
/// use std::num::{NonZeroU8, NonZeroU32};
/// use std::time::Duration;
///
/// let mut builder =
///     BatcherConfig::builder(NonZeroU32::new(32).unwrap(), Duration::from_millis(10));
/// if std::env::var("MULTI_GPU").is_ok() {
///     builder.pool_size(NonZeroU8::new(4).unwrap());
/// }
/// let config = builder.build();
/// # let _ = config;
/// ```
#[derive(Debug, Clone)]
#[must_use = "a builder does nothing until `build` is called"]
pub struct BatcherConfigBuilder {
    batch_size: NonZeroU32,
    batch_timeout: Duration,
    preferred_batch_sizes: Option<Vec<NonZeroU32>>,
    max_batch_weight: NonZeroU64,
    pool_size: NonZeroU8,
    // `None` means "the same as `batch_size`", resolved in `build`.
    queue_size: Option<NonZeroU32>,
    worker_start_retries: u8,
    worker_start_backoff_start: Duration,
    max_worker_retry_wait: Duration,
    startup_timeout: Duration,
    metrics: Option<Arc<dyn BatcherMetrics>>,
    metrics_queue_size: NonZeroUsize,
}

impl BatcherConfigBuilder {
    /// Sets the number of workers in the pool. See [`BatcherConfig::pool_size`].
    pub fn pool_size(&mut self, pool_size: NonZeroU8) -> &mut Self {
        self.pool_size = pool_size;
        self
    }

    /// Sets the capacity of each worker's request queue. See [`BatcherConfig::queue_size`].
    ///
    /// If this is not called, the queue holds as many requests as one batch.
    pub fn queue_size(&mut self, queue_size: NonZeroU32) -> &mut Self {
        self.queue_size = Some(queue_size);
        self
    }

    /// Sets the preferred batch sizes. See [`BatcherConfig::preferred_batch_sizes`].
    ///
    /// The sizes are checked by [`get_batcher`](`crate::get_batcher`), which returns
    /// [`StartupError::InvalidConfig`](`crate::StartupError::InvalidConfig`) if they break a rule.
    pub fn preferred_batch_sizes(&mut self, preferred_batch_sizes: Vec<NonZeroU32>) -> &mut Self {
        self.preferred_batch_sizes = Some(preferred_batch_sizes);
        self
    }

    /// Sets the upper bound on a batch's total weight. See [`BatcherConfig::max_batch_weight`].
    ///
    /// If this is not called, the limit is `u64::MAX`, so in practice there is none. It only takes
    /// effect if the predictor implements
    /// [`Predictor::input_weight`](`crate::Predictor::input_weight`).
    pub fn max_batch_weight(&mut self, max_batch_weight: NonZeroU64) -> &mut Self {
        self.max_batch_weight = max_batch_weight;
        self
    }

    /// Sets how many times a worker retries a failed predictor factory call. `0` means a single
    /// attempt. See [`BatcherConfig::worker_start_retries`].
    pub fn worker_start_retries(&mut self, retries: u8) -> &mut Self {
        self.worker_start_retries = retries;
        self
    }

    /// Sets the wait after the first failed factory call. See
    /// [`BatcherConfig::worker_start_backoff_start`].
    pub fn worker_start_backoff_start(&mut self, backoff: Duration) -> &mut Self {
        self.worker_start_backoff_start = backoff;
        self
    }

    /// Sets the upper bound on the wait between two factory calls. See
    /// [`BatcherConfig::max_worker_retry_wait`].
    pub fn max_worker_retry_wait(&mut self, max_wait: Duration) -> &mut Self {
        self.max_worker_retry_wait = max_wait;
        self
    }

    /// Sets how long startup waits for every worker to build its predictor. See
    /// [`BatcherConfig::startup_timeout`].
    pub fn startup_timeout(&mut self, timeout: Duration) -> &mut Self {
        self.startup_timeout = timeout;
        self
    }

    /// Sets the metrics hook. See [`BatcherConfig::metrics`].
    ///
    /// Takes an `Arc` of any [`BatcherMetrics`] implementation, for example
    /// `.metrics(Arc::new(MyMetrics::default()))`. Keep a clone of the `Arc` to read the metrics
    /// back. If this is not called, no metrics are reported.
    pub fn metrics(&mut self, metrics: Arc<dyn BatcherMetrics>) -> &mut Self {
        self.metrics = Some(metrics);
        self
    }

    /// Sets the capacity of the metrics event queue. See [`BatcherConfig::metrics_queue_size`].
    ///
    /// If this is not called, the queue holds 1024 events.
    pub fn metrics_queue_size(&mut self, metrics_queue_size: NonZeroUsize) -> &mut Self {
        self.metrics_queue_size = metrics_queue_size;
        self
    }

    /// Builds the config from the current settings. The builder is left unchanged, so it can
    /// be adjusted and used again.
    pub fn build(&self) -> BatcherConfig {
        BatcherConfig {
            batch_timeout: self.batch_timeout,
            batch_size: self.batch_size,
            preferred_batch_sizes: self.preferred_batch_sizes.clone().unwrap_or_default(),
            max_batch_weight: self.max_batch_weight,
            pool_size: self.pool_size,
            queue_size: self.queue_size.unwrap_or(self.batch_size),
            worker_start_retries: self.worker_start_retries,
            worker_start_backoff_start: self.worker_start_backoff_start,
            max_worker_retry_wait: self.max_worker_retry_wait,
            startup_timeout: self.startup_timeout,
            metrics: self.metrics.clone(),
            metrics_queue_size: self.metrics_queue_size,
        }
    }
}

/// Scoped down configurations that inform how batches are derived.
#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerConfig {
    pub(crate) timeout: Duration,
    pub(crate) batch_size: u32,
    pub(crate) preferred_batch_sizes: PreferredBatchSizes,
    pub(crate) max_batch_weight: u64,
}

impl From<BatcherConfig> for InnerConfig {
    fn from(conf: BatcherConfig) -> InnerConfig {
        let BatcherConfig {
            batch_timeout: timeout,
            batch_size,
            preferred_batch_sizes,
            max_batch_weight,
            ..
        } = conf;
        let preferred_batch_sizes = PreferredBatchSizes::new(preferred_batch_sizes);
        InnerConfig {
            timeout,
            batch_size: batch_size.into(),
            preferred_batch_sizes,
            max_batch_weight: max_batch_weight.get(),
        }
    }
}

#[cfg(test)]
mod validate_preferred_batch_sizes_tests {
    use super::{BatchConfigError, PreferredBatchSizes, validate_preferred_batch_sizes};
    use std::num::NonZeroU32;

    fn sizes(values: &[u32]) -> Vec<NonZeroU32> {
        values
            .iter()
            .map(|&v| NonZeroU32::new(v).unwrap())
            .collect()
    }

    fn validate(values: &[u32], batch_size: u32) -> Result<(), BatchConfigError> {
        validate_preferred_batch_sizes(&sizes(values), NonZeroU32::new(batch_size).unwrap())
    }

    #[test]
    fn no_preferred_sizes_is_valid() {
        assert_eq!(validate(&[], 32), Ok(()));
    }

    #[test]
    fn ascending_sizes_within_the_batch_size_are_valid() {
        assert_eq!(validate(&[8], 32), Ok(()));
        assert_eq!(validate(&[4, 8, 16], 32), Ok(()));
    }

    #[test]
    fn a_size_equal_to_the_batch_size_is_valid() {
        assert_eq!(validate(&[8, 32], 32), Ok(()));
    }

    #[test]
    fn the_maximum_number_of_sizes_is_valid() {
        let max: Vec<u32> = (1..=PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES as u32).collect();
        assert_eq!(validate(&max, 64), Ok(()));
    }

    #[test]
    fn too_many_sizes_is_rejected() {
        let too_many: Vec<u32> =
            (1..=PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES as u32 + 1).collect();
        assert_eq!(
            validate(&too_many, 64),
            Err(BatchConfigError::TooManyPreferredBatchSizes {
                count: PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES + 1,
                max: PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES,
            })
        );
    }

    #[test]
    fn a_duplicate_size_is_rejected() {
        assert_eq!(
            validate(&[4, 8, 8, 16], 32),
            Err(BatchConfigError::DuplicatePreferredBatchSize(8))
        );
    }

    #[test]
    fn unsorted_sizes_are_rejected() {
        assert_eq!(
            validate(&[16, 8], 32),
            Err(BatchConfigError::UnsortedPreferredBatchSizes)
        );
    }

    #[test]
    fn a_size_larger_than_the_batch_size_is_rejected() {
        assert_eq!(
            validate(&[8, 64], 32),
            Err(BatchConfigError::PreferredBatchSizeTooLarge {
                size: 64,
                batch_size: 32,
            })
        );
    }

    #[test]
    fn the_count_is_checked_before_the_order() {
        // Too many, and also unsorted: the count is reported, since it is checked first.
        let too_many_unsorted: Vec<u32> =
            (1..=PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES as u32 + 1)
                .rev()
                .collect();
        assert!(matches!(
            validate(&too_many_unsorted, 64),
            Err(BatchConfigError::TooManyPreferredBatchSizes { .. })
        ));
    }
}
