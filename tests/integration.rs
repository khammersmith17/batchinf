use batchinf::{
    BatchConfigError, BatchTrigger, BatcherConfig, BatcherConfigBuilder, BatcherMetrics, Batchinf,
    BatchinfError, Predictor, PredictorStatus, StartupError, WorkerSnapshot, WorkerStatus,
    get_batcher,
};
use std::{
    num::{NonZeroU8, NonZeroU32, NonZeroU64, NonZeroUsize},
    sync::{
        Arc,
        atomic::AtomicBool,
        atomic::{AtomicU32, Ordering},
    },
};
use tokio::time::{Duration, Instant};

#[derive(Clone)]
struct EchoPredictor;

#[derive(Debug, Clone)]
struct TestError;

impl std::fmt::Display for TestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "test error")
    }
}

impl std::error::Error for TestError {}

impl Predictor for EchoPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        Ok(inp)
    }
}

#[derive(Clone)]
struct MismatchPredictor;

impl Predictor for MismatchPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, _inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        Ok(vec![]) // always returns wrong number of outputs
    }
}

#[derive(Clone)]
struct FailPredictor;

impl Predictor for FailPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, _inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        Err(TestError)
    }
}

#[derive(Clone)]
struct CountingPredictor {
    call_count: Arc<AtomicU32>,
}

impl CountingPredictor {
    fn new() -> Self {
        Self {
            call_count: Arc::new(AtomicU32::new(0)),
        }
    }

    fn call_count(&self) -> u32 {
        self.call_count.load(Ordering::SeqCst)
    }
}

impl Predictor for CountingPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        Ok(inp)
    }
}

#[derive(Debug)]
struct TestMetrics {
    capacity_triggers: AtomicU32,
    timeout_triggers: AtomicU32,
    preferred_triggers: AtomicU32,
    ok_completions: AtomicU32,
    err_completions: AtomicU32,
    request_timeouts: AtomicU32,
    worker_panics: AtomicU32,
    last_trigger_size: AtomicU32,
    queue_depth_calls: AtomicU32,
    max_queue_depth: AtomicU32,
}

impl TestMetrics {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            capacity_triggers: AtomicU32::new(0),
            timeout_triggers: AtomicU32::new(0),
            preferred_triggers: AtomicU32::new(0),
            ok_completions: AtomicU32::new(0),
            err_completions: AtomicU32::new(0),
            request_timeouts: AtomicU32::new(0),
            worker_panics: AtomicU32::new(0),
            last_trigger_size: AtomicU32::new(0),
            queue_depth_calls: AtomicU32::new(0),
            max_queue_depth: AtomicU32::new(0),
        })
    }

    fn capacity_triggers(&self) -> u32 {
        self.capacity_triggers.load(Ordering::SeqCst)
    }
    fn timeout_triggers(&self) -> u32 {
        self.timeout_triggers.load(Ordering::SeqCst)
    }
    fn preferred_triggers(&self) -> u32 {
        self.preferred_triggers.load(Ordering::SeqCst)
    }
    fn ok_completions(&self) -> u32 {
        self.ok_completions.load(Ordering::SeqCst)
    }
    fn err_completions(&self) -> u32 {
        self.err_completions.load(Ordering::SeqCst)
    }
    fn request_timeouts(&self) -> u32 {
        self.request_timeouts.load(Ordering::SeqCst)
    }
    fn worker_panics(&self) -> u32 {
        self.worker_panics.load(Ordering::SeqCst)
    }
    fn last_trigger_size(&self) -> u32 {
        self.last_trigger_size.load(Ordering::SeqCst)
    }
    fn queue_depth_calls(&self) -> u32 {
        self.queue_depth_calls.load(Ordering::SeqCst)
    }
    fn max_queue_depth(&self) -> u32 {
        self.max_queue_depth.load(Ordering::SeqCst)
    }
}

impl BatcherMetrics for TestMetrics {
    fn on_batch_trigger(&self, batch_size: usize, trigger: BatchTrigger) {
        self.last_trigger_size
            .store(batch_size as u32, Ordering::SeqCst);
        match trigger {
            BatchTrigger::Capacity => self.capacity_triggers.fetch_add(1, Ordering::SeqCst),
            BatchTrigger::Timeout => self.timeout_triggers.fetch_add(1, Ordering::SeqCst),
            BatchTrigger::PreferredSize => self.preferred_triggers.fetch_add(1, Ordering::SeqCst),
            // `BatchTrigger` is non-exhaustive; a trigger added later is not counted.
            _ => 0,
        };
    }

    fn on_batch_complete_ok(&self, _batch_size: usize, _latency: Duration) {
        self.ok_completions.fetch_add(1, Ordering::SeqCst);
    }

    fn on_batch_complete_err(&self, _batch_size: usize, _latency: Duration) {
        self.err_completions.fetch_add(1, Ordering::SeqCst);
    }

    fn on_request_timeout(&self) {
        self.request_timeouts.fetch_add(1, Ordering::SeqCst);
    }

    fn on_queue_depth(&self, _worker_id: u8, queue_depth: usize) {
        self.queue_depth_calls.fetch_add(1, Ordering::SeqCst);
        self.max_queue_depth
            .fetch_max(queue_depth as u32, Ordering::SeqCst);
    }

    fn on_worker_panic(&self) {
        self.worker_panics.fetch_add(1, Ordering::SeqCst);
    }
}

/// Builder with the settings most tests share. `queue_size` is left at its default, which is the
/// same as `batch_size`: one batch of backlog per worker.
fn config_builder(batch_size: u32, timeout_ms: u64, pool_size: u8) -> BatcherConfigBuilder {
    let mut builder = BatcherConfig::builder(
        NonZeroU32::new(batch_size).unwrap(),
        Duration::from_millis(timeout_ms),
    );
    builder
        .pool_size(NonZeroU8::new(pool_size).unwrap())
        // Short and few, so tests with a failing factory finish quickly.
        .worker_start_retries(3)
        .worker_start_backoff_start(Duration::from_millis(1))
        .max_worker_retry_wait(Duration::from_millis(100))
        // Generous: only tests that set this themselves expect startup to time out.
        .startup_timeout(Duration::from_secs(5));
    builder
}

fn config(batch_size: u32, timeout_ms: u64, pool_size: u8) -> BatcherConfig {
    config_builder(batch_size, timeout_ms, pool_size).build()
}

/// [`config`] with `m` installed as the metrics hook.
fn metrics_config(
    batch_size: u32,
    timeout_ms: u64,
    pool_size: u8,
    m: &Arc<TestMetrics>,
) -> BatcherConfig {
    config_builder(batch_size, timeout_ms, pool_size)
        .metrics(m.clone())
        .build()
}

/// Factory that hands each worker (and each rebuild) a clone of `predictor`. Clones share any
/// `Arc` state, so counters and panic flags are observed across workers and rebuilds.
fn factory<P: Clone + Send + Sync + 'static>(
    predictor: P,
) -> Arc<dyn Fn(u8) -> Result<P, TestError> + Send + Sync> {
    Arc::new(move |_worker_id| Ok(predictor.clone()))
}

async fn join<T: Send + 'static>(handles: Vec<tokio::task::JoinHandle<T>>) -> Vec<T> {
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        out.push(h.await.unwrap());
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn test_single_request() {
    let batcher = get_batcher(factory(EchoPredictor), config(8, 100, 1))
        .await
        .unwrap();
    assert_eq!(batcher.predict(42).await.unwrap(), 42);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_results_match_inputs() {
    let batcher = get_batcher(factory(EchoPredictor), config(8, 500, 1))
        .await
        .unwrap();

    let handles: Vec<_> = (0..8u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();

    let mut results = join(handles).await;
    results.sort_unstable();
    assert_eq!(results, (0..8u64).collect::<Vec<_>>());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_batch_fires_at_capacity() {
    let predictor = CountingPredictor::new();
    let batcher = get_batcher(factory(predictor.clone()), config(4, 10_000, 1))
        .await
        .unwrap();

    let start = Instant::now();
    let handles: Vec<_> = (0..4u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();
    join(handles).await;

    assert!(
        start.elapsed() < Duration::from_secs(5),
        "batch should have fired at capacity, not waited for 10s timeout"
    );
    assert_eq!(
        predictor.call_count(),
        1,
        "exactly one predict_batch call expected"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_batch_fires_at_timeout() {
    let timeout_ms = 50u64;
    let batcher = get_batcher(factory(EchoPredictor), config(8, timeout_ms, 1))
        .await
        .unwrap();

    let start = Instant::now();
    let result = batcher.predict(99).await.unwrap();
    let elapsed = start.elapsed();

    assert_eq!(result, 99);
    assert!(
        elapsed >= Duration::from_millis(timeout_ms),
        "should have waited at least {}ms for timeout, took {:?}",
        timeout_ms,
        elapsed
    );
}

// Regression test: `batch_timeout = Duration::MAX` means "only fire on capacity". Computing the
// batch deadline used to overflow `Instant + Duration` and panic the worker's accumulator task on
// the first request, leaving every later request with `NoAvailableWorkersError`.
#[tokio::test(flavor = "multi_thread")]
async fn test_max_batch_timeout_fires_only_at_capacity() {
    let predictor = CountingPredictor::new();
    let batcher = get_batcher(
        factory(predictor.clone()),
        BatcherConfig::builder(NonZeroU32::new(2).unwrap(), Duration::MAX).build(),
    )
    .await
    .unwrap();

    // A lone request never fills the batch, and no timer fires it, so the caller's own deadline
    // is what ends the wait.
    let lone = batcher
        .predict_with_timeout(1, Duration::from_millis(100))
        .await;
    assert!(
        matches!(lone, Err(BatchinfError::TimeoutError)),
        "a partial batch must not fire on a timer, got {lone:?}"
    );

    // The accumulator survived computing the deadline and still holds the (now cancelled)
    // request.
    let status = batcher.worker_status(0).unwrap();
    assert_eq!(status.worker_status, WorkerStatus::Waiting);
    assert_eq!(status.predictor_status, PredictorStatus::Alive);
    assert_eq!(status.batch_len, 1);

    // The next request fills the batch, which fires on capacity. The cancelled request is
    // filtered out before inference.
    assert_eq!(batcher.predict(2).await.unwrap(), 2);

    // Two concurrent requests fill the next batch together.
    let handles: Vec<_> = [3u64, 4]
        .into_iter()
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();
    let mut results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("a full batch should fire on capacity");
    results.sort_unstable();
    assert_eq!(results, vec![3, 4]);

    assert_eq!(
        predictor.call_count(),
        2,
        "only the two full batches should have reached the predictor"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_error_propagates_to_caller() {
    let batcher = get_batcher(factory(FailPredictor), config(1, 50, 1))
        .await
        .unwrap();
    assert!(batcher.predict(0).await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_error_propagates_to_all_callers_in_batch() {
    let batcher = get_batcher(factory(FailPredictor), config(4, 500, 1))
        .await
        .unwrap();

    let handles: Vec<_> = (0..4u64)
        .map(|_| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(0).await })
        })
        .collect();

    let results = join(handles).await;
    assert!(
        results.iter().all(|r| r.is_err()),
        "all callers should receive the error"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_concurrent_requests_all_complete() {
    let n = 100u64;
    let batcher = get_batcher(factory(EchoPredictor), config(100, 50, 1))
        .await
        .unwrap();

    let handles: Vec<_> = (0..n)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();

    let results = join(handles).await;
    assert_eq!(results.len(), n as usize);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_multi_worker_correct_results() {
    let n = 64u64;
    let batcher = get_batcher(factory(EchoPredictor), config(16, 50, 4))
        .await
        .unwrap();

    let handles: Vec<_> = (0..n)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();

    let mut results = join(handles).await;
    results.sort_unstable();
    assert_eq!(results, (0..n).collect::<Vec<_>>());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_multiple_sequential_batches() {
    let predictor = CountingPredictor::new();
    let batcher = get_batcher(factory(predictor.clone()), config(4, 500, 1))
        .await
        .unwrap();

    let handles: Vec<_> = (0..4u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    join(handles).await;

    let handles: Vec<_> = (4..8u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    join(handles).await;

    batcher.predict(8).await.unwrap();

    assert_eq!(predictor.call_count(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_pool_status_length_matches_pool_size() {
    let batcher = get_batcher(factory(EchoPredictor), config(4, 100, 3))
        .await
        .unwrap();
    assert_eq!(batcher.pool_status().len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_workers_initially_waiting() {
    let batcher = get_batcher(factory(EchoPredictor), config(4, 100, 2))
        .await
        .unwrap();
    for WorkerSnapshot {
        worker_status,
        predictor_status,
        batch_len,
    } in batcher.pool_status()
    {
        assert_eq!(worker_status, WorkerStatus::Waiting);
        assert_eq!(predictor_status, PredictorStatus::Alive);
        assert_eq!(batch_len, 0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_worker_status_valid_index() {
    let batcher = get_batcher(factory(EchoPredictor), config(4, 100, 2))
        .await
        .unwrap();
    assert!(batcher.worker_status(0).is_some());
    assert!(batcher.worker_status(1).is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_worker_status_out_of_bounds() {
    let batcher = get_batcher(factory(EchoPredictor), config(4, 100, 2))
        .await
        .unwrap();
    assert!(batcher.worker_status(2).is_none());
}

/// Implements only one hook and, like many metrics backends, is not `Debug`.
struct NoDebugMetrics {
    batches: Arc<AtomicU32>,
}

impl BatcherMetrics for NoDebugMetrics {
    fn on_batch_complete_ok(&self, _batch_size: usize, _latency: Duration) {
        self.batches.fetch_add(1, Ordering::SeqCst);
    }
}

// A metrics type needs neither `Debug` nor every hook, and a config holding it is still `Debug`.
#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_without_debug_or_all_hooks() {
    let batches = Arc::new(AtomicU32::new(0));
    let config = config_builder(1, 50, 1)
        .metrics(Arc::new(NoDebugMetrics {
            batches: Arc::clone(&batches),
        }))
        .build();
    assert!(
        format!("{config:?}").contains("metrics: Some(dyn BatcherMetrics)"),
        "unexpected Debug output: {config:?}"
    );

    let batcher = get_batcher(factory(EchoPredictor), config).await.unwrap();
    assert_eq!(batcher.predict(7).await.unwrap(), 7);
    assert_eq!(
        wait_for_metric(|| batches.load(Ordering::SeqCst), 1).await,
        1
    );
    // `Batchinf` holds the hook too and stays `Debug`.
    let _ = format!("{batcher:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_capacity_trigger() {
    let metrics = TestMetrics::new();
    let batcher = get_batcher(
        factory(EchoPredictor),
        metrics_config(4, 10_000, 1, &metrics),
    )
    .await
    .unwrap();

    let handles: Vec<_> = (0..4u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();
    join(handles).await;

    // Wait for the expected events first, so the zero counts below are checked after they landed.
    assert_eq!(wait_for_metric(|| metrics.capacity_triggers(), 1).await, 1);
    assert_eq!(wait_for_metric(|| metrics.ok_completions(), 1).await, 1);
    assert_eq!(metrics.timeout_triggers(), 0);
    assert_eq!(metrics.err_completions(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_timeout_trigger() {
    let metrics = TestMetrics::new();
    let batcher = get_batcher(factory(EchoPredictor), metrics_config(8, 50, 1, &metrics))
        .await
        .unwrap();

    batcher.predict(1).await.unwrap();

    // Wait for the expected events first, so the zero counts below are checked after they landed.
    assert_eq!(wait_for_metric(|| metrics.timeout_triggers(), 1).await, 1);
    assert_eq!(wait_for_metric(|| metrics.ok_completions(), 1).await, 1);
    assert_eq!(metrics.capacity_triggers(), 0);
    assert_eq!(metrics.err_completions(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_err_completion() {
    let metrics = TestMetrics::new();
    let batcher = get_batcher(factory(FailPredictor), metrics_config(1, 50, 1, &metrics))
        .await
        .unwrap();

    let _ = batcher.predict(0).await;

    assert_eq!(wait_for_metric(|| metrics.err_completions(), 1).await, 1);
    assert_eq!(metrics.ok_completions(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_request_timeout() {
    let metrics = TestMetrics::new();
    // Large batch_size and batch_timeout so the worker won't fire on its own.
    let batcher = get_batcher(
        factory(EchoPredictor),
        metrics_config(8, 10_000, 1, &metrics),
    )
    .await
    .unwrap();

    let result = batcher
        .predict_with_timeout(0, Duration::from_millis(20))
        .await;

    assert!(
        matches!(result, Err(BatchinfError::TimeoutError)),
        "expected TimeoutError, got {result:?}"
    );
    assert_eq!(wait_for_metric(|| metrics.request_timeouts(), 1).await, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_invalid_predictor_output_propagates_to_all_callers() {
    let batcher = get_batcher(factory(MismatchPredictor), config(4, 500, 1))
        .await
        .unwrap();

    let handles: Vec<_> = (0..4u64)
        .map(|_| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(0).await })
        })
        .collect();

    let results = join(handles).await;
    assert!(
        results
            .iter()
            .all(|r| matches!(r, Err(BatchinfError::InvalidPredictorOutput))),
        "all callers should receive InvalidPredictorOutput"
    );
}

#[derive(Clone)]
struct PanicOncePredictor {
    has_panicked: Arc<AtomicBool>,
}

impl PanicOncePredictor {
    fn new() -> Self {
        Self {
            has_panicked: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Predictor for PanicOncePredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        if !self.has_panicked.swap(true, Ordering::SeqCst) {
            panic!("intentional panic for crash recovery test");
        }
        Ok(inp)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_worker_restarts_after_panic() {
    let predictor = PanicOncePredictor::new();
    let batcher = get_batcher(factory(predictor), config(1, 50, 1))
        .await
        .unwrap();

    // First request triggers the panic; callers in that batch receive InternalError.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "expected InternalError from panicking batch, got {first:?}"
    );

    // Allow the control plane time to detect the crash and restart the worker.
    tokio::time::sleep(Duration::from_millis(500)).await;

    // Subsequent requests should succeed on the restarted worker.
    let second = batcher.predict(2).await;
    assert_eq!(
        second.unwrap(),
        2,
        "restarted worker should process requests"
    );
}

#[derive(Clone)]
struct AlwaysPanicPredictor;

impl Predictor for AlwaysPanicPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, _inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        panic!("intentional panic");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_worker_panic() {
    let metrics = TestMetrics::new();
    let predictor = PanicOncePredictor::new();
    let batcher = get_batcher(factory(predictor), metrics_config(1, 50, 1, &metrics))
        .await
        .unwrap();

    // Trigger the panic.
    let _ = batcher.predict(1).await;

    // Allow the control plane time to detect the crash and emit on_worker_panic.
    tokio::time::sleep(Duration::from_millis(500)).await;

    assert_eq!(metrics.worker_panics(), 1);
}

// --- predict_with_timeout success path ---

#[tokio::test(flavor = "multi_thread")]
async fn test_predict_with_timeout_succeeds() {
    let batcher = get_batcher(factory(EchoPredictor), config(1, 50, 1))
        .await
        .unwrap();
    let result = batcher
        .predict_with_timeout(42, Duration::from_millis(500))
        .await;
    assert_eq!(result.unwrap(), 42);
}

// When a caller times out, its oneshot sender remains in the worker's batch buffer. The worker
// should continue accumulating and processing normally. Once the batch fires (here via capacity),
// the timed-out slot is silently skipped and the remaining callers receive their results.
#[tokio::test(flavor = "multi_thread")]
async fn test_timed_out_request_does_not_block_subsequent() {
    // Large timeout so the batch only fires at capacity, not by time.
    let batcher = get_batcher(factory(EchoPredictor), config(8, 10_000, 1))
        .await
        .unwrap();

    // Queue one request and let it time out. Its input stays in the worker buffer.
    let timed_out = batcher
        .predict_with_timeout(0, Duration::from_millis(20))
        .await;
    assert!(matches!(timed_out, Err(BatchinfError::TimeoutError)));

    // Fill the remaining 7 slots to trigger capacity. These should all succeed.
    let handles: Vec<_> = (1..8u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    let results = join(handles).await;
    assert!(
        results.iter().all(|r| r.is_ok()),
        "subsequent requests should succeed after a timed-out slot in the batch"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_multi_worker_one_panic_others_serve() {
    // 4-worker pool; predictor panics exactly once.
    let predictor = PanicOncePredictor::new();
    let batcher = get_batcher(factory(predictor), config(1, 50, 4))
        .await
        .unwrap();

    let handles: Vec<_> = (0..8u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    let results = join(handles).await;

    // Requests queued on the panicking worker before it was marked Rebuilding fail with
    // InternalError. The recovery guarantee is that the worker restarts, not that every in-flight
    // request succeeds. Assert that at least some requests were served by other workers.
    let successes = results.iter().filter(|r| r.is_ok()).count();
    assert!(
        successes > 0,
        "at least one other worker should have served a request"
    );

    // After recovery the pool is fully functional again.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(batcher.predict(99).await.unwrap(), 99);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_batch_trigger_size() {
    let metrics = TestMetrics::new();
    let batcher = get_batcher(
        factory(EchoPredictor),
        metrics_config(4, 10_000, 1, &metrics),
    )
    .await
    .unwrap();

    let handles: Vec<_> = (0..4u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await.unwrap() })
        })
        .collect();
    join(handles).await;

    // The size is stored before the count is incremented, so it is set once the count is.
    assert_eq!(wait_for_metric(|| metrics.capacity_triggers(), 1).await, 1);
    assert_eq!(
        metrics.last_trigger_size(),
        4,
        "on_batch_trigger should report the correct batch size"
    );
}

// Slow enough that a burst of requests backs up behind the inference thread.
#[derive(Clone)]
struct SlowEchoPredictor;

impl Predictor for SlowEchoPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        std::thread::sleep(Duration::from_millis(30));
        Ok(inp)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metrics_queue_depth_emitted() {
    let metrics = TestMetrics::new();
    let queue_size = 64;
    let batcher = get_batcher(
        factory(SlowEchoPredictor),
        config_builder(2, 5, 1)
            .queue_size(NonZeroU32::new(queue_size).unwrap())
            .metrics(metrics.clone())
            .build(),
    )
    .await
    .unwrap();

    // A lone request leaves nothing waiting behind it.
    batcher.predict(0).await.unwrap();
    // Queue depths are reported on the metrics thread, so wait for one to land.
    assert!(
        wait_for_metric(|| metrics.queue_depth_calls() >= 1, true).await,
        "on_queue_depth should fire when a batch is dispatched"
    );
    assert_eq!(
        metrics.max_queue_depth(),
        0,
        "an idle worker should report an empty queue"
    );

    // A burst against a slow predictor backs up in the worker's queue.
    let handles: Vec<_> = (1..=20u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    let results = join(handles).await;
    assert!(results.iter().all(|r| r.is_ok()), "{results:?}");

    wait_for_metric(|| metrics.max_queue_depth() > 0, true).await;
    let max = metrics.max_queue_depth();
    assert!(max > 0, "a backlog should be reported under a burst");
    assert!(
        max <= queue_size,
        "reported depth {max} exceeds the queue capacity {queue_size}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_no_available_workers_error() {
    // Single worker that always panics → crashes immediately.
    let batcher = get_batcher(factory(AlwaysPanicPredictor), config(1, 50, 1))
        .await
        .unwrap();

    // Crash the worker.
    let _ = batcher.predict(0).await;

    // The sentinel channel wakes the control plane immediately on crash, so the worker may
    // already be restarted by the time the next predict is submitted. Either way, an
    // always-panicking worker returns an error — no hang, no silent success.
    let result = batcher.predict(1).await;
    assert!(
        result.is_err(),
        "expected an error from an always-panicking worker, got Ok"
    );
}

#[derive(Clone)]
struct MarkedPredictor {
    // Every clone of the predictor holds a strong reference to this marker.
    _marker: Arc<()>,
}

impl Predictor for MarkedPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        Ok(inp)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_drop_releases_all_predictor_clones() {
    let marker = Arc::new(());
    let predictor = MarkedPredictor {
        _marker: Arc::clone(&marker),
    };
    let batcher = get_batcher(factory(predictor), config(4, 10, 3))
        .await
        .unwrap();

    assert_eq!(batcher.predict(1).await.unwrap(), 1);
    let waiter = batcher.shutdown_waiter();
    drop(batcher);

    // Workers exit asynchronously once the last handle is dropped.
    tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .expect("shutdown should complete once the last handle is dropped");

    assert_eq!(
        Arc::strong_count(&marker),
        1,
        "workers still hold predictor clones after shutdown completed"
    );
}

// The waiter must not resolve while any handle is alive, and must not itself keep the batcher
// alive.
#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_waiter_waits_for_every_handle() {
    let marker = Arc::new(());
    let predictor = MarkedPredictor {
        _marker: Arc::clone(&marker),
    };
    let batcher = get_batcher(factory(predictor), config(4, 10, 2))
        .await
        .unwrap();
    let clone = batcher.clone();
    let waiter = batcher.shutdown_waiter();

    drop(batcher);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), waiter.clone().wait())
            .await
            .is_err(),
        "shutdown must not complete while a clone is alive"
    );
    assert!(!waiter.is_shutdown());
    assert_eq!(clone.predict(5).await.unwrap(), 5, "the clone still serves");

    drop(clone);
    tokio::time::timeout(Duration::from_secs(2), waiter.clone().wait())
        .await
        .expect("shutdown should complete once the last handle is dropped");
    assert!(waiter.is_shutdown());
    assert_eq!(Arc::strong_count(&marker), 1);
}

/// Sleeps in `predict_batch` and holds `marker` until dropped.
struct SlowMarkedPredictor {
    _marker: Arc<()>,
    delay: Duration,
}

impl Predictor for SlowMarkedPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        std::thread::sleep(self.delay);
        Ok(inp)
    }
}

// A batch already running when the last handle is dropped finishes first; the waiter resolves
// only after that, once the predictor has been dropped.
#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_waiter_waits_for_running_batch() {
    let marker = Arc::new(());
    let factory_marker = Arc::clone(&marker);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            Ok::<_, TestError>(SlowMarkedPredictor {
                _marker: Arc::clone(&factory_marker),
                delay: Duration::from_millis(300),
            })
        }),
        config(1, 10, 1),
    )
    .await
    .unwrap();
    let waiter = batcher.shutdown_waiter();

    // Batch size 1, so the request goes to the inference thread right away. The caller gives up
    // while inference is still running.
    let start = Instant::now();
    let res = batcher
        .predict_with_timeout(1, Duration::from_millis(50))
        .await;
    assert!(matches!(res, Err(BatchinfError::TimeoutError)));
    drop(batcher);

    tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .expect("shutdown should complete after the running batch");
    assert!(
        start.elapsed() >= Duration::from_millis(250),
        "shutdown completed before the running batch finished, after {:?}",
        start.elapsed()
    );
    // Holds only if the factory closure (which holds a clone) is gone too.
    assert_eq!(
        Arc::strong_count(&marker),
        1,
        "the predictor or factory outlived shutdown"
    );
}

// Neither `Clone` nor `Send`: `Rc` is thread-local. This only compiles because each predictor is
// built, used and dropped on its own inference thread.
struct ThreadLocalPredictor {
    calls: std::rc::Rc<std::cell::Cell<u64>>,
}

impl Predictor for ThreadLocalPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        self.calls.set(self.calls.get() + 1);
        Ok(inp)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_non_send_non_clone_predictor() {
    let batcher = get_batcher(
        Arc::new(|_worker_id| {
            Ok::<_, TestError>(ThreadLocalPredictor {
                calls: std::rc::Rc::new(std::cell::Cell::new(0)),
            })
        }),
        config(4, 10, 2),
    )
    .await
    .unwrap();
    assert_eq!(batcher.predict(7).await.unwrap(), 7);
}

/// Polls `worker_status(idx)` until its predictor reaches `want`, or gives up after `limit`.
async fn wait_for_predictor_status<P: Predictor>(
    batcher: &Batchinf<P>,
    idx: usize,
    want: PredictorStatus,
    limit: Duration,
) -> bool {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if batcher.worker_status(idx).unwrap().predictor_status == want {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    false
}

/// Polls `read` until it returns `want`, or gives up after two seconds, and returns the last
/// value read. Metrics hooks run on the metrics thread, so a count can lag the request that
/// caused it.
async fn wait_for_metric<T: PartialEq>(read: impl Fn() -> T, want: T) -> T {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let value = read();
        if value == want || Instant::now() >= deadline {
            return value;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// Echoes its input, or panics on every call when `always_panics` is set.
struct MaybePanicPredictor {
    always_panics: bool,
}

impl Predictor for MaybePanicPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        if self.always_panics {
            panic!("intentional panic during inference");
        }
        Ok(inp)
    }
}

// Worker 0 starts fine, but its predictor panics on its first batch and its factory then fails on
// every rebuild attempt, so it is marked Dead. The router must skip it and serve every request
// from workers 1 and 2.
#[tokio::test(flavor = "multi_thread")]
async fn test_dead_worker_is_skipped_by_router() {
    let worker_zero_builds = Arc::new(AtomicU32::new(0));
    let batcher = get_batcher(
        Arc::new(move |worker_id: u8| {
            if worker_id == 0 && worker_zero_builds.fetch_add(1, Ordering::SeqCst) > 0 {
                panic!("intentional factory failure rebuilding worker 0");
            }
            Ok::<_, TestError>(MaybePanicPredictor {
                always_panics: worker_id == 0,
            })
        }),
        // Room for the whole burst on the two healthy workers, so any rejection is a routing bug
        // rather than backpressure.
        config_builder(4, 10, 3)
            .queue_size(NonZeroU32::new(64).unwrap())
            .build(),
    )
    .await
    .unwrap();

    // Round-robin routing sends one of the first few requests to worker 0, which kills it.
    for i in 0..10u64 {
        let _ = batcher.predict(i).await;
        if batcher.worker_status(0).unwrap().predictor_status != PredictorStatus::Alive {
            break;
        }
    }
    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Dead, Duration::from_secs(2)).await,
        "worker 0 should be marked Dead after its rebuilds keep failing"
    );

    let handles: Vec<_> = (0..30u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    let results = join(handles).await;
    assert!(
        results.iter().all(|r| r.is_ok()),
        "every request should be served by the healthy workers: {results:?}"
    );
}

// Sleeps, then panics on its first call only. The panic flag is shared across rebuilds.
struct SlowPanicOncePredictor {
    has_panicked: Arc<AtomicBool>,
    delay: Duration,
}

impl Predictor for SlowPanicOncePredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        if !self.has_panicked.swap(true, Ordering::SeqCst) {
            std::thread::sleep(self.delay);
            panic!("intentional panic during inference");
        }
        Ok(inp)
    }
}

/// Factory for [`SlowPanicOncePredictor`] that sleeps for `rebuild_delay` on every build after
/// the first, so the predictor stays in its rebuilding state long enough to observe.
fn slow_rebuild_factory(
    rebuild_delay: Duration,
    panic_delay: Duration,
) -> Arc<dyn Fn(u8) -> Result<SlowPanicOncePredictor, TestError> + Send + Sync> {
    let has_panicked = Arc::new(AtomicBool::new(false));
    let built_once = Arc::new(AtomicBool::new(false));
    Arc::new(move |_worker_id| {
        if built_once.swap(true, Ordering::SeqCst) {
            std::thread::sleep(rebuild_delay);
        }
        Ok(SlowPanicOncePredictor {
            has_panicked: Arc::clone(&has_panicked),
            delay: panic_delay,
        })
    })
}

// A batch whose timeout fires while the predictor is being rebuilt fails straight away with
// InternalError instead of waiting for the rebuild, and the worker serves requests again once the
// rebuild finishes. Also a regression test: this batch used to hit `unreachable!` in the worker
// loop, which left the worker unable to serve anything after the rebuild.
//
// Timeline (ms): req 1 at 0 → its batch times out at 100 → predict_batch sleeps until ~180 and
// panics → rebuild runs ~180–680. Req 2 is sent at 130 while the predictor is still alive, and its
// batch timer fires at ~230, during the rebuild. Req 3 is sent after req 2 fails.
#[tokio::test(flavor = "multi_thread")]
async fn test_timeout_batch_during_rebuild_fails_fast() {
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(500), Duration::from_millis(80)),
        config(8, 100, 1),
    )
    .await
    .unwrap();

    let b = batcher.clone();
    let first = tokio::spawn(async move { b.predict(1).await });

    tokio::time::sleep(Duration::from_millis(130)).await;
    let sent = Instant::now();
    let second = batcher.predict(2).await;
    let waited = sent.elapsed();

    assert!(
        matches!(first.await.unwrap(), Err(BatchinfError::InternalError)),
        "the batch that panicked should fail with InternalError"
    );
    assert!(
        matches!(second, Err(BatchinfError::InternalError)),
        "a batch that times out during the rebuild should fail with InternalError: {second:?}"
    );
    // Failing fast takes ~100ms (the batch timeout). Waiting for the rebuild would take ~550ms.
    assert!(
        waited < Duration::from_millis(300),
        "the batch should fail when its timeout fires, not after the rebuild: took {waited:?}"
    );

    // `predict` waits out the rest of the rebuild, then runs on the rebuilt predictor.
    assert_eq!(
        batcher.predict(3).await.unwrap(),
        3,
        "the worker should serve requests again once the rebuild finishes"
    );
}

// While a single worker's predictor is rebuilding, `try_predict` rejects new requests as
// temporarily full, not as permanently unavailable. `predict` waits for the rebuild instead and
// then succeeds.
#[tokio::test(flavor = "multi_thread")]
async fn test_rebuilding_single_worker_returns_queue_full() {
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(300), Duration::ZERO),
        config(1, 10, 1),
    )
    .await
    .unwrap();

    // Trigger the panic and the rebuild.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );

    assert!(
        wait_for_predictor_status(
            &batcher,
            0,
            PredictorStatus::Rebuilding,
            Duration::from_millis(200)
        )
        .await,
        "predictor should be rebuilding after the panic"
    );

    // Fail-fast variant: rejected immediately while the rebuild is in progress.
    let rejected = batcher.try_predict(2).await;
    assert!(
        matches!(rejected, Err(BatchinfError::QueueFullError)),
        "expected QueueFullError from try_predict while rebuilding, got {rejected:?}"
    );

    // Waiting variant: issued during the rebuild, completes once the predictor is back. The
    // timeout turns a missed wake-up into a failure instead of a hang.
    let waited = tokio::time::timeout(Duration::from_secs(2), batcher.predict(3))
        .await
        .expect("predict should be woken when the rebuild finishes");
    assert_eq!(waited.unwrap(), 3);
    assert_eq!(
        batcher.worker_status(0).unwrap().predictor_status,
        PredictorStatus::Alive
    );
}

// With a slow single worker and room for one queued request, a burst overflows the queue.
// `try_predict` reports that as QueueFullError; `predict` waits for room and every request
// completes. Runs with batch sizes 1 and 2: with a batch size of 1, the only dequeue that can
// wake a waiter is the first request of each batch.
#[tokio::test(flavor = "multi_thread")]
async fn test_predict_waits_for_queue_capacity() {
    for batch_size in [1u32, 2] {
        let batcher = get_batcher(
            factory(SlowEchoPredictor),
            config_builder(batch_size, 5, 1)
                .queue_size(NonZeroU32::new(1).unwrap())
                .build(),
        )
        .await
        .unwrap();

        // Premise: this burst really does overflow the queue.
        let handles: Vec<_> = (0..20u64)
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { b.try_predict(i).await })
            })
            .collect();
        let rejected = join(handles)
            .await
            .iter()
            .filter(|r| matches!(r, Err(BatchinfError::QueueFullError)))
            .count();
        assert!(
            rejected > 0,
            "batch_size {batch_size}: the burst should overflow the queue for try_predict"
        );

        // The same burst through `predict` waits for room instead of failing.
        let handles: Vec<_> = (0..20u64)
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect();
        let results = tokio::time::timeout(Duration::from_secs(10), join(handles))
            .await
            .unwrap_or_else(|_| {
                panic!("batch_size {batch_size}: a waiting predict was never woken")
            });
        for (input, result) in results {
            assert_eq!(
                result.unwrap(),
                input,
                "batch_size {batch_size}: every waiting request should complete"
            );
        }
    }
}

// Every caller waiting in `predict` must be woken when the last worker dies, not just one. Once the
// last worker is gone nothing is dequeued again, so a waiter that misses this wakeup would hang
// forever. Guards the `notify_waiters` on the dead path against becoming `notify_one`.
#[tokio::test(flavor = "multi_thread")]
async fn test_all_waiting_predicts_fail_when_last_worker_dies() {
    const WAITERS: u64 = 8;

    let builds = Arc::new(AtomicU32::new(0));
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            // The first build succeeds; every rebuild attempt fails.
            if builds.fetch_add(1, Ordering::SeqCst) > 0 {
                panic!("intentional factory failure during rebuild");
            }
            Ok::<_, TestError>(MaybePanicPredictor {
                always_panics: true,
            })
        }),
        // Rebuild attempts at 0ms, 150ms and 450ms after the panic, then the worker is Dead.
        retry_config(2, 150, 1_000),
    )
    .await
    .unwrap();

    // Trigger the panic and the (failing) rebuild.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );

    // While the only worker is rebuilding, every request is told to wait.
    let handles: Vec<_> = (0..WAITERS)
        .map(|i| {
            let batcher = batcher.clone();
            tokio::spawn(async move { batcher.predict(i).await })
        })
        .collect();

    // Make sure the callers are actually blocked waiting, not already finished, before the worker
    // dies.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        batcher.worker_status(0).unwrap().predictor_status,
        PredictorStatus::Rebuilding,
        "the rebuild should still be running, so the callers are waiting"
    );
    assert!(
        handles.iter().all(|h| !h.is_finished()),
        "every caller should be waiting for the rebuild"
    );

    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("every waiting predict should be woken when the last worker dies");
    for result in results {
        assert!(
            matches!(result, Err(BatchinfError::NoAvailableWorkersError)),
            "expected NoAvailableWorkersError, got {result:?}"
        );
    }
    assert_eq!(
        batcher.worker_status(0).unwrap().predictor_status,
        PredictorStatus::Dead
    );
}

// A caller waiting in `predict` for a rebuilding worker must be woken when the rebuild gives up,
// and get NoAvailableWorkersError rather than waiting forever.
#[tokio::test(flavor = "multi_thread")]
async fn test_waiting_predict_fails_when_last_worker_dies() {
    let builds = Arc::new(AtomicU32::new(0));
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            // The first build succeeds; every rebuild attempt fails.
            if builds.fetch_add(1, Ordering::SeqCst) > 0 {
                panic!("intentional factory failure during rebuild");
            }
            Ok::<_, TestError>(MaybePanicPredictor {
                always_panics: true,
            })
        }),
        // Rebuild attempts at 0ms, 50ms and 150ms after the panic, then the worker is Dead.
        retry_config(2, 50, 1_000),
    )
    .await
    .unwrap();

    // Trigger the panic and the (failing) rebuild.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );

    // Issued while the worker is rebuilding (or just after it died): waits, then is told that
    // no worker is left.
    let waited = tokio::time::timeout(Duration::from_secs(2), batcher.predict(2))
        .await
        .expect("a waiting predict should be woken when the last worker dies");
    assert!(
        matches!(waited, Err(BatchinfError::NoAvailableWorkersError)),
        "expected NoAvailableWorkersError, got {waited:?}"
    );
    assert_eq!(
        batcher.worker_status(0).unwrap().predictor_status,
        PredictorStatus::Dead
    );
}

// `predict_with_timeout` bounds the wait for room as well as the wait for the result.
#[tokio::test(flavor = "multi_thread")]
async fn test_predict_with_timeout_bounds_wait_for_capacity() {
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(500), Duration::ZERO),
        config(1, 10, 1),
    )
    .await
    .unwrap();

    // Trigger the panic and a 500ms rebuild.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );
    assert!(
        wait_for_predictor_status(
            &batcher,
            0,
            PredictorStatus::Rebuilding,
            Duration::from_millis(200)
        )
        .await
    );

    // There is no room until the rebuild finishes, so this waits and then times out.
    let start = Instant::now();
    let result = batcher
        .predict_with_timeout(2, Duration::from_millis(50))
        .await;
    let elapsed = start.elapsed();

    assert!(
        matches!(result, Err(BatchinfError::TimeoutError)),
        "expected TimeoutError while waiting for room, got {result:?}"
    );
    assert!(
        elapsed < Duration::from_millis(300),
        "the timeout should interrupt the wait for room, took {elapsed:?}"
    );
}

// Records which worker ran each batch, and takes long enough that workers overlap.
struct RecordingPredictor {
    worker_id: u8,
    batches_per_worker: Arc<[AtomicU32]>,
}

impl Predictor for RecordingPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        self.batches_per_worker[self.worker_id as usize].fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        Ok(inp)
    }
}

// Under a burst of concurrent requests with a slow predictor, every worker should take a share
// of the load and no request should be rejected while channels have room.
#[tokio::test(flavor = "multi_thread")]
async fn test_saturation_spreads_load_across_workers() {
    let pool_size = 3;
    let batches_per_worker: Arc<[AtomicU32]> = (0..pool_size)
        .map(|_| AtomicU32::new(0))
        .collect::<Vec<_>>()
        .into();
    let counts = Arc::clone(&batches_per_worker);

    let batcher = get_batcher(
        Arc::new(move |worker_id| {
            Ok::<_, TestError>(RecordingPredictor {
                worker_id,
                batches_per_worker: Arc::clone(&counts),
            })
        }),
        // Room for the whole burst, so any rejection would be a routing bug.
        config_builder(4, 5, pool_size as u8)
            .queue_size(NonZeroU32::new(64).unwrap())
            .build(),
    )
    .await
    .unwrap();

    let handles: Vec<_> = (0..60u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    let results = join(handles).await;

    assert!(
        results.iter().all(|r| r.is_ok()),
        "no request should be rejected while channels have room: {results:?}"
    );
    for (worker_id, count) in batches_per_worker.iter().enumerate() {
        assert!(
            count.load(Ordering::SeqCst) > 0,
            "worker {worker_id} ran no batches; load was not spread"
        );
    }
}

/// Config for a single worker with the given factory retry settings.
fn retry_config(retries: u8, backoff_ms: u64, max_wait_ms: u64) -> BatcherConfig {
    config_builder(4, 10, 1)
        .worker_start_retries(retries)
        .worker_start_backoff_start(Duration::from_millis(backoff_ms))
        .max_worker_retry_wait(Duration::from_millis(max_wait_ms))
        .build()
}

/// Factory that returns an error on every call and counts how often it was called.
fn always_failing_factory(
    calls: &Arc<AtomicU32>,
) -> Arc<dyn Fn(u8) -> Result<EchoPredictor, TestError> + Send + Sync> {
    let calls = Arc::clone(calls);
    Arc::new(move |_worker_id| {
        calls.fetch_add(1, Ordering::SeqCst);
        Err(TestError)
    })
}

// With 2 retries the factory is called 3 times, with waits of 50ms and 100ms between calls and no
// wait after the last one. Too fast means the backoff is skipped; too slow means it also sleeps
// after the final attempt (which would add another 200ms).
#[tokio::test(flavor = "multi_thread")]
async fn test_factory_retries_with_doubling_backoff() {
    let calls = Arc::new(AtomicU32::new(0));
    let start = Instant::now();
    let result = get_batcher(always_failing_factory(&calls), retry_config(2, 50, 10_000)).await;
    let elapsed = start.elapsed();

    assert!(
        matches!(
            result,
            Err(StartupError::WorkerStartFailure {
                worker_id: 0,
                err: TestError
            })
        ),
        "startup should fail once the factory's retries are used up"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3, "1 attempt + 2 retries");
    assert!(
        elapsed >= Duration::from_millis(150),
        "expected waits of 50ms + 100ms between attempts, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(300),
        "should not wait after the final attempt, took {elapsed:?}"
    );
}

// The wait doubles from 20ms but is capped at 30ms: 20 + 30 + 30 + 30 = 110ms across 4 retries.
// Uncapped it would be 20 + 40 + 80 + 160 = 300ms.
#[tokio::test(flavor = "multi_thread")]
async fn test_factory_backoff_is_capped() {
    let calls = Arc::new(AtomicU32::new(0));
    let start = Instant::now();
    let result = get_batcher(always_failing_factory(&calls), retry_config(4, 20, 30)).await;
    let elapsed = start.elapsed();

    assert!(matches!(
        result,
        Err(StartupError::WorkerStartFailure {
            worker_id: 0,
            err: TestError
        })
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 5, "1 attempt + 4 retries");
    assert!(
        elapsed >= Duration::from_millis(110),
        "expected capped waits totalling 110ms, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(250),
        "the wait should be capped by max_worker_retry_wait, took {elapsed:?}"
    );
}

// Zero retries means a single attempt and no waiting, even with a long backoff configured.
#[tokio::test(flavor = "multi_thread")]
async fn test_zero_retries_is_a_single_attempt() {
    let calls = Arc::new(AtomicU32::new(0));
    let start = Instant::now();
    let result = get_batcher(
        always_failing_factory(&calls),
        retry_config(0, 1_000, 10_000),
    )
    .await;
    let elapsed = start.elapsed();

    assert!(matches!(
        result,
        Err(StartupError::WorkerStartFailure {
            worker_id: 0,
            err: TestError
        })
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(
        elapsed < Duration::from_millis(300),
        "with no retries startup should fail without waiting for the backoff, took {elapsed:?}"
    );
}

// One failing worker fails the whole startup, even when the others build fine.
#[tokio::test(flavor = "multi_thread")]
async fn test_startup_fails_when_one_worker_cannot_start() {
    let result = get_batcher(
        Arc::new(|worker_id: u8| {
            if worker_id == 1 {
                return Err(TestError);
            }
            Ok(EchoPredictor)
        }),
        config(4, 10, 3),
    )
    .await;

    assert!(
        matches!(
            result,
            Err(StartupError::WorkerStartFailure {
                worker_id: 1,
                err: TestError
            })
        ),
        "startup should fail and name the worker that could not build its predictor"
    );
}

// A factory that takes longer than `startup_timeout` fails startup at the deadline, without
// waiting for the factory to finish.
#[tokio::test(flavor = "multi_thread")]
async fn test_startup_times_out_with_slow_factory() {
    let start = Instant::now();
    let result = get_batcher(
        Arc::new(|_worker_id| {
            std::thread::sleep(Duration::from_millis(400));
            Ok::<_, TestError>(EchoPredictor)
        }),
        config_builder(4, 10, 1)
            .startup_timeout(Duration::from_millis(50))
            .build(),
    )
    .await;
    let elapsed = start.elapsed();

    assert!(
        matches!(result, Err(StartupError::Timeout)),
        "startup should time out"
    );
    assert!(
        elapsed < Duration::from_millis(300),
        "startup should return at the deadline, not when the factory finishes, took {elapsed:?}"
    );
}

// A factory that fails twice and then succeeds leaves the worker healthy.
#[tokio::test(flavor = "multi_thread")]
async fn test_factory_succeeds_on_a_retry() {
    let calls = Arc::new(AtomicU32::new(0));
    let counter = Arc::clone(&calls);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            if counter.fetch_add(1, Ordering::SeqCst) < 2 {
                panic!("intentional factory failure");
            }
            Ok::<_, TestError>(EchoPredictor)
        }),
        retry_config(3, 5, 100),
    )
    .await
    .unwrap();

    assert_eq!(batcher.predict(7).await.unwrap(), 7);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "two failures, then success"
    );
    assert_eq!(
        batcher.worker_status(0).unwrap().predictor_status,
        PredictorStatus::Alive
    );
}

// Rebuilding after a predict_batch panic uses the same retry settings: here the first rebuild
// attempt fails and the second succeeds.
#[tokio::test(flavor = "multi_thread")]
async fn test_rebuild_after_panic_retries_factory() {
    let calls = Arc::new(AtomicU32::new(0));
    let counter = Arc::clone(&calls);
    let has_panicked = Arc::new(AtomicBool::new(false));
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            // Call 0 builds the first predictor, call 1 is the failed rebuild attempt.
            if counter.fetch_add(1, Ordering::SeqCst) == 1 {
                panic!("intentional factory failure during rebuild");
            }
            Ok::<_, TestError>(SlowPanicOncePredictor {
                has_panicked: Arc::clone(&has_panicked),
                delay: Duration::ZERO,
            })
        }),
        {
            // The fields are public, so a built config can still be adjusted.
            let mut config = retry_config(2, 5, 100);
            config.batch_size = NonZeroU32::new(1).unwrap();
            config
        },
    )
    .await
    .unwrap();

    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );

    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Alive, Duration::from_secs(2))
            .await,
        "the predictor should be rebuilt on the second attempt"
    );
    // Give the Rebuilding → Alive transition a moment in case the poll saw the initial Alive.
    let deadline = Instant::now() + Duration::from_secs(2);
    while calls.load(Ordering::SeqCst) < 3 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "build, failed rebuild, rebuild"
    );

    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Alive, Duration::from_secs(2))
            .await
    );
    assert_eq!(batcher.predict(2).await.unwrap(), 2);
}

// Dropping the batcher while a rebuild is waiting between factory attempts cuts the wait short:
// shutdown completes quickly instead of sitting out the backoff, and no further attempts are made.
#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_cancels_rebuild_backoff() {
    const BACKOFF: Duration = Duration::from_secs(3);

    let calls = Arc::new(AtomicU32::new(0));
    let counter = Arc::clone(&calls);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            // Call 0 builds the first predictor; every rebuild attempt fails.
            if counter.fetch_add(1, Ordering::SeqCst) > 0 {
                return Err(TestError);
            }
            Ok(MaybePanicPredictor {
                always_panics: true,
            })
        }),
        {
            let mut config =
                retry_config(3, BACKOFF.as_millis() as u64, BACKOFF.as_millis() as u64);
            config.batch_size = NonZeroU32::new(1).unwrap();
            config
        },
    )
    .await
    .unwrap();

    // Trigger the panic and the rebuild.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );

    // Wait until the first rebuild attempt has failed: the thread is now in its backoff wait.
    let deadline = Instant::now() + Duration::from_secs(2);
    while calls.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2, "build, failed rebuild");
    assert_eq!(
        batcher.worker_status(0).unwrap().predictor_status,
        PredictorStatus::Rebuilding
    );

    let waiter = batcher.shutdown_waiter();
    let start = Instant::now();
    drop(batcher);
    tokio::time::timeout(BACKOFF, waiter.wait())
        .await
        .expect("shutdown should not wait out the rebuild backoff");
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "shutdown should cut the backoff short, took {:?}",
        start.elapsed()
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "no factory attempt should be made after shutdown"
    );
}

// Echoes its input and records every batch it was asked to run.
struct BatchRecordingPredictor {
    batches: Arc<std::sync::Mutex<Vec<Vec<u64>>>>,
}

impl Predictor for BatchRecordingPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        self.batches.lock().unwrap().push(inp.clone());
        Ok(inp)
    }
}

/// Factory for [`BatchRecordingPredictor`] plus a handle to the batches it records.
#[allow(clippy::type_complexity)]
fn batch_recording_factory() -> (
    Arc<dyn Fn(u8) -> Result<BatchRecordingPredictor, TestError> + Send + Sync>,
    Arc<std::sync::Mutex<Vec<Vec<u64>>>>,
) {
    let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&batches);
    let factory = Arc::new(move |_worker_id| {
        Ok(BatchRecordingPredictor {
            batches: Arc::clone(&recorded),
        })
    });
    (factory, batches)
}

// Regression test: a batch in which every request was cancelled used to panic the inference
// thread while filtering, leaving the worker permanently dead. The worker must keep serving.
#[tokio::test(flavor = "multi_thread")]
async fn test_fully_cancelled_batch_does_not_kill_worker() {
    let (factory, _batches) = batch_recording_factory();
    let batcher = get_batcher(factory, config(8, 100, 1)).await.unwrap();

    // Times out at 20ms. Its batch fires at 100ms, by which time its only request is cancelled.
    let cancelled = batcher
        .predict_with_timeout(1, Duration::from_millis(20))
        .await;
    assert!(matches!(cancelled, Err(BatchinfError::TimeoutError)));

    // Let the cancelled batch fire.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let WorkerSnapshot {
        worker_status,
        predictor_status,
        ..
    } = batcher.worker_status(0).unwrap();
    assert_eq!(predictor_status, PredictorStatus::Alive);
    assert_ne!(worker_status, WorkerStatus::Crashed);

    // The worker still serves requests, more than once.
    assert_eq!(batcher.predict(2).await.unwrap(), 2);
    assert_eq!(batcher.predict(3).await.unwrap(), 3);
}

// A batch whose requests were all cancelled should be skipped, not passed to the predictor as an
// empty slice.
#[tokio::test(flavor = "multi_thread")]
async fn test_fully_cancelled_batch_is_not_sent_to_predictor() {
    let (factory, batches) = batch_recording_factory();
    let batcher = get_batcher(factory, config(8, 100, 1)).await.unwrap();

    let cancelled = batcher
        .predict_with_timeout(1, Duration::from_millis(20))
        .await;
    assert!(matches!(cancelled, Err(BatchinfError::TimeoutError)));
    tokio::time::sleep(Duration::from_millis(200)).await;

    assert_eq!(batcher.predict(2).await.unwrap(), 2);

    let batches = batches.lock().unwrap().clone();
    assert!(
        batches.iter().all(|batch| !batch.is_empty()),
        "predict_batch was called with an empty batch: {batches:?}"
    );
    assert_eq!(batches, vec![vec![2]], "only the live request should run");
}

// In a mixed batch, cancelled requests are removed before inference and every live caller still
// gets its own result back, even though filtering reorders the batch.
#[tokio::test(flavor = "multi_thread")]
async fn test_cancelled_requests_are_filtered_from_mixed_batch() {
    let (factory, batches) = batch_recording_factory();
    // Long batch timeout, so the batch only fires once it reaches 6 requests.
    let batcher = get_batcher(factory, config(6, 10_000, 1)).await.unwrap();

    // Three requests that time out while waiting in the batch.
    for i in [100u64, 101, 102] {
        let cancelled = batcher
            .predict_with_timeout(i, Duration::from_millis(20))
            .await;
        assert!(matches!(cancelled, Err(BatchinfError::TimeoutError)));
    }

    // Three live requests fill the batch to capacity and trigger it.
    let handles: Vec<_> = [1u64, 2, 3]
        .into_iter()
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { (i, b.predict(i).await) })
        })
        .collect();
    for (input, result) in join(handles).await {
        assert_eq!(
            result.unwrap(),
            input,
            "caller got another request's result"
        );
    }

    let batches = batches.lock().unwrap().clone();
    assert_eq!(batches.len(), 1, "expected a single batch: {batches:?}");
    let mut ran = batches[0].clone();
    ran.sort_unstable();
    assert_eq!(
        ran,
        vec![1, 2, 3],
        "cancelled requests should not reach the predictor"
    );
}

// `blocking_try_predict` is for callers outside async code. Called from a plain OS thread, it queues
// the request and blocks that thread until the result arrives.
#[tokio::test(flavor = "multi_thread")]
async fn test_blocking_predict_from_plain_thread() {
    let batcher = get_batcher(factory(EchoPredictor), config(4, 10, 1))
        .await
        .unwrap();

    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let b = batcher.clone();
    std::thread::spawn(move || {
        let _ = done_tx.send(b.blocking_try_predict(7));
    });

    let result = tokio::time::timeout(Duration::from_secs(2), done_rx)
        .await
        .expect("blocking_try_predict should return once inference completes")
        .expect("the calling thread should not panic");
    assert_eq!(result.unwrap(), 7);
}

// Several plain threads can call `blocking_try_predict` at once, and each gets its own result.
#[tokio::test(flavor = "multi_thread")]
async fn test_blocking_predict_from_many_threads() {
    let batcher = get_batcher(
        factory(EchoPredictor),
        // Room for every request, so none is rejected as full.
        config_builder(4, 10, 2)
            .queue_size(NonZeroU32::new(64).unwrap())
            .build(),
    )
    .await
    .unwrap();

    let threads: Vec<_> = (0..16u64)
        .map(|i| {
            let b = batcher.clone();
            std::thread::spawn(move || (i, b.blocking_try_predict(i)))
        })
        .collect();

    // Joining blocks, so do it off the async runtime.
    let results = tokio::task::spawn_blocking(move || {
        threads
            .into_iter()
            .map(|t| t.join().expect("a calling thread panicked"))
            .collect::<Vec<_>>()
    })
    .await
    .unwrap();

    for (input, result) in results {
        assert_eq!(result.unwrap(), input);
    }
}

// `blocking_try_predict` fails fast like `try_predict`: while the only worker is rebuilding, it
// returns QueueFullError immediately instead of blocking until the rebuild finishes.
#[tokio::test(flavor = "multi_thread")]
async fn test_blocking_predict_fails_fast_when_no_room() {
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(500), Duration::ZERO),
        config(1, 10, 1),
    )
    .await
    .unwrap();

    // Trigger the panic and a 500ms rebuild.
    let first = batcher.predict(1).await;
    assert!(
        matches!(first, Err(BatchinfError::InternalError)),
        "{first:?}"
    );
    assert!(
        wait_for_predictor_status(
            &batcher,
            0,
            PredictorStatus::Rebuilding,
            Duration::from_millis(200)
        )
        .await
    );

    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let b = batcher.clone();
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let result = b.blocking_try_predict(2);
        let _ = done_tx.send((result, start.elapsed()));
    });

    let (result, elapsed) = tokio::time::timeout(Duration::from_secs(2), done_rx)
        .await
        .expect("blocking_try_predict should not block while there is no room")
        .expect("the calling thread should not panic");
    assert!(
        matches!(result, Err(BatchinfError::QueueFullError)),
        "expected QueueFullError, got {result:?}"
    );
    assert!(
        elapsed < Duration::from_millis(200),
        "blocking_try_predict should return without waiting for the rebuild, took {elapsed:?}"
    );
}

// The documented contract: calling `blocking_try_predict` from async code panics rather than
// blocking a runtime thread.
#[tokio::test(flavor = "multi_thread")]
#[should_panic]
async fn test_blocking_predict_panics_in_async_context() {
    let batcher = get_batcher(factory(EchoPredictor), config(4, 10, 1))
        .await
        .unwrap();
    let _ = batcher.blocking_try_predict(1);
}

// `Predictor` stays usable as a trait object: `input_weight` has no `self`, so without its
// `where Self: Sized` this would not compile. Calling `predict_batch` through `dyn` still works.
#[test]
fn test_predictor_is_dyn_compatible() {
    let mut boxed: Box<dyn Predictor<Input = u64, Output = u64, Error = TestError>> =
        Box::new(EchoPredictor);
    assert_eq!(boxed.predict_batch(vec![1, 2]).unwrap(), vec![1, 2]);
}

// The builder takes the two required settings and fills in documented defaults for the rest.
#[test]
fn test_config_builder_defaults() {
    let config =
        BatcherConfig::builder(NonZeroU32::new(16).unwrap(), Duration::from_millis(25)).build();

    assert_eq!(config.batch_size.get(), 16);
    assert_eq!(config.batch_timeout, Duration::from_millis(25));
    assert_eq!(config.pool_size, BatcherConfig::DEFAULT_POOL_SIZE);
    assert_eq!(config.pool_size.get(), 1);
    assert_eq!(
        config.queue_size.get(),
        16,
        "queue_size should default to batch_size"
    );
    assert_eq!(
        config.worker_start_retries,
        BatcherConfig::DEFAULT_WORKER_START_RETRIES
    );
    assert_eq!(
        config.worker_start_backoff_start,
        BatcherConfig::DEFAULT_WORKER_START_BACKOFF_START
    );
    assert_eq!(
        config.max_worker_retry_wait,
        BatcherConfig::DEFAULT_MAX_WORKER_RETRY_WAIT
    );
    assert_eq!(
        config.startup_timeout,
        BatcherConfig::DEFAULT_STARTUP_TIMEOUT
    );
    assert_eq!(
        config.metrics_queue_size,
        BatcherConfig::DEFAULT_METRICS_QUEUE_SIZE
    );
    assert_eq!(config.metrics_queue_size.get(), 1024);
    assert_eq!(
        config.max_batch_weight,
        BatcherConfig::DEFAULT_MAX_BATCH_WEIGHT
    );
    assert_eq!(
        config.max_batch_weight.get(),
        u64::MAX,
        "batches should have no weight limit in practice by default"
    );
    assert!(
        config.preferred_batch_sizes.is_empty(),
        "there should be no preferred batch sizes by default"
    );
}

// Every option can be overridden in one chained expression, and an explicit queue_size is not
// replaced by the default.
#[test]
fn test_config_builder_overrides() {
    let config = BatcherConfig::builder(NonZeroU32::new(8).unwrap(), Duration::from_millis(5))
        .pool_size(NonZeroU8::new(4).unwrap())
        .queue_size(NonZeroU32::new(100).unwrap())
        .worker_start_retries(0)
        .worker_start_backoff_start(Duration::from_millis(7))
        .max_worker_retry_wait(Duration::from_millis(70))
        .startup_timeout(Duration::from_secs(9))
        .metrics_queue_size(NonZeroUsize::new(4096).unwrap())
        .max_batch_weight(NonZeroU64::new(1 << 20).unwrap())
        .build();

    assert_eq!(config.batch_size.get(), 8);
    assert_eq!(config.batch_timeout, Duration::from_millis(5));
    assert_eq!(config.pool_size.get(), 4);
    assert_eq!(config.queue_size.get(), 100);
    assert_eq!(config.worker_start_retries, 0);
    assert_eq!(config.worker_start_backoff_start, Duration::from_millis(7));
    assert_eq!(config.max_worker_retry_wait, Duration::from_millis(70));
    assert_eq!(config.startup_timeout, Duration::from_secs(9));
    assert_eq!(config.metrics_queue_size.get(), 4096);
    assert_eq!(config.max_batch_weight.get(), 1 << 20);
}

// The builder's methods do not consume it: it can be configured step by step from a variable,
// and `build` can be called more than once.
#[test]
fn test_config_builder_is_reusable() {
    let mut builder = BatcherConfig::builder(NonZeroU32::new(8).unwrap(), Duration::from_millis(5));
    builder.pool_size(NonZeroU8::new(2).unwrap());

    let first = builder.build();
    assert_eq!(first.pool_size.get(), 2);
    assert_eq!(first.queue_size.get(), 8);

    // Later changes affect only configs built afterwards.
    builder.queue_size(NonZeroU32::new(64).unwrap());
    let second = builder.build();
    assert_eq!(second.pool_size.get(), 2);
    assert_eq!(second.queue_size.get(), 64);
    assert_eq!(first.queue_size.get(), 8);
}

fn preferred(values: &[u32]) -> Vec<NonZeroU32> {
    values
        .iter()
        .map(|&v| NonZeroU32::new(v).unwrap())
        .collect()
}

/// Factory for [`EchoPredictor`] that counts how many times it is called.
fn counting_factory(
    calls: &Arc<AtomicU32>,
) -> Arc<dyn Fn(u8) -> Result<EchoPredictor, TestError> + Send + Sync> {
    let calls = Arc::clone(calls);
    Arc::new(move |_worker_id| {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(EchoPredictor)
    })
}

// An invalid config is rejected by `get_batcher` with `InvalidConfig`, before any worker is
// started, so the factory is never called. The builder itself does not reject it.
#[tokio::test(flavor = "multi_thread")]
async fn test_invalid_preferred_batch_sizes_are_rejected_at_startup() {
    let cases = [
        (
            preferred(&[16, 8]),
            BatchConfigError::UnsortedPreferredBatchSizes,
        ),
        (
            preferred(&[8, 8]),
            BatchConfigError::DuplicatePreferredBatchSize(8),
        ),
        (
            preferred(&[8, 64]),
            BatchConfigError::PreferredBatchSizeTooLarge {
                size: 64,
                batch_size: 32,
            },
        ),
        (
            preferred(&[1, 2, 3, 4, 5, 6, 7, 8, 9]),
            BatchConfigError::TooManyPreferredBatchSizes { count: 9, max: 8 },
        ),
    ];

    for (sizes, expected) in cases {
        let calls = Arc::new(AtomicU32::new(0));
        let config = config_builder(32, 10, 2)
            .preferred_batch_sizes(sizes.clone())
            .build();
        let result = get_batcher(counting_factory(&calls), config).await;

        match result {
            Err(StartupError::InvalidConfig(err)) => {
                assert_eq!(err, expected, "wrong reason for preferred sizes {sizes:?}");
            }
            Err(other) => panic!("expected InvalidConfig for {sizes:?}, got {other:?}"),
            Ok(_) => panic!("preferred sizes {sizes:?} should be rejected"),
        }
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "no worker should be started for an invalid config: {sizes:?}"
        );
    }
}

// The config's fields are public, so it can be changed after `build`. `get_batcher` checks the
// config it is given, so such a change cannot get around the validation.
#[tokio::test(flavor = "multi_thread")]
async fn test_config_changed_after_build_is_validated() {
    let calls = Arc::new(AtomicU32::new(0));
    let mut config = config(32, 10, 1);
    config.preferred_batch_sizes = preferred(&[8, 64]);

    let result = get_batcher(counting_factory(&calls), config).await;
    assert!(
        matches!(
            result,
            Err(StartupError::InvalidConfig(
                BatchConfigError::PreferredBatchSizeTooLarge { size: 64, .. }
            ))
        ),
        "a preferred size larger than the batch size should be rejected: {:?}",
        result.err()
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "no worker should be started"
    );
}

// `InvalidConfig` exposes the reason as its source rather than repeating it in its message, so
// error reporters that print the chain show it once.
#[tokio::test(flavor = "multi_thread")]
async fn test_invalid_config_error_exposes_the_reason_as_source() {
    use std::error::Error;

    let config = config_builder(32, 10, 1)
        .preferred_batch_sizes(preferred(&[16, 8]))
        .build();
    let err = match get_batcher(factory(EchoPredictor), config).await {
        Err(err) => err,
        Ok(_) => panic!("unsorted preferred sizes should be rejected"),
    };
    assert_eq!(err.to_string(), "Invalid batcher config");
    let source = err.source().expect("the reason should be the source");
    assert_eq!(
        source.to_string(),
        "preferred batch sizes must be in ascending order"
    );
}

// Valid preferred batch sizes pass validation, and the batcher starts and serves.
#[tokio::test(flavor = "multi_thread")]
async fn test_valid_preferred_batch_sizes_start_the_batcher() {
    let config = config_builder(32, 10, 1)
        .preferred_batch_sizes(preferred(&[4, 8, 16, 32]))
        .build();
    let batcher = get_batcher(factory(EchoPredictor), config)
        .await
        .expect("valid preferred batch sizes should start the batcher");
    assert_eq!(batcher.predict(7).await.unwrap(), 7);
}

// A config built with only the required settings is enough to start a working batcher.
#[tokio::test(flavor = "multi_thread")]
async fn test_default_built_config_starts_a_batcher() {
    let config =
        BatcherConfig::builder(NonZeroU32::new(4).unwrap(), Duration::from_millis(10)).build();
    let batcher = get_batcher(factory(EchoPredictor), config).await.unwrap();

    assert_eq!(batcher.pool_status().len(), 1);
    assert_eq!(batcher.predict(5).await.unwrap(), 5);
}

// A factory that panics on every attempt is reported as a panic, not as a returned error.
#[tokio::test(flavor = "multi_thread")]
async fn test_factory_panic_reports_worker_start_panic() {
    let calls = Arc::new(AtomicU32::new(0));
    let counter = Arc::clone(&calls);
    let result = get_batcher(
        Arc::new(move |_worker_id| -> Result<EchoPredictor, TestError> {
            counter.fetch_add(1, Ordering::SeqCst);
            panic!("intentional factory panic");
        }),
        retry_config(1, 0, 0),
    )
    .await;

    assert!(matches!(
        result,
        Err(StartupError::WorkerStartPanic { worker_id: 0 })
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 2, "1 attempt + 1 retry");
}

// The error the factory returns on its last attempt reaches the caller of `get_batcher`, and the
// factory's error type does not need to implement `Clone`.
#[tokio::test(flavor = "multi_thread")]
async fn test_factory_error_is_returned_to_caller() {
    #[derive(Debug, PartialEq)]
    struct LoadError(u32);

    let attempts = Arc::new(AtomicU32::new(0));
    let counter = Arc::clone(&attempts);
    let result = get_batcher(
        Arc::new(move |_worker_id| -> Result<EchoPredictor, LoadError> {
            Err(LoadError(counter.fetch_add(1, Ordering::SeqCst)))
        }),
        retry_config(2, 0, 0),
    )
    .await;

    match result {
        Err(StartupError::WorkerStartFailure { worker_id, err }) => {
            assert_eq!(worker_id, 0);
            assert_eq!(
                err,
                LoadError(2),
                "the error from the last attempt is returned"
            );
        }
        Err(other) => panic!("unexpected startup error: {other:?}"),
        Ok(_) => panic!("startup should fail"),
    }
}

// ****** Failing requests that are queued when a predictor panics ******

/// How a request ended, for comparing outcomes across groups of requests.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Outcome {
    Served,
    InternalError,
    Other,
}

fn outcome(result: &Result<u64, BatchinfError<TestError>>, input: u64) -> Outcome {
    match result {
        Ok(v) if *v == input => Outcome::Served,
        Err(BatchinfError::InternalError) => Outcome::InternalError,
        _ => Outcome::Other,
    }
}

/// Records the size of every batch trigger.
#[derive(Default)]
struct TriggerSizes(std::sync::Mutex<Vec<usize>>);

impl BatcherMetrics for TriggerSizes {
    fn on_batch_trigger(&self, batch_size: usize, _trigger: BatchTrigger) {
        self.0.lock().unwrap().push(batch_size);
    }
}

/// Requests queued behind a predictor panic, grouped by where each one sat when the panic hit.
struct QueuedAtPanic {
    /// The batch that panicked.
    running: Vec<Outcome>,
    /// The batch in the inference thread's job slot.
    in_job_slot: Vec<Outcome>,
    /// The batch the accumulator was blocked handing off.
    handing_off: Vec<Outcome>,
    /// Requests still in the worker's request channel.
    in_channel: Vec<Outcome>,
    /// A request sent once all of the above have finished.
    after: Outcome,
}

/// Fills every place a request can wait on a single worker, then lets the predictor panic.
///
/// Timeline (ms): batch A is sent at 0 and runs until it panics at ~200. Batch B (sent at 20)
/// fills the inference thread's job slot. Batch C (40) fills, and the accumulator blocks handing it
/// off. Requests D (60, three of them, so no batch of 4 fills) wait in the request channel, since
/// the accumulator is blocked. Each of A, B and C holds `batch_size` requests. The rebuild then
/// takes ~200ms.
async fn queue_behind_panic(
    batch_size: u32,
    metrics: Option<Arc<dyn BatcherMetrics>>,
) -> QueuedAtPanic {
    let mut builder = config_builder(batch_size, 50, 1);
    builder.queue_size(NonZeroU32::new(16).unwrap());
    if let Some(m) = metrics {
        builder.metrics(m);
    }
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(200), Duration::from_millis(200)),
        builder.build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let gap = Duration::from_millis(20);
    let n = u64::from(batch_size);
    let a = send(0..n);
    tokio::time::sleep(gap).await;
    let b = send(1_000..1_000 + n);
    tokio::time::sleep(gap).await;
    let c = send(2_000..2_000 + n);
    tokio::time::sleep(gap).await;
    let d = send(3_000..3_003);

    let outcomes = |results: Vec<(u64, Result<u64, BatchinfError<TestError>>)>| -> Vec<Outcome> {
        results.iter().map(|(i, r)| outcome(r, *i)).collect()
    };
    let limit = Duration::from_secs(5);
    let all = tokio::time::timeout(limit, async {
        let running = outcomes(join(a).await);
        let in_job_slot = outcomes(join(b).await);
        let handing_off = outcomes(join(c).await);
        let in_channel = outcomes(join(d).await);
        // `predict` waits out any rest of the rebuild before it is queued.
        let after = outcome(&batcher.predict(4_000).await, 4_000);
        QueuedAtPanic {
            running,
            in_job_slot,
            handing_off,
            in_channel,
            after,
        }
    })
    .await;
    all.expect("every request queued behind the panic should complete")
}

// Requests that were only waiting when a predictor panicked, and never reached it, should all
// get the same treatment, whichever part of the worker they were waiting in: either every one of
// them fails fast, or every one waits for the rebuild and is served.
#[tokio::test(flavor = "multi_thread")]
async fn test_requests_queued_at_panic_share_one_outcome() {
    let q = queue_behind_panic(4, None).await;

    assert!(
        q.running.iter().all(|o| *o == Outcome::InternalError),
        "the batch that panicked should fail with InternalError: {:?}",
        q.running
    );
    let waiting: Vec<Outcome> = [&q.in_job_slot, &q.handing_off, &q.in_channel]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    assert!(
        waiting.iter().all(|o| *o == waiting[0]) && waiting[0] != Outcome::Other,
        "requests waiting behind the panic got different outcomes depending on where they were \
         queued: job slot {:?}, handing off {:?}, request channel {:?}",
        q.in_job_slot,
        q.handing_off,
        q.in_channel
    );
    assert_eq!(
        q.after,
        Outcome::Served,
        "the worker should serve requests again once the rebuild finishes"
    );
}

// A batch only triggers with at least one request in it, also after queued requests were failed
// because the predictor panicked.
#[tokio::test(flavor = "multi_thread")]
async fn test_no_empty_batch_triggers_after_panic() {
    let sizes = Arc::new(TriggerSizes::default());
    queue_behind_panic(4, Some(sizes.clone())).await;

    let sizes = sizes.0.lock().unwrap();
    assert!(
        !sizes.contains(&0),
        "a batch triggered with no requests in it: {sizes:?}"
    );
}

// Once a predictor is Dead it never comes back, so requests already waiting in its accumulator
// must fail straight away, not sit there until their batch timeout fires.
//
// Timeline (ms): batch A fills at 0 and runs until it panics at ~100, then every rebuild attempt
// fails within a few ms. Request E is sent at 20, while the predictor is still alive, and waits in
// the accumulator for a batch timeout of 10s.
#[tokio::test(flavor = "multi_thread")]
async fn test_dead_predictor_fails_buffered_requests_promptly() {
    let has_panicked = Arc::new(AtomicBool::new(false));
    let built_once = AtomicBool::new(false);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            if built_once.swap(true, Ordering::SeqCst) {
                return Err(TestError);
            }
            Ok(SlowPanicOncePredictor {
                has_panicked: Arc::clone(&has_panicked),
                delay: Duration::from_millis(100),
            })
        }),
        config(4, 10_000, 1),
    )
    .await
    .unwrap();

    let batch_a: Vec<_> = (0..4u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let b = batcher.clone();
    let request_e = tokio::spawn(async move { b.predict(99).await });

    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Dead, Duration::from_secs(2)).await,
        "the predictor should be marked Dead after its rebuilds fail"
    );
    join(batch_a).await;

    let result = tokio::time::timeout(Duration::from_secs(1), request_e).await;
    let result = result
        .expect("a request waiting on a Dead predictor should fail promptly, not wait for its batch timeout")
        .unwrap();
    assert!(
        result.is_err(),
        "a request waiting on a Dead predictor cannot be served: {result:?}"
    );
}

// A batch that is still accumulating when the last handle is dropped never runs, so the worker
// exits without reporting a trigger for it.
//
// The request channel only closes once every `Batchinf` handle is gone, and a request that is
// still waiting holds one. So the batch is left holding a request that timed out: it waits in the
// accumulator, which keeps it until the batch triggers (10s here) or the worker exits.
#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_mid_batch_reports_no_trigger() {
    let triggers = Arc::new(TriggerSizes::default());
    let predictor = CountingPredictor::new();
    let batcher = get_batcher(
        factory(predictor.clone()),
        config_builder(8, 10_000, 1)
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();
    let waiter = batcher.shutdown_waiter();

    let result = batcher
        .predict_with_timeout(1, Duration::from_millis(50))
        .await;
    assert!(
        matches!(result, Err(BatchinfError::TimeoutError)),
        "the request should time out while its batch accumulates: {result:?}"
    );
    assert_eq!(
        batcher.worker_status(0).unwrap().batch_len,
        1,
        "the timed out request should still be in the accumulating batch"
    );

    drop(batcher);
    tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .expect("the worker should shut down once the last handle is dropped");

    let triggers = triggers.0.lock().unwrap();
    assert!(
        triggers.is_empty(),
        "no batch ran, but triggers were reported with sizes {triggers:?}"
    );
    assert_eq!(predictor.call_count(), 0, "predict_batch should never run");
}

// A shutdown in the middle of a batch is not a predictor crash. The worker exits without treating
// the batch as failed, so it reports nothing at all: no trigger, no queue depth and no completion.
// Here no batch ever runs, so any metric reported during shutdown comes from the shutdown itself.
//
// As in `test_shutdown_mid_batch_reports_no_trigger`, the batch is left holding a request that timed
// out, because a request that is still waiting keeps the request channel open.
#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_mid_batch_reports_no_metrics() {
    let metrics = Arc::new(QueueMetrics::default());
    let batcher = get_batcher(
        factory(EchoPredictor),
        config_builder(8, 10_000, 1)
            .metrics(metrics.clone())
            .build(),
    )
    .await
    .unwrap();
    let waiter = batcher.shutdown_waiter();

    let result = batcher
        .predict_with_timeout(1, Duration::from_millis(50))
        .await;
    assert!(
        matches!(result, Err(BatchinfError::TimeoutError)),
        "the request should time out while its batch accumulates: {result:?}"
    );
    assert_eq!(
        batcher.worker_status(0).unwrap().batch_len,
        1,
        "the timed out request should still be in the accumulating batch"
    );

    drop(batcher);
    tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .expect("the worker should shut down once the last handle is dropped");

    let depths = metrics.depths();
    assert!(
        depths.is_empty(),
        "shutting down should not report a queue depth, got {depths:?}"
    );
    assert_eq!(
        metrics.triggers.load(Ordering::SeqCst),
        0,
        "shutting down should not report a trigger"
    );
    assert_eq!(
        metrics.err_completions.load(Ordering::SeqCst),
        0,
        "shutting down should not report a failed batch"
    );
}

/// Panics in its first `on_batch_complete_ok` call, which runs on the inference thread.
#[derive(Default)]
struct PanicOnFirstCompletion(AtomicBool);

impl BatcherMetrics for PanicOnFirstCompletion {
    fn on_batch_complete_ok(&self, _batch_size: usize, _latency: Duration) {
        if !self.0.swap(true, Ordering::SeqCst) {
            panic!("intentional panic in a metrics callback");
        }
    }
}

// A panic in a metrics callback on the inference thread is caught, so it does not affect inference.
// `on_batch_complete_ok` runs before the batch's results are sent, so the batch whose callback
// panicked must still get its results, and the worker keeps serving.
#[tokio::test(flavor = "multi_thread")]
async fn test_inference_thread_hook_panic_keeps_worker_serving() {
    let batcher = get_batcher(
        factory(EchoPredictor),
        config_builder(1, 10, 1)
            .metrics(Arc::new(PanicOnFirstCompletion::default()))
            .build(),
    )
    .await
    .unwrap();

    let result = batcher.predict(1).await;
    assert_eq!(
        result.unwrap(),
        1,
        "the batch whose completion callback panicked should still be served"
    );
    let snapshot = batcher.worker_status(0).unwrap();
    assert_eq!(
        snapshot.predictor_status,
        PredictorStatus::Alive,
        "a panicking callback should not take the predictor down: {snapshot:?}"
    );
    assert_eq!(
        batcher.predict(2).await.unwrap(),
        2,
        "the worker should keep serving"
    );
}

/// Panics in its first `on_queue_depth` call, which runs on the accumulator task just before a
/// batch is handed off.
#[derive(Default)]
struct PanicOnFirstQueueDepth(AtomicBool);

impl BatcherMetrics for PanicOnFirstQueueDepth {
    fn on_queue_depth(&self, _worker_id: u8, _queue_depth: usize) {
        if !self.0.swap(true, Ordering::SeqCst) {
            panic!("intentional panic in a metrics callback");
        }
    }
}

// A panic in a metrics callback on the accumulator task is caught, so it does not affect batching.
// The first handoff's `on_queue_depth` call panics; that batch and every request behind it must
// still be served, and the worker must stay healthy.
#[tokio::test(flavor = "multi_thread")]
async fn test_accumulator_hook_panic_keeps_worker_serving() {
    let batcher = get_batcher(
        factory(EchoPredictor),
        config_builder(1, 10, 1)
            .queue_size(NonZeroU32::new(8).unwrap())
            .metrics(Arc::new(PanicOnFirstQueueDepth::default()))
            .build(),
    )
    .await
    .unwrap();

    let handles: Vec<_> = (0..5u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { (i, b.predict(i).await) })
        })
        .collect();
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("no request should hang after a callback panicked");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served after a callback panicked: {results:?}"
    );

    let snapshot = batcher.worker_status(0).unwrap();
    assert_eq!(
        (snapshot.worker_status, snapshot.predictor_status),
        (WorkerStatus::Waiting, PredictorStatus::Alive),
        "a panicking callback should not take the worker down: {snapshot:?}"
    );
    assert_eq!(
        batcher.predict(9).await.unwrap(),
        9,
        "the worker should keep serving"
    );
}

/// Counts its `on_request_timeout` calls and panics in every one.
#[derive(Default)]
struct PanicOnRequestTimeout(AtomicU32);

impl BatcherMetrics for PanicOnRequestTimeout {
    fn on_request_timeout(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
        panic!("intentional panic in a metrics callback");
    }
}

// A panic in `on_request_timeout` must not reach the caller: `predict_with_timeout` still returns
// `TimeoutError`. The hook runs on the metrics thread, so the second call also proves the first
// panic was caught there rather than ending the thread.
#[tokio::test(flavor = "multi_thread")]
async fn test_request_timeout_hook_panic_does_not_reach_the_caller() {
    let metrics = Arc::new(PanicOnRequestTimeout::default());
    let batcher = get_batcher(
        factory(EchoPredictor),
        // The batch never fills or times out during the test, so every request times out.
        config_builder(8, 10_000, 1)
            .metrics(metrics.clone())
            .build(),
    )
    .await
    .unwrap();

    for i in 0..2u64 {
        let result = batcher
            .predict_with_timeout(i, Duration::from_millis(50))
            .await;
        assert!(
            matches!(result, Err(BatchinfError::TimeoutError)),
            "the caller should get TimeoutError even though the callback panicked: {result:?}"
        );
    }
    assert_eq!(
        wait_for_metric(|| metrics.0.load(Ordering::SeqCst), 2).await,
        2,
        "the callback should have run, and panicked, once per timed out request"
    );

    let snapshot = batcher.worker_status(0).unwrap();
    assert_eq!(
        snapshot.predictor_status,
        PredictorStatus::Alive,
        "a panicking caller-side callback should not affect the worker: {snapshot:?}"
    );
}

/// Blocks the metrics thread in its first `on_request_timeout` call until `released` is set, so a
/// test can fill the metrics queue. Counts every timeout and worker panic it is told about.
#[derive(Default)]
struct JamOnFirstTimeout {
    /// Set once the first call is blocking, so the metrics thread holds no queued event.
    blocking: AtomicBool,
    released: AtomicBool,
    timeouts: AtomicU32,
    worker_panics: AtomicU32,
}

impl JamOnFirstTimeout {
    /// Waits until the metrics thread is blocked in the first call.
    async fn wait_until_blocking(&self) {
        assert!(
            wait_for_metric(|| self.blocking.load(Ordering::SeqCst), true).await,
            "the first on_request_timeout call should be blocking the metrics thread"
        );
    }
}

impl BatcherMetrics for JamOnFirstTimeout {
    fn on_request_timeout(&self) {
        self.timeouts.fetch_add(1, Ordering::SeqCst);
        if !self.blocking.swap(true, Ordering::SeqCst) {
            // Bounded, so a test that never releases fails instead of hanging.
            let deadline = Instant::now() + Duration::from_secs(5);
            while !self.released.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn on_worker_panic(&self) {
        self.worker_panics.fetch_add(1, Ordering::SeqCst);
    }
}

/// A batcher whose metrics queue holds a single event, reporting to `metrics`.
async fn jammable_batcher<P>(
    factory: Arc<dyn Fn(u8) -> Result<P, TestError> + Send + Sync>,
    batch_size: u32,
    metrics: &Arc<JamOnFirstTimeout>,
) -> Batchinf<P>
where
    P: Predictor<Input = u64, Output = u64, Error = TestError> + 'static,
{
    get_batcher(
        factory,
        // The batch timeout never fires during the test, so a batch goes out only once it is full.
        config_builder(batch_size, 10_000, 1)
            .metrics(metrics.clone())
            .metrics_queue_size(NonZeroUsize::new(1).unwrap())
            .build(),
    )
    .await
    .unwrap()
}

// Request timeouts are never dropped, even when the metrics queue is full: they are counted and
// delivered once the metrics thread catches up. With a queue of one, the first timeout blocks the
// metrics thread, the second takes the only slot, and the last two find the queue full.
#[tokio::test(flavor = "multi_thread")]
async fn test_request_timeouts_are_delivered_when_the_metrics_queue_is_full() {
    let metrics = Arc::new(JamOnFirstTimeout::default());
    let batcher = jammable_batcher(factory(EchoPredictor), 8, &metrics).await;
    let waiter = batcher.shutdown_waiter();

    let time_out = |i: u64| {
        let b = batcher.clone();
        async move {
            let result = b.predict_with_timeout(i, Duration::from_millis(20)).await;
            assert!(
                matches!(result, Err(BatchinfError::TimeoutError)),
                "the batch never fills, so request {i} should time out: {result:?}"
            );
        }
    };
    time_out(0).await;
    metrics.wait_until_blocking().await;
    for i in 1..4 {
        time_out(i).await;
    }
    assert_eq!(
        metrics.timeouts.load(Ordering::SeqCst),
        1,
        "only the first timeout should have reached the hook while the metrics thread is blocked"
    );

    // Once the hook returns, the metrics thread delivers the counted timeouts after that event,
    // while the batcher is still running, not only when it shuts down.
    metrics.released.store(true, Ordering::SeqCst);
    assert_eq!(
        wait_for_metric(|| metrics.timeouts.load(Ordering::SeqCst), 4).await,
        4,
        "the counted timeouts should be delivered while the batcher is running"
    );

    drop(batcher);
    tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .expect("shutdown should complete");

    assert_eq!(
        metrics.timeouts.load(Ordering::SeqCst),
        4,
        "every timeout should reach the hook exactly once, including the two that found the \
         queue full"
    );
}

// A worker panic is never dropped either, even when the metrics queue is full. Two timeouts jam
// the queue as above and leave two cancelled requests in the batch. Two more requests fill the
// batch, it goes out, and the predictor panics while every event the batch raises finds the
// queue full.
#[tokio::test(flavor = "multi_thread")]
async fn test_worker_panic_is_delivered_when_the_metrics_queue_is_full() {
    let metrics = Arc::new(JamOnFirstTimeout::default());
    let batcher = jammable_batcher(
        Arc::new(|_worker_id| {
            Ok::<_, TestError>(MaybePanicPredictor {
                always_panics: true,
            })
        }),
        4,
        &metrics,
    )
    .await;
    let waiter = batcher.shutdown_waiter();

    for i in 0..2u64 {
        let result = batcher
            .predict_with_timeout(i, Duration::from_millis(20))
            .await;
        assert!(
            matches!(result, Err(BatchinfError::TimeoutError)),
            "the batch is not full yet, so request {i} should time out: {result:?}"
        );
        if i == 0 {
            metrics.wait_until_blocking().await;
        }
    }

    // Callers are failed after the panic is reported, so it has been counted once these return.
    let handles: Vec<_> = (10..12u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("the batch that panicked should fail promptly");
    assert!(
        results
            .iter()
            .all(|r| matches!(r, Err(BatchinfError::InternalError))),
        "the batch should fail because its predictor panicked: {results:?}"
    );
    assert_eq!(
        metrics.worker_panics.load(Ordering::SeqCst),
        0,
        "the panic cannot have reached the hook while the metrics thread is blocked"
    );

    // Once the hook returns, the metrics thread delivers the counted panic after that event,
    // while the batcher is still running, not only when it shuts down.
    metrics.released.store(true, Ordering::SeqCst);
    assert_eq!(
        wait_for_metric(|| metrics.worker_panics.load(Ordering::SeqCst), 1).await,
        1,
        "the counted panic should be delivered while the batcher is running"
    );

    drop(batcher);
    tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .expect("shutdown should complete");

    assert_eq!(
        metrics.worker_panics.load(Ordering::SeqCst),
        1,
        "the panic should reach the hook even though it found the metrics queue full"
    );
    assert_eq!(
        metrics.timeouts.load(Ordering::SeqCst),
        2,
        "both timeouts should reach the hook"
    );
}

// The fail-fast behavior with batch size 1, where a batch triggers as soon as its first request
// arrives. Requests waiting behind a panic fail with InternalError, and the worker serves again
// once the rebuild finishes.
#[tokio::test(flavor = "multi_thread")]
async fn test_batch_size_one_requests_queued_at_panic_fail_fast() {
    let q = queue_behind_panic(1, None).await;

    let waiting: Vec<Outcome> = [&q.running, &q.in_job_slot, &q.handing_off, &q.in_channel]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    assert!(
        waiting.iter().all(|o| *o == Outcome::InternalError),
        "every request queued at the panic should fail with InternalError: running {:?}, job slot \
         {:?}, handing off {:?}, request channel {:?}",
        q.running,
        q.in_job_slot,
        q.handing_off,
        q.in_channel
    );
    assert_eq!(
        q.after,
        Outcome::Served,
        "the worker should serve requests again once the rebuild finishes"
    );
}

/// Added to an output to record which worker served it.
const WORKER_TAG: u64 = 1_000_000;

/// Echoes each input plus `worker_id * WORKER_TAG`, counts every request it receives, and sleeps
/// `delay` per batch. With `panic_once`, it instead panics after the sleep on the first batch any
/// predictor sharing the flag sees, and serves later batches without sleeping.
struct TaggedPredictor {
    worker_id: u8,
    received: Arc<AtomicU32>,
    panic_once: Option<Arc<AtomicBool>>,
    delay: Duration,
}

impl Predictor for TaggedPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        self.received.fetch_add(inp.len() as u32, Ordering::SeqCst);
        match &self.panic_once {
            Some(flag) => {
                if !flag.swap(true, Ordering::SeqCst) {
                    std::thread::sleep(self.delay);
                    panic!("intentional panic during inference");
                }
            }
            None => std::thread::sleep(self.delay),
        }
        let tag = u64::from(self.worker_id) * WORKER_TAG;
        Ok(inp.into_iter().map(|x| x + tag).collect())
    }
}

// With several workers, a panic fails only the requests queued on the panicking worker. Every
// request the healthy worker received is served, nothing hangs, and the panicking worker rejoins
// the pool after its rebuild.
//
// Worker 0 sleeps 300ms on its first batch and then panics; its rebuild takes 500ms. Worker 1
// takes 20ms per batch, so it is often busy and the router also queues requests on worker 0.
#[tokio::test(flavor = "multi_thread")]
async fn test_panic_fails_only_the_panicking_workers_requests() {
    let received = [Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0))];
    let factory_received = received.clone();
    let panicked = Arc::new(AtomicBool::new(false));
    let worker_zero_builds = AtomicU32::new(0);
    let batcher = get_batcher(
        Arc::new(move |worker_id: u8| {
            let zero = worker_id == 0;
            if zero && worker_zero_builds.fetch_add(1, Ordering::SeqCst) > 0 {
                std::thread::sleep(Duration::from_millis(500));
            }
            Ok::<_, TestError>(TaggedPredictor {
                worker_id,
                received: Arc::clone(&factory_received[usize::from(worker_id)]),
                panic_once: zero.then(|| Arc::clone(&panicked)),
                delay: Duration::from_millis(if zero { 300 } else { 20 }),
            })
        }),
        config_builder(1, 10, 2)
            .queue_size(NonZeroU32::new(8).unwrap())
            .build(),
    )
    .await
    .unwrap();

    let send = |i: u64| {
        let b = batcher.clone();
        tokio::spawn(async move { (i, b.predict(i).await) })
    };
    // Send requests one at a time until one reaches worker 0, which then starts its 300ms sleep.
    let mut handles = Vec::new();
    for i in 0..50u64 {
        handles.push(send(i));
        tokio::time::sleep(Duration::from_millis(5)).await;
        if received[0].load(Ordering::SeqCst) > 0 {
            break;
        }
    }
    assert!(
        received[0].load(Ordering::SeqCst) > 0,
        "a request should have reached worker 0"
    );
    // While worker 0 sleeps, a burst that queues on both workers.
    handles.extend((100..130u64).map(send));

    let results = tokio::time::timeout(Duration::from_secs(5), join(handles))
        .await
        .expect("no request should hang");
    let mut failed = 0;
    let mut served = [0u32; 2];
    for (i, result) in &results {
        match result {
            Ok(v) if v % WORKER_TAG == *i => served[(v / WORKER_TAG) as usize] += 1,
            Err(BatchinfError::InternalError) => failed += 1,
            other => panic!("request {i} got an unexpected result: {other:?}"),
        }
    }
    assert!(
        failed > 1,
        "requests queued on worker 0 should fail along with the batch that panicked, but only \
         {failed} failed"
    );
    assert_eq!(
        received[1].load(Ordering::SeqCst),
        served[1],
        "every request worker 1 received should have been served"
    );

    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Alive, Duration::from_secs(3))
            .await,
        "worker 0 should finish its rebuild"
    );
    // Idle workers are tried round-robin, so sequential requests alternate between them.
    let mut rejoined = false;
    for i in 200..210u64 {
        let v = batcher.predict(i).await.unwrap();
        if v / WORKER_TAG == 0 {
            rejoined = true;
            break;
        }
    }
    assert!(
        rejoined,
        "worker 0 should serve requests again after its rebuild"
    );
}

/// Records every queue depth and counts triggers and failed completions.
#[derive(Default)]
struct QueueMetrics {
    depths: std::sync::Mutex<Vec<usize>>,
    triggers: AtomicU32,
    err_completions: AtomicU32,
}

impl QueueMetrics {
    fn depths(&self) -> Vec<usize> {
        self.depths.lock().unwrap().clone()
    }
}

impl BatcherMetrics for QueueMetrics {
    fn on_batch_trigger(&self, _batch_size: usize, _trigger: BatchTrigger) {
        self.triggers.fetch_add(1, Ordering::SeqCst);
    }

    fn on_batch_complete_err(&self, _batch_size: usize, _latency: Duration) {
        self.err_completions.fetch_add(1, Ordering::SeqCst);
    }

    fn on_queue_depth(&self, _worker_id: u8, queue_depth: usize) {
        self.depths.lock().unwrap().push(queue_depth);
    }
}

/// Sleeps `delay` on each of its first two batches, and panics on the second. The call count is
/// shared across rebuilds.
struct PanicOnSecondBatch {
    calls: Arc<AtomicU32>,
    delay: Duration,
}

impl Predictor for PanicOnSecondBatch {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call < 2 {
            std::thread::sleep(self.delay);
        }
        if call == 1 {
            panic!("intentional panic during inference");
        }
        Ok(inp)
    }
}

// The queue-depth gauge keeps its last value, so after the request channel is drained by a flush
// it must report 0. Otherwise it shows the pre-flush backlog for the whole rebuild. Flushed
// batches report no trigger and no failed completion.
//
// Timeline (ms), batch size 4: batch A (sent at 0) runs until ~200 and succeeds. Batch B (20) fills
// the job slot, and batch C (40) blocks in `reserve`. Seven requests D (60) pile up in the request
// channel. At ~200 B starts running, C is sent, and the accumulator reports the 7 that built up,
// then takes 4 of them as the next batch and reports the 3 left behind before blocking in
// `reserve` again. At ~400 B panics: B fails, C is failed from the job slot, and the blocked batch
// fails at its handoff along with the 3 in the channel. The rebuild then runs until ~900.
#[tokio::test(flavor = "multi_thread")]
async fn test_queue_depth_is_zero_after_a_flush() {
    let metrics = Arc::new(QueueMetrics::default());
    let calls = Arc::new(AtomicU32::new(0));
    let built_once = AtomicBool::new(false);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            if built_once.swap(true, Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(500));
            }
            Ok::<_, TestError>(PanicOnSecondBatch {
                calls: Arc::clone(&calls),
                delay: Duration::from_millis(200),
            })
        }),
        config_builder(4, 50, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .metrics(metrics.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let gap = Duration::from_millis(20);
    let a = send(0..4);
    tokio::time::sleep(gap).await;
    let b = send(10..14);
    tokio::time::sleep(gap).await;
    let c = send(20..24);
    tokio::time::sleep(gap).await;
    let d = send(30..37);

    let (a, rest) = tokio::time::timeout(Duration::from_secs(2), async {
        let a = join(a).await;
        let mut rest = join(b).await;
        rest.extend(join(c).await);
        rest.extend(join(d).await);
        (a, rest)
    })
    .await
    .expect("every request should complete before the rebuild finishes");
    assert!(
        a.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "batch A ran before the panic and should be served: {a:?}"
    );
    assert!(
        rest.iter()
            .all(|(_, r)| matches!(r, Err(BatchinfError::InternalError))),
        "every request queued behind the panic should fail with InternalError: {rest:?}"
    );

    // The rebuild is still running, so nothing has been reported since the flush. The final 0 is
    // reported on the metrics thread, so wait for it to land.
    wait_for_metric(|| metrics.depths().last().copied(), Some(0)).await;
    wait_for_metric(|| metrics.triggers.load(Ordering::SeqCst), 3).await;
    let depths = metrics.depths();
    assert!(
        depths.contains(&3),
        "the backlog left behind the blocked batch should have been reported: {depths:?}"
    );
    assert_eq!(
        depths.last(),
        Some(&0),
        "the queue depth should be reported as 0 after the flush: {depths:?}"
    );
    assert_eq!(
        metrics.triggers.load(Ordering::SeqCst),
        3,
        "batches A, B and C were handed to the inference thread; the flushed batch was not"
    );
    assert_eq!(
        metrics.err_completions.load(Ordering::SeqCst),
        0,
        "no batch completed with an error"
    );
}

// When a predictor panics and then cannot be rebuilt, every request waiting on that worker fails
// promptly, including those in a batch that is still filling, the queue depth ends at 0, and the
// worker ends Crashed with a Dead predictor.
//
// Timeline (ms), batch size 4, batch timeout 10s: batch A (sent at 0) runs until ~200 and succeeds.
// Batch B (20) fills the job slot, and batch C (40) blocks in `reserve`. Two requests D (60) wait in
// the request channel. At ~200 B starts running and C is sent, so the accumulator reports the
// backlog of 2, then takes both D requests into a batch that is far from full. At ~400 B panics,
// and every rebuild attempt fails, so the inference thread exits.
#[tokio::test(flavor = "multi_thread")]
async fn test_failed_rebuild_fails_waiting_requests_and_crashes_worker() {
    let metrics = Arc::new(QueueMetrics::default());
    let calls = Arc::new(AtomicU32::new(0));
    let built_once = AtomicBool::new(false);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            if built_once.swap(true, Ordering::SeqCst) {
                return Err(TestError);
            }
            Ok(PanicOnSecondBatch {
                calls: Arc::clone(&calls),
                delay: Duration::from_millis(200),
            })
        }),
        config_builder(4, 10_000, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .metrics(metrics.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let gap = Duration::from_millis(20);
    let a = send(0..4);
    tokio::time::sleep(gap).await;
    let b = send(10..14);
    tokio::time::sleep(gap).await;
    let c = send(20..24);
    tokio::time::sleep(gap).await;
    let d = send(30..32);

    // Well within the 10s batch timeout, so D must fail because of the panic, not time out.
    let (a, rest) = tokio::time::timeout(Duration::from_secs(2), async {
        let a = join(a).await;
        let mut rest = join(b).await;
        rest.extend(join(c).await);
        rest.extend(join(d).await);
        (a, rest)
    })
    .await
    .expect("requests waiting on a predictor that panicked should fail promptly");
    assert!(
        a.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "batch A completed before the panic and should be served: {a:?}"
    );
    assert!(
        rest.iter()
            .all(|(_, r)| matches!(r, Err(BatchinfError::InternalError))),
        "every request after batch A should fail with InternalError: {rest:?}"
    );

    // The final 0 is reported on the metrics thread, so wait for it to land.
    wait_for_metric(|| metrics.depths().last().copied(), Some(0)).await;
    let depths = metrics.depths();
    assert!(
        depths.contains(&2),
        "the backlog of 2 should have been reported before the panic: {depths:?}"
    );
    assert_eq!(
        depths.last(),
        Some(&0),
        "the queue depth should be reported as 0 once the worker stops: {depths:?}"
    );

    let deadline = Instant::now() + Duration::from_secs(2);
    let snapshot = loop {
        let snapshot = batcher.worker_status(0).unwrap();
        if snapshot.worker_status == WorkerStatus::Crashed || Instant::now() >= deadline {
            break snapshot;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert_eq!(
        (snapshot.worker_status, snapshot.predictor_status),
        (WorkerStatus::Crashed, PredictorStatus::Dead),
        "the worker should be Crashed with a Dead predictor: {snapshot:?}"
    );
    assert!(
        matches!(
            batcher.try_predict(99).await,
            Err(BatchinfError::NoAvailableWorkersError)
        ),
        "no request should be routed to the dead worker"
    );
}

// A worker whose predictor died exits its inference thread early. The shutdown waiter must still
// wait for every handle to be dropped and for the healthy worker, and resolve once they are gone.
#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_waiter_after_a_worker_died() {
    let worker_zero_builds = Arc::new(AtomicU32::new(0));
    let batcher = get_batcher(
        Arc::new(move |worker_id: u8| {
            if worker_id == 0 && worker_zero_builds.fetch_add(1, Ordering::SeqCst) > 0 {
                return Err(TestError);
            }
            Ok::<_, TestError>(MaybePanicPredictor {
                always_panics: worker_id == 0,
            })
        }),
        config(1, 10, 2),
    )
    .await
    .unwrap();
    let waiter = batcher.shutdown_waiter();

    // Round-robin routing sends one of the first few requests to worker 0, which kills it.
    for i in 0..10u64 {
        let _ = batcher.predict(i).await;
        if batcher.worker_status(0).unwrap().predictor_status != PredictorStatus::Alive {
            break;
        }
    }
    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Dead, Duration::from_secs(2)).await,
        "worker 0 should be marked Dead after its rebuild fails"
    );

    assert!(
        tokio::time::timeout(Duration::from_millis(100), waiter.clone().wait())
            .await
            .is_err(),
        "shutdown must not complete while a handle is alive, even with a dead worker"
    );
    assert_eq!(
        batcher.predict(42).await.unwrap(),
        42,
        "the healthy worker still serves"
    );

    drop(batcher);
    tokio::time::timeout(Duration::from_secs(2), waiter.clone().wait())
        .await
        .expect("shutdown should complete once the last handle is dropped");
    assert!(waiter.is_shutdown());
}

// `InferenceError` keeps the predictor's error out of its own message and exposes it as the
// source, so error reporters that print the chain show it once.
#[test]
fn test_inference_error_exposes_predictor_error_as_source() {
    use std::error::Error;

    let err: BatchinfError<TestError> = BatchinfError::InferenceError(Arc::new(TestError));
    assert_eq!(err.to_string(), "Unable to perform inference");
    let source = err
        .source()
        .expect("the predictor's error should be the source");
    assert_eq!(source.to_string(), "test error");
}

// A worker whose predictor dies is reported Crashed once its inference thread is gone, even when
// its accumulator is idle at that moment. The router sends no requests to a Dead predictor, so an
// idle accumulator has to notice the thread exiting on its own rather than wait for a request.
//
// The predictor panics on its only batch and every rebuild attempt fails, so the inference thread
// marks it Dead and exits while the accumulator waits for the first request of its next batch.
#[tokio::test(flavor = "multi_thread")]
async fn test_idle_worker_is_crashed_when_its_predictor_dies() {
    let built_once = AtomicBool::new(false);
    let batcher = get_batcher(
        Arc::new(move |_worker_id| {
            if built_once.swap(true, Ordering::SeqCst) {
                return Err(TestError);
            }
            Ok(MaybePanicPredictor {
                always_panics: true,
            })
        }),
        config(1, 10, 1),
    )
    .await
    .unwrap();

    let result = batcher.predict(1).await;
    assert!(
        matches!(result, Err(BatchinfError::InternalError)),
        "the batch that panicked should fail with InternalError: {result:?}"
    );
    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Dead, Duration::from_secs(2)).await,
        "the predictor should be marked Dead after its rebuilds fail"
    );

    let deadline = Instant::now() + Duration::from_secs(1);
    let snapshot = loop {
        let snapshot = batcher.worker_status(0).unwrap();
        if snapshot.worker_status == WorkerStatus::Crashed || Instant::now() >= deadline {
            break snapshot;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert_eq!(
        snapshot.worker_status,
        WorkerStatus::Crashed,
        "an idle worker whose inference thread is gone should be reported Crashed: {snapshot:?}"
    );
    assert!(
        matches!(
            batcher.try_predict(2).await,
            Err(BatchinfError::NoAvailableWorkersError)
        ),
        "no request should be routed to the dead worker"
    );
}

// A request waiting in a batch that is still filling fails as soon as the predictor panics, not
// when the batch would have run. The batch timeout never fires here, and the batch never fills,
// so without being woken by the panic the request would wait for good.
//
// Timeline (ms), batch size 8: batch A (8 requests, sent at 0) fills and runs, and predict_batch
// panics at ~200. Request R (sent at 20) waits alone in the next batch. The rebuild takes 500ms, so
// it finishes at ~700.
#[tokio::test(flavor = "multi_thread")]
async fn test_filling_batch_fails_when_predictor_panics() {
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(500), Duration::from_millis(200)),
        // A batch timeout that never fires: batches only run once full.
        config_builder(8, u64::MAX, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .build(),
    )
    .await
    .unwrap();

    let batch_a: Vec<_> = (0..8u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict(i).await })
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let b = batcher.clone();
    let sent = Instant::now();
    let request_r = tokio::spawn(async move { b.predict(100).await });

    let result = tokio::time::timeout(Duration::from_secs(2), request_r)
        .await
        .expect("a request in a filling batch should not wait once the predictor panics")
        .unwrap();
    let waited = sent.elapsed();
    assert!(
        matches!(result, Err(BatchinfError::InternalError)),
        "a request in a filling batch should fail with InternalError: {result:?}"
    );
    // The panic comes ~180ms after R is sent. Failing at the end of the rebuild would take ~680ms.
    assert!(
        waited < Duration::from_millis(450),
        "the request should fail when the predictor panics, not after the rebuild: took {waited:?}"
    );
    assert!(
        join(batch_a)
            .await
            .iter()
            .all(|r| matches!(r, Err(BatchinfError::InternalError))),
        "the batch that panicked should fail with InternalError"
    );

    // Once the rebuild finishes, a full batch runs on the rebuilt predictor.
    let after: Vec<_> = (200..208u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { (i, b.predict(i).await) })
        })
        .collect();
    let after = tokio::time::timeout(Duration::from_secs(3), join(after))
        .await
        .expect("a full batch should run once the rebuild finishes");
    assert!(
        after.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "the worker should serve a full batch after the rebuild: {after:?}"
    );
}

/// Records the size and trigger of every batch trigger.
#[derive(Default)]
struct TriggerLog(std::sync::Mutex<Vec<(usize, BatchTrigger)>>);

impl BatcherMetrics for TriggerLog {
    fn on_batch_trigger(&self, batch_size: usize, trigger: BatchTrigger) {
        self.0.lock().unwrap().push((batch_size, trigger));
    }
}

// The wake-up a predictor panic sends the accumulator is only for batches that cannot run. When
// the panic happens while the accumulator is busy handing off a batch, the wake-up waits for its
// next batch. By then the rebuild may have finished, and the first batch after it must still fill
// or time out as usual, not run straight away with a single request.
//
// Timeline (ms), batch size 4, batch timeout 300: batch A (sent at 0) runs until it panics at ~200.
// Batch B (20) fills the job slot, and batch C (40) blocks in `reserve`, so the accumulator is busy
// when the panic happens. The rebuild runs until ~400. Request R is sent once the predictor is
// Alive again, and its batch should wait the full 300ms timeout.
#[tokio::test(flavor = "multi_thread")]
async fn test_first_batch_after_rebuild_waits_for_its_timeout() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(200), Duration::from_millis(200)),
        config_builder(4, 300, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { b.predict(i).await })
            })
            .collect()
    };
    let gap = Duration::from_millis(20);
    let mut queued = send(0..4);
    tokio::time::sleep(gap).await;
    queued.extend(send(10..14));
    tokio::time::sleep(gap).await;
    queued.extend(send(20..24));
    let results = tokio::time::timeout(Duration::from_secs(2), join(queued))
        .await
        .expect("every request queued at the panic should complete");
    assert!(
        results
            .iter()
            .all(|r| matches!(r, Err(BatchinfError::InternalError))),
        "every request queued at the panic should fail with InternalError: {results:?}"
    );

    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Alive, Duration::from_secs(2))
            .await,
        "the predictor should finish its rebuild"
    );
    let before = triggers.0.lock().unwrap().len();

    let sent = Instant::now();
    let result = batcher.predict(100).await;
    let waited = sent.elapsed();
    assert_eq!(result.unwrap(), 100, "the rebuilt predictor should serve");
    assert!(
        waited >= Duration::from_millis(250),
        "a lone request after the rebuild should wait for its batch timeout, but its batch ran \
         after {waited:?}"
    );

    // The trigger is reported on the metrics thread, so wait for it to land.
    wait_for_metric(|| triggers.0.lock().unwrap().len(), before + 1).await;
    let log = triggers.0.lock().unwrap();
    let after_rebuild = &log[before..];
    assert!(
        matches!(after_rebuild, [(1, BatchTrigger::Timeout)]),
        "the first batch after the rebuild should report one Timeout trigger of size 1, got \
         {after_rebuild:?}"
    );
}

/// Echoes its input after sleeping `delay` per batch.
#[derive(Clone)]
struct DelayedEchoPredictor {
    delay: Duration,
}

impl Predictor for DelayedEchoPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        std::thread::sleep(self.delay);
        Ok(inp)
    }
}

// A batch that reaches a preferred size while the predictor is idle goes out straight away,
// without waiting to fill up or for its timeout, and reports a `PreferredSize` trigger.
#[tokio::test(flavor = "multi_thread")]
async fn test_batch_at_a_preferred_size_is_sent_when_the_predictor_is_idle() {
    let metrics = TestMetrics::new();
    // The batch never fills (16) or times out (10s) during the test.
    let batcher = get_batcher(
        factory(EchoPredictor),
        config_builder(16, 10_000, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .preferred_batch_sizes(preferred(&[4]))
            .metrics(metrics.clone())
            .build(),
    )
    .await
    .unwrap();

    let handles: Vec<_> = (0..4u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { (i, b.predict(i).await) })
        })
        .collect();
    let results = tokio::time::timeout(Duration::from_secs(1), join(handles))
        .await
        .expect("a batch at a preferred size should not wait for its 10s timeout");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    assert_eq!(
        wait_for_metric(|| metrics.preferred_triggers(), 1).await,
        1,
        "one preferred-size batch"
    );
    assert_eq!(metrics.last_trigger_size(), 4);
    assert_eq!(metrics.capacity_triggers(), 0);
    assert_eq!(metrics.timeout_triggers(), 0);
}

// When the predictor goes idle while a batch is filling, the batch is split at the largest
// preferred size it can fill, and the requests left over go out in a later batch.
//
// Timeline (ms), preferred sizes [4, 8], batch size 16, batch timeout 500, 200 per batch: batch A
// (4 requests, sent at 0) reaches size 4 while the predictor is idle and goes out straight away.
// Ten requests (sent at 20) wait while A runs: they pass sizes 4 and 8, but the predictor is busy.
// At ~200 the predictor goes idle, and the batch of 10 is split at 8. The 2 left over are below
// every preferred size, so they go out when their timeout fires, at ~520.
#[tokio::test(flavor = "multi_thread")]
async fn test_batch_is_split_at_a_preferred_size_when_the_predictor_goes_idle() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = get_batcher(
        factory(DelayedEchoPredictor {
            delay: Duration::from_millis(200),
        }),
        config_builder(16, 500, 1)
            .queue_size(NonZeroU32::new(32).unwrap())
            .preferred_batch_sizes(preferred(&[4, 8]))
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let mut handles = send(0..4);
    tokio::time::sleep(Duration::from_millis(20)).await;
    handles.extend(send(100..110));

    let results = tokio::time::timeout(Duration::from_secs(3), join(handles))
        .await
        .expect("every request should be served");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    // Triggers are reported on the metrics thread, so wait for all three to land.
    wait_for_metric(|| triggers.0.lock().unwrap().len(), 3).await;
    let log = triggers.0.lock().unwrap();
    assert!(
        matches!(
            log.as_slice(),
            [
                (4, BatchTrigger::PreferredSize),
                (8, BatchTrigger::PreferredSize),
                (2, BatchTrigger::Timeout),
            ]
        ),
        "expected a batch of 4, then the waiting batch split at 8, then the 2 left over: {log:?}"
    );
}

/// Records the size, trigger and time of every batch trigger.
#[derive(Default)]
struct TimedTriggerLog(std::sync::Mutex<Vec<(usize, BatchTrigger, Instant)>>);

impl BatcherMetrics for TimedTriggerLog {
    fn on_batch_trigger(&self, batch_size: usize, trigger: BatchTrigger) {
        self.0
            .lock()
            .unwrap()
            .push((batch_size, trigger, Instant::now()));
    }
}

// The requests left over after a split get their own deadline: `batch_timeout` after the oldest of
// them arrived, not the deadline of the batch they were split from.
//
// Timeline (ms), preferred size 4, batch size 16, batch timeout 500, 300 per batch: batch X (4,
// sent at 0) goes out while the predictor is idle, which then stays busy until ~300. Batch Y
// starts at 10, so its deadline is ~510, and reaches 4 at 20 while the predictor is busy. Two more
// requests arrive at 250. At ~300 the predictor goes idle and Y is split at 4, leaving the two from
// 250, which are below every preferred size and so wait for their timeout. That timeout should
// fire at ~750, not at Y's ~510.
#[tokio::test(flavor = "multi_thread")]
async fn test_leftovers_after_a_split_get_their_own_deadline() {
    let triggers = Arc::new(TimedTriggerLog::default());
    let timeout = Duration::from_millis(500);
    let batcher = get_batcher(
        factory(DelayedEchoPredictor {
            delay: Duration::from_millis(300),
        }),
        config_builder(16, timeout.as_millis() as u64, 1)
            .queue_size(NonZeroU32::new(32).unwrap())
            .preferred_batch_sizes(preferred(&[4]))
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let mut handles = send(0..4);
    tokio::time::sleep(Duration::from_millis(10)).await;
    handles.extend(send(100..101));
    tokio::time::sleep(Duration::from_millis(10)).await;
    handles.extend(send(101..104));
    tokio::time::sleep(Duration::from_millis(230)).await;
    let leftovers_sent = Instant::now();
    handles.extend(send(200..202));

    let results = tokio::time::timeout(Duration::from_secs(3), join(handles))
        .await
        .expect("every request should be served");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    // Triggers are reported on the metrics thread, so wait for all three to land. Each entry's
    // `Instant` is taken in the hook, a little after the trigger itself. That delay can only
    // lengthen `waited`, so it cannot fail the lower-bound check below.
    wait_for_metric(|| triggers.0.lock().unwrap().len(), 3).await;
    let log = triggers.0.lock().unwrap();
    let summary: Vec<_> = log
        .iter()
        .map(|(size, trigger, _)| (*size, *trigger))
        .collect();
    let [
        (4, BatchTrigger::PreferredSize, _),
        (4, BatchTrigger::PreferredSize, _),
        (2, BatchTrigger::Timeout, leftover_trigger),
    ] = log.as_slice()
    else {
        panic!("expected batch X, batch Y split at 4, then the 2 left over: {summary:?}");
    };

    let waited = leftover_trigger.duration_since(leftovers_sent);
    assert!(
        waited >= timeout - Duration::from_millis(50),
        "the leftovers' timeout should run from their own arrival, but it fired {waited:?} after \
         they arrived, with a batch timeout of {timeout:?}"
    );
    assert!(
        waited <= timeout + Duration::from_millis(150),
        "the leftovers should not wait much longer than the batch timeout: waited {waited:?}"
    );
}

// A burst does not produce a run of small batches. Once a batch is handed to an idle predictor,
// the predictor counts as busy straight away, so requests arriving in the same burst keep
// accumulating until it is idle again, rather than going out at the smallest preferred size.
//
// Preferred sizes [4, 8], batch size 16, batch timeout 10s, 200ms per batch: 12 requests arrive at
// once. The first 4 go out while the predictor is idle; the other 8 must form one batch of 8.
#[tokio::test(flavor = "multi_thread")]
async fn test_burst_forms_the_largest_preferred_batch() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = get_batcher(
        factory(DelayedEchoPredictor {
            delay: Duration::from_millis(200),
        }),
        config_builder(16, 10_000, 1)
            .queue_size(NonZeroU32::new(32).unwrap())
            .preferred_batch_sizes(preferred(&[4, 8]))
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();

    let handles: Vec<_> = (0..12u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { (i, b.predict(i).await) })
        })
        .collect();
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("every request should be served without waiting for the 10s timeout");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    // Triggers are reported on the metrics thread, so wait for both to land.
    wait_for_metric(|| triggers.0.lock().unwrap().len(), 2).await;
    let log = triggers.0.lock().unwrap();
    assert!(
        matches!(
            log.as_slice(),
            [
                (4, BatchTrigger::PreferredSize),
                (8, BatchTrigger::PreferredSize),
            ]
        ),
        "the burst should go out as a batch of 4, then one batch of 8: {log:?}"
    );
}

/// Echoes its input and records `(worker_id, batch size)` for every batch it runs.
struct WorkerBatchRecorder {
    worker_id: u8,
    batches: Arc<std::sync::Mutex<Vec<(u8, usize)>>>,
}

impl Predictor for WorkerBatchRecorder {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        self.batches
            .lock()
            .unwrap()
            .push((self.worker_id, inp.len()));
        Ok(inp)
    }
}

// Each worker in a pool tracks its own predictor's idle state, so each sends its own batch as soon
// as it reaches a preferred size.
//
// Preferred size 4, batch size 16, batch timeout 10s, 2 workers: 8 requests are sent one at a time.
// While both workers are waiting, the router alternates between them, so each gets 4 and sends
// them as soon as its batch reaches 4.
#[tokio::test(flavor = "multi_thread")]
async fn test_each_worker_in_a_pool_sends_its_own_preferred_batch() {
    let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
    let factory_batches = Arc::clone(&batches);
    let batcher = get_batcher(
        Arc::new(move |worker_id: u8| {
            Ok::<_, TestError>(WorkerBatchRecorder {
                worker_id,
                batches: Arc::clone(&factory_batches),
            })
        }),
        config_builder(16, 10_000, 2)
            .queue_size(NonZeroU32::new(16).unwrap())
            .preferred_batch_sizes(preferred(&[4]))
            .build(),
    )
    .await
    .unwrap();

    let mut handles = Vec::new();
    for i in 0..8u64 {
        let b = batcher.clone();
        handles.push(tokio::spawn(async move { (i, b.predict(i).await) }));
        // One at a time, so the router sees both workers waiting for each request.
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("every request should be served without waiting for the 10s timeout");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    let mut batches = batches.lock().unwrap().clone();
    batches.sort_unstable();
    assert_eq!(
        batches,
        vec![(0, 4), (1, 4)],
        "each worker should run one batch of the preferred size"
    );
}

// A rebuilt predictor counts as idle, so the first batch to reach a preferred size after a
// rebuild goes out straight away instead of waiting for its timeout.
//
// Preferred size 4, batch size 16, batch timeout 10s: the first batch panics and the rebuild takes
// 200ms. Once the predictor is Alive again, 4 more requests are sent.
#[tokio::test(flavor = "multi_thread")]
async fn test_preferred_batch_is_sent_straight_after_a_rebuild() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = get_batcher(
        slow_rebuild_factory(Duration::from_millis(200), Duration::from_millis(50)),
        config_builder(16, 10_000, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .preferred_batch_sizes(preferred(&[4]))
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let panicked = tokio::time::timeout(Duration::from_secs(2), join(send(0..4)))
        .await
        .expect("the batch that panicked should fail promptly");
    assert!(
        panicked
            .iter()
            .all(|(_, r)| matches!(r, Err(BatchinfError::InternalError))),
        "the batch that panicked should fail with InternalError: {panicked:?}"
    );
    assert!(
        wait_for_predictor_status(&batcher, 0, PredictorStatus::Alive, Duration::from_secs(2))
            .await,
        "the predictor should finish its rebuild"
    );

    let before = triggers.0.lock().unwrap().len();
    let served = tokio::time::timeout(Duration::from_secs(1), join(send(10..14)))
        .await
        .expect("a preferred batch after a rebuild should not wait for its 10s timeout");
    assert!(
        served.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "the rebuilt predictor should serve the batch: {served:?}"
    );

    // The trigger is reported on the metrics thread, so wait for it to land.
    wait_for_metric(|| triggers.0.lock().unwrap().len(), before + 1).await;
    let log = triggers.0.lock().unwrap();
    assert!(
        matches!(log.last(), Some((4, BatchTrigger::PreferredSize))),
        "the batch after the rebuild should go out at the preferred size: {log:?}"
    );
}

// A batch whose requests were all cancelled before inference leaves the predictor idle, so a later
// batch at a preferred size still goes out straight away.
//
// Preferred size 4, batch size 16, batch timeout 10s, 300ms per batch: batch A (4, sent at 0) goes out
// while the predictor is idle and keeps it busy until ~300. Four requests with a 50ms timeout (sent
// at 10) reach size 4 while it is busy, then time out. At ~300 that batch goes out with every
// request cancelled, so the inference thread drops it without running inference. Four more
// requests (sent at 400) must then go out straight away.
#[tokio::test(flavor = "multi_thread")]
async fn test_cancelled_batch_does_not_block_later_preferred_batches() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = get_batcher(
        factory(DelayedEchoPredictor {
            delay: Duration::from_millis(300),
        }),
        config_builder(16, 10_000, 1)
            .queue_size(NonZeroU32::new(16).unwrap())
            .preferred_batch_sizes(preferred(&[4]))
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let batch_a = send(0..4);
    tokio::time::sleep(Duration::from_millis(10)).await;
    let cancelled: Vec<_> = (100..104u64)
        .map(|i| {
            let b = batcher.clone();
            tokio::spawn(async move { b.predict_with_timeout(i, Duration::from_millis(50)).await })
        })
        .collect();
    assert!(
        join(cancelled)
            .await
            .iter()
            .all(|r| matches!(r, Err(BatchinfError::TimeoutError))),
        "the requests with a 50ms timeout should time out while the predictor is busy"
    );
    assert!(
        join(batch_a)
            .await
            .iter()
            .all(|(i, r)| matches!(r, Ok(v) if v == i))
    );

    // By now batch A has finished and the cancelled batch has been dropped.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let before = triggers.0.lock().unwrap().len();
    let later = tokio::time::timeout(Duration::from_secs(1), join(send(200..204)))
        .await
        .expect("a preferred batch after a cancelled batch should not wait for its 10s timeout");
    assert!(
        later.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "the later batch should be served: {later:?}"
    );

    // The trigger is reported on the metrics thread, so wait for it to land.
    wait_for_metric(|| triggers.0.lock().unwrap().len(), before + 1).await;
    let log = triggers.0.lock().unwrap();
    assert!(
        matches!(log.last(), Some((4, BatchTrigger::PreferredSize))),
        "the later batch should go out at the preferred size: {log:?}"
    );
}

/// Records every queue duration, with when it was reported relative to `start`.
struct QueueDurationLog {
    start: Instant,
    /// `(reported_at, queued_time)`
    entries: std::sync::Mutex<Vec<(Duration, Duration)>>,
}

impl QueueDurationLog {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            start: Instant::now(),
            entries: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn entries(&self) -> Vec<(Duration, Duration)> {
        self.entries.lock().unwrap().clone()
    }

    /// Durations are reported on a task spawned at each handoff, so wait for `count` of them.
    async fn wait_for(&self, count: usize) -> Vec<(Duration, Duration)> {
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.entries.lock().unwrap().len() < count && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        self.entries()
    }
}

impl BatcherMetrics for QueueDurationLog {
    fn on_request_queue_duration(&self, queued_time: Duration) {
        self.entries
            .lock()
            .unwrap()
            .push((self.start.elapsed(), queued_time));
    }
}

// Every request that is handed to the inference thread reports one queue duration, when its own
// batch is handed off, including the requests left over after a preferred-size split.
//
// Same timeline as `test_batch_is_split_at_a_preferred_size_when_the_predictor_goes_idle`:
// preferred sizes [4, 8], batch size 16, batch timeout 500ms, 200ms per batch. Batch A (4, sent at
// 0) goes out straight away. Ten requests (sent at 20) are split at 8 when the predictor goes idle
// at ~200, and the 2 left over go out when their timeout fires at ~520.
#[tokio::test(flavor = "multi_thread")]
async fn test_each_request_reports_its_queue_duration_once_at_its_own_handoff() {
    let durations = QueueDurationLog::new();
    let batcher = get_batcher(
        factory(DelayedEchoPredictor {
            delay: Duration::from_millis(200),
        }),
        config_builder(16, 500, 1)
            .queue_size(NonZeroU32::new(32).unwrap())
            .preferred_batch_sizes(preferred(&[4, 8]))
            .metrics(durations.clone())
            .build(),
    )
    .await
    .unwrap();

    let send = |inputs: std::ops::Range<u64>| -> Vec<_> {
        inputs
            .map(|i| {
                let b = batcher.clone();
                tokio::spawn(async move { (i, b.predict(i).await) })
            })
            .collect()
    };
    let mut handles = send(0..4);
    tokio::time::sleep(Duration::from_millis(20)).await;
    handles.extend(send(100..110));
    let results = tokio::time::timeout(Duration::from_secs(3), join(handles))
        .await
        .expect("every request should be served");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    let entries = durations.wait_for(14).await;
    assert_eq!(
        entries.len(),
        14,
        "each of the 14 requests should report exactly one queue duration: {entries:?}"
    );

    // The 2 left over are handed off at ~520, long after the split at ~200, so their durations
    // must be reported then, and cover about a batch timeout of waiting.
    let late: Vec<_> = entries
        .iter()
        .filter(|(reported_at, _)| *reported_at >= Duration::from_millis(400))
        .collect();
    assert_eq!(
        late.len(),
        2,
        "exactly the 2 requests left over after the split should be reported at their own \
         handoff: {entries:?}"
    );
    assert!(
        late.iter()
            .all(|(_, queued)| *queued >= Duration::from_millis(450)),
        "the requests left over should report about a batch timeout of waiting: {late:?}"
    );
}

// A queue duration covers the whole wait from when the request was submitted to when its batch is
// handed off. It is reported for requests whose caller has already given up too, since those
// show how long the request would have waited.
//
// Batch size 8, batch timeout 300ms: two requests are sent, one of them with a 50ms timeout. The
// batch never fills, so it goes out when its timeout fires, ~300ms after the requests arrived.
#[tokio::test(flavor = "multi_thread")]
async fn test_queue_duration_covers_the_wait_including_cancelled_requests() {
    let durations = QueueDurationLog::new();
    let batcher = get_batcher(
        factory(EchoPredictor),
        config_builder(8, 300, 1).metrics(durations.clone()).build(),
    )
    .await
    .unwrap();

    let b = batcher.clone();
    let waiting = tokio::spawn(async move { b.predict(1).await });
    let gave_up = batcher
        .predict_with_timeout(2, Duration::from_millis(50))
        .await;
    assert!(
        matches!(gave_up, Err(BatchinfError::TimeoutError)),
        "the request with a 50ms timeout should give up: {gave_up:?}"
    );
    assert_eq!(waiting.await.unwrap().unwrap(), 1);

    let entries = durations.wait_for(2).await;
    assert_eq!(
        entries.len(),
        2,
        "both requests should report a queue duration, including the one that gave up: \
         {entries:?}"
    );
    assert!(
        entries
            .iter()
            .all(|(_, queued)| *queued >= Duration::from_millis(280)
                && *queued <= Duration::from_millis(500)),
        "each request should report about the batch timeout of waiting: {entries:?}"
    );
}

/// Echoes its input, and uses each input's value as its weight.
#[derive(Clone)]
struct WeightedEchoPredictor;

impl Predictor for WeightedEchoPredictor {
    type Input = u64;
    type Output = u64;
    type Error = TestError;

    fn predict_batch(&mut self, inp: Vec<u64>) -> Result<Vec<u64>, TestError> {
        Ok(inp)
    }

    fn input_weight(inp: &u64) -> u64 {
        *inp
    }
}

/// A single-worker batcher with a weight limit, reporting its batch triggers to `triggers`.
async fn weighted_batcher(
    batch_size: u32,
    timeout_ms: u64,
    max_batch_weight: u64,
    triggers: &Arc<TriggerLog>,
) -> Batchinf<WeightedEchoPredictor> {
    get_batcher(
        factory(WeightedEchoPredictor),
        config_builder(batch_size, timeout_ms, 1)
            .max_batch_weight(NonZeroU64::new(max_batch_weight).unwrap())
            .metrics(triggers.clone())
            .build(),
    )
    .await
    .unwrap()
}

/// Sends each weight as a request, 5ms apart so they reach the worker in order, and returns the
/// handles in the same order.
async fn send_weights(
    batcher: &Batchinf<WeightedEchoPredictor>,
    weights: &[u64],
) -> Vec<tokio::task::JoinHandle<(u64, Result<u64, BatchinfError<TestError>>)>> {
    let mut handles = Vec::with_capacity(weights.len());
    for &weight in weights {
        let b = batcher.clone();
        handles.push(tokio::spawn(
            async move { (weight, b.predict(weight).await) },
        ));
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    handles
}

/// Waits for `count` batch triggers to be reported, then returns them.
async fn wait_for_triggers(triggers: &TriggerLog, count: usize) -> Vec<(usize, BatchTrigger)> {
    wait_for_metric(|| triggers.0.lock().unwrap().len(), count).await;
    triggers.0.lock().unwrap().clone()
}

// The weight limit is checked before capacity. With weights 3, 3, 3 and 5 against a limit of 10,
// the fourth request fills the batch to `batch_size` but takes the total to 14. It is held back,
// the first three go out on their own, and the held-back request goes out later by timeout.
#[tokio::test(flavor = "multi_thread")]
async fn test_request_over_the_weight_limit_is_held_back_even_at_capacity() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = weighted_batcher(4, 300, 10, &triggers).await;

    let handles = send_weights(&batcher, &[3, 3, 3, 5]).await;
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("every request should be served");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "every request should be served: {results:?}"
    );

    let log = wait_for_triggers(&triggers, 2).await;
    assert!(
        matches!(
            log.as_slice(),
            [(3, BatchTrigger::MaxWeight), (1, BatchTrigger::Timeout)]
        ),
        "the three that fit should go out by weight, then the held-back one by timeout: {log:?}"
    );
}

// A request held back by the weight limit starts the next batch, so its batch timeout counts
// from its own arrival, not from the start of the batch it was held back from. Here it arrives
// 150ms into a 300ms batch, so it waits about 300ms more; counting from the old batch's start
// would send it after about 150ms.
#[tokio::test(flavor = "multi_thread")]
async fn test_held_back_request_waits_its_own_batch_timeout() {
    let triggers = Arc::new(TriggerLog::default());
    let timeout = Duration::from_millis(300);
    let batcher = weighted_batcher(8, timeout.as_millis() as u64, 10, &triggers).await;

    let first = send_weights(&batcher, &[3, 3, 3]).await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    let sent = Instant::now();
    let held_back = send_weights(&batcher, &[5]).await;

    let first = join(first).await;
    assert!(
        first.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "the requests that fit should be served: {first:?}"
    );
    let held_back = tokio::time::timeout(Duration::from_secs(2), join(held_back))
        .await
        .expect("the held-back request should be served");
    let waited = sent.elapsed();
    assert!(
        matches!(held_back.as_slice(), [(5, Ok(5))]),
        "the held-back request should be served: {held_back:?}"
    );
    assert!(
        waited >= timeout - Duration::from_millis(50),
        "the held-back request should wait its own {timeout:?} batch timeout, but was served \
         after {waited:?}"
    );

    let log = wait_for_triggers(&triggers, 2).await;
    assert!(
        matches!(
            log.as_slice(),
            [(3, BatchTrigger::MaxWeight), (1, BatchTrigger::Timeout)]
        ),
        "{log:?}"
    );
}

// With two requests, a weight spill sends only the first. A request heavier than the limit on its
// own is not rejected: it goes out alone. Here 12 is over the limit of 10 by itself, and the
// second request is held back rather than sent with it.
#[tokio::test(flavor = "multi_thread")]
async fn test_weight_spill_of_two_requests_sends_only_the_first() {
    let triggers = Arc::new(TriggerLog::default());
    let batcher = weighted_batcher(8, 300, 10, &triggers).await;

    let handles = send_weights(&batcher, &[12, 5]).await;
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("every request should be served");
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "both requests should be served, the heavy one included: {results:?}"
    );

    let log = wait_for_triggers(&triggers, 2).await;
    assert!(
        matches!(
            log.as_slice(),
            [(1, BatchTrigger::MaxWeight), (1, BatchTrigger::Timeout)]
        ),
        "the heavy request should go out alone, and the second one by timeout: {log:?}"
    );
}

// Reaching the weight limit exactly does not send the batch: only going over it does. Weights 4
// and 6 total exactly 10, so the batch keeps waiting and goes out whole at its timeout.
#[tokio::test(flavor = "multi_thread")]
async fn test_batch_exactly_at_the_weight_limit_waits_for_its_timeout() {
    let triggers = Arc::new(TriggerLog::default());
    let timeout = Duration::from_millis(300);
    let batcher = weighted_batcher(8, timeout.as_millis() as u64, 10, &triggers).await;

    let sent = Instant::now();
    let handles = send_weights(&batcher, &[4, 6]).await;
    let results = tokio::time::timeout(Duration::from_secs(2), join(handles))
        .await
        .expect("every request should be served");
    let waited = sent.elapsed();
    assert!(
        results.iter().all(|(i, r)| matches!(r, Ok(v) if v == i)),
        "both requests should be served: {results:?}"
    );
    assert!(
        waited >= timeout - Duration::from_millis(50),
        "a batch exactly at the limit should wait for its {timeout:?} timeout, but was served \
         after {waited:?}"
    );

    let log = wait_for_triggers(&triggers, 1).await;
    assert!(
        matches!(log.as_slice(), [(2, BatchTrigger::Timeout)]),
        "the batch should go out whole, by timeout: {log:?}"
    );
}
