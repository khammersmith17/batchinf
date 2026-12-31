# 0.2.0
- Adds `preferred_batch_sizes` to `BatcherConfig`
    - Define preferred batch sizes less than the batch size configuration, where inference can be scheduled for a batch of one of these sizes when the predictor becomes idle.
- Adds a `#[non_exhaustive]` annotation to `BatchTrigger`, denoting that additional batch triggers type may be added in future versions.
- Adds an `on_request_queue_duration` observability hook to `BatcherMetrics` that emits the duration that the request was queued for.
- Moves observability metric emission from inline to a dedicated emission thread and off the hot path. Related changes:
    - Add `metrics_queue_size` configuration parameter the `BatcherConfig`, which configures the size of the observability metric emission queue.
    - Metrics emitted when the queue is full can now be dropped if metrics are published slower than they are generated.
    - Panic events and request timeout events are preserved, but the worker id is not kept for panics when the full metric is dropped.
# 0.1.3
- Observability hook panics are caught, preventing a panic in an observability hook from brining down a worker.
# 0.1.2
- Notify callers of failures earlier when a predictor crashes. Queued requests are returned immediately to the caller when the predictor crashes with `BatchinfError::InternalError`.
    - Previously, a batch of inference requests would wait for the `Predictor` to be rebuilt.
- A panic in a `BatcherMetrics` callback now marks the predictor `PredictorStatus::Dead`.
    - Previously, the predictor would continue to have state `Alive`.
- Fix potential hang on a dead predictor.
    - The accumulator now wakes up when the channel closes.
    - Previously, the crash would not have been observed by the accumulator until the batch was triggered.
- Additional tests to cover the failure modes mentioned above.
- `BatchinfError::InferenceError` no longer includes the predictor's error in its message; it is returned from `Error::source()` instead. Fixes double display when printed.
- Add harness benchmarks on simulated predictor.
- Update CI to use `cargo nextest` given timing based tests.
- Observability fixes:
    - `on_batch_trigger` only fires when the inference batch is handed off to the predictor. Batches failed due to a `Predictor` crash do not emit.
    - `on_queue_depth` now reports 0 when all inference requests that are queued are failed due to a `Predictor` crash.
- Documentation cleanup.
# 0.1.1
- CI changes to not run CI when non source code changes.
- Handle panic in user defined code in the predictor thread.
