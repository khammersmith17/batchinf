# 0.2.0
- Adds `preferred_batch_sizes` to `BatcherConfig`
    - Define preferred batch sizes less than the batch size configuration, where inference can be scheduled for a batch of one of these sizes when the predictor becomes idle.
- Adds a `max_batch_weight` to `BatcherConfig` and optional `input_weight` method to `Predictor`.
    - Allows for each input to be assigned a weight and defining an upper bound on a batch weight.
    - Example use case being tensor sizes.
- Adds a `#[non_exhaustive]` annotation to `BatchTrigger`, denoting that additional batch triggers type may be added in future versions.
    - New additions in this version being `PreferredSize` and `MaxWeight` for the new batch triggers provided.
- Adds an `on_request_queue_duration` observability hook to `BatcherMetrics` that emits the duration that the request was queued for.
- Moves observability metric emission from inline to a dedicated emission thread and off the hot path. Related changes:
    - Add `metrics_queue_size` configuration parameter to the `BatcherConfig`, which configures the size of the observability metric emission queue.
    - Metrics emitted when the queue is full can now be dropped if metrics are published slower than they are generated.
    - Panic events and request timeout events are preserved, but the worker id is not kept for panics when the full metric is dropped. All other events are dropped.
    - Hooks now run asynchronously, so a hook can run after the request that caused it has returned from `predict`. Do not expect a metric to be up to date the moment `predict` returns.
    - `ShutdownWaiter` now also waits for the metrics thread to deliver every queued event, so a slow or blocked hook can delay shutdown.
- `Batchinf` is now generic on the `Predictor`, rather than the data members defined, for better internal ergonomics + adaptability for new batching semantics later.
    - This is breaking. To migrate, name the predictor instead of its types: `Batchinf<Input, Output, Error>` becomes `Batchinf<MyPredictor>`.
    - However, `Batchinf` is now `Debug` for all `Predictor` implementations, regardless of whether `Predictor` is `Debug`.
# 0.1.3
- Observability hook panics are caught, preventing a panic in an observability hook from bringing down a worker.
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
