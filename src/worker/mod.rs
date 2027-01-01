use crate::{
    config::InnerConfig,
    observability::{BatchTrigger, MetricsHandle},
    predictor::{Predictor, PredictorFactory},
    shutdown::ShutdownSender,
    state::{PredictorStatus, WorkerState, WorkerStatus},
    time::BatchTimes,
    types::{
        InferenceBatch, InputReceiver, JobSender, PreferredBatchSize, PreferredBatchSizes,
        QueuedTimeBuffer, StartAckSender,
    },
};
use std::sync::Arc;
use tokio::{
    select,
    sync::{
        Notify,
        mpsc::{Receiver, channel},
    },
    time::{Duration, Instant, sleep_until},
};

mod batch_outcome;
pub(crate) mod buffer;
mod dispatch;
mod inf;
mod panic_guard;
mod signal;
use batch_outcome::*;
use buffer::WorkerBuffer;
use inf::{InferenceRunnerArgs, spawn_inference_runner};
use panic_guard::PanicGuard;
use signal::PredictorSignals;
use tracing::{Instrument, debug, error, info, info_span};

// One batch queued while one runs on the inference thread. When both slots are taken, the
// accumulator waits in `reserve`, its request channel fills, and the router moves on to other
// workers.
const JOB_QUEUE_DEPTH: usize = 1;

/// State the accumulator task holds for its whole lifetime.
pub(crate) struct InferenceWorker {
    state: WorkerState,
    config: InnerConfig,
    obs: MetricsHandle,
    worker_id: u8,
    signal: Arc<Notify>,
}

/// Core behavior of the inference worker.
impl InferenceWorker {
    pub(crate) fn new(
        state: WorkerState,
        config: InnerConfig,
        obs: MetricsHandle,
        worker_id: u8,
        signal: Arc<Notify>,
    ) -> InferenceWorker {
        InferenceWorker {
            state,
            config,
            obs,
            worker_id,
            signal,
        }
    }

    fn clone_state(&self) -> WorkerState {
        self.state.clone()
    }

    fn clone_obs(&self) -> MetricsHandle {
        self.obs.clone()
    }

    #[inline]
    fn batch_timeout(&self) -> Duration {
        self.config.timeout
    }

    #[inline]
    fn batch_size(&self) -> u32 {
        self.config.batch_size
    }

    #[inline]
    fn set_worker_state(&self, state: WorkerStatus) {
        self.state.set_worker_state(state)
    }

    #[inline]
    fn get_predictor_state(&self) -> PredictorStatus {
        self.state.get_predictor_state()
    }

    #[inline]
    fn set_predictor_busy(&self) {
        self.state.set_predictor_busy()
    }

    #[inline]
    fn increment_len(&self) {
        self.state.increment_len()
    }

    #[inline]
    fn reset_batch_len(&self, len: u64) {
        self.state.reset_batch_len(len)
    }

    #[inline]
    fn trigger_preferred_batch(&self, buffer_size: usize) -> Option<PreferredBatchSize> {
        if self.state.get_predictor_idle() {
            self.preferred_batch_sizes()
                .is_preferred_size_met(buffer_size)
        } else {
            None
        }
    }

    #[inline]
    fn preferred_batch_sizes(&self) -> &PreferredBatchSizes {
        &self.config.preferred_batch_sizes
    }

    fn emit_batch_start(&self, trigger_type: BatchTrigger, batch_size: usize) {
        self.state.set_worker_state(WorkerStatus::Running);
        self.obs
            .batch_trigger(self.worker_id, trigger_type, batch_size);
    }

    // Report the number of requests waiting in this worker's queue, not yet pulled into a batch.
    fn emit_queue_depth<T>(&self, input_receiver: &Receiver<T>) {
        self.obs.queue_depth(self.worker_id, input_receiver.len());
    }

    fn emit_request_queued_duration(&self, queued_ts: QueuedTimeBuffer, dispatch_ts: Instant) {
        self.obs
            .queue_durations(self.worker_id, queued_ts, dispatch_ts);
    }

    // Report an empty queue for a worker that is about to stop, so the gauge does not keep the
    // last backlog it reported.
    fn emit_empty_queue(&self) {
        self.obs.queue_depth(self.worker_id, 0_usize);
    }

    fn notify_one(&self) {
        self.signal.notify_one()
    }

    /// Evaluate the queued requests for candidency to be a dispatched batch.
    fn evaluate_batch_candidate<P: Predictor>(
        &self,
        buffer: &WorkerBuffer<P>,
        batch_start: &Instant,
    ) -> Option<BatchOutcome> {
        // Weight check first. This is the hardest constraint when set given the consequences of a
        // batch that is too "expensive".
        if buffer.current_weight() > self.config.max_batch_weight {
            Some(BatchOutcome::BatchWeight)
        }
        // Check the batch size condition to trigger inference. A preferred size is likely met, but
        // the buffer it at capacity.
        else if buffer.len() == (self.batch_size() as usize) {
            debug!(
                "batch triggered by size in {} milliseconds",
                batch_start.elapsed().as_millis()
            );
            Some(BatchOutcome::EntireBatch(EntireBatchOutcome::Capacity))
        }
        // Check for a preferred batch size.
        else if let Some(p_size) = self.trigger_preferred_batch(buffer.len()) {
            debug!(
                "batch triggered by preferred size {} in {} milliseconds",
                p_size.size,
                batch_start.elapsed().as_millis()
            );
            Some(BatchOutcome::PreferredSize(p_size))
        } else {
            None
        }
    }
}
/// Settings for building a worker's predictor. Only needed to spawn the inference thread, so
/// they are passed through to it by value rather than kept in the worker's shared state.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PredictorStartConfig {
    /// Number of retries after the first failed factory call.
    pub(crate) retries: u8,
    /// Wait after the first failed attempt; doubles after each further failure.
    pub(crate) backoff: Duration,
    /// Upper bound on the wait between two attempts.
    pub(crate) max_wait: Duration,
}

/// Everything a worker hands to its inference thread when spawning it. Passed by value from
/// `get_batcher` straight through to the thread, so the accumulator task never keeps any of it:
/// the factory (and any model weights it captures) and the shutdown sender live exactly as long
/// as the inference thread.
pub(crate) struct RunnerHandoff<P: Predictor, E> {
    pub(crate) factory: PredictorFactory<P, E>,
    pub(crate) start_config: PredictorStartConfig,
    // Acks readiness before returning handle to user.
    pub(crate) ready_tx: StartAckSender<E>,
    // Notifies on shutdown.
    pub(crate) shutdown_tx: ShutdownSender,
}

fn make_runner<P: Predictor + 'static, E: std::fmt::Debug + Send + 'static>(
    worker: &InferenceWorker,
    handoff: RunnerHandoff<P, E>,
    signals: PredictorSignals,
) -> JobSender<P> {
    let RunnerHandoff {
        factory,
        start_config,
        ready_tx,
        shutdown_tx,
    } = handoff;
    let (job_tx, job_rx) = channel::<InferenceBatch<P>>(JOB_QUEUE_DEPTH);
    let PredictorStartConfig {
        retries,
        backoff,
        max_wait,
    } = start_config;

    spawn_inference_runner(
        InferenceRunnerArgs {
            factory,
            batch_recv: job_rx,
            worker_state: worker.clone_state(),
            worker_id: worker.worker_id,
            retries,
            backoff,
            max_wait,
            obs: worker.clone_obs(),
            ready_tx,
            signals,
        },
        shutdown_tx,
    );
    job_tx
}

// The main worker loop.
//
// Accumulate inference examples from request writers until batch conditions are satisfied,
// then hand the batch to the inference thread.
//
// Runs until the request channel closes (shutdown) or the inference thread is gone. A batch that
// cannot run because the predictor is not `Alive` is failed, and the loop carries on.
async fn worker_loop<P: Predictor + 'static, E: std::fmt::Debug + Send + 'static>(
    worker: InferenceWorker,
    mut input_receiver: InputReceiver<P>,
    handoff: RunnerHandoff<P, E>,
) {
    info!("Starting accumulator");
    // Metric callbacks are panic safe, but user defined code does run on this thread that may
    // panic.
    let _panic_guard = PanicGuard::new(worker.clone_state(), Arc::clone(&worker.signal));
    let cap = worker.batch_size() as usize;
    let mut next_inf = Instant::now();
    let mut worker_buffer = WorkerBuffer::new(cap);
    let signals = PredictorSignals {
        router_signal: Arc::clone(&worker.signal),
        idle_signal: Arc::new(Notify::new()),
        panic_signal: Arc::new(Notify::new()),
    };

    let mut batch_times = BatchTimes::new();

    let job_tx = make_runner(&worker, handoff, signals.clone());

    loop {
        let batch_result = accumulate_next_batch(
            &mut input_receiver,
            &worker,
            &mut worker_buffer,
            &mut next_inf,
            &mut batch_times,
            &job_tx,
            &signals,
        )
        .await;
        match batch_result {
            BatchStatus::Ready { buffer, trigger } => {
                let buffer_len = buffer.len();
                // Set before the handoff, so the router's first pass skips this worker while it
                // waits for the job slot.
                worker.set_worker_state(WorkerStatus::Running);
                // Backlog behind the batch that is about to be handed off.
                worker.emit_queue_depth(&input_receiver);
                // Waits here while the inference thread is busy and a batch is already queued.

                let handoff_result =
                    run_inference(buffer, &job_tx, &worker, &mut input_receiver).await;
                match handoff_result {
                    BatchHandoffResult::Dead => {
                        // The inference thread is gone. Returning drops the request receiver, so the
                        // router sees this worker as closed and queued requests get InternalError.
                        error!("inference thread is gone, marking worker as WorkerStatus::Crashed");
                        // This worker never reports its queue again, so report it empty rather
                        // than leave the gauge at the last backlog.
                        worker.emit_empty_queue();
                        worker.set_worker_state(WorkerStatus::Crashed);
                        return;
                    }
                    // Only a batch that will run reports a trigger.
                    BatchHandoffResult::Sent => worker.emit_batch_start(trigger, buffer_len),
                    BatchHandoffResult::Flushed => {
                        debug!("Inference requests flushed, predictor unavailable")
                    }
                }

                // [BatcherMetrics] trait contract dictates that queue depth is emitted after every
                // handoff between the accumulator and the inference predictor.
                worker.emit_queue_depth(&input_receiver);

                // A batch was handed off or failed, so the buffer size has diverged from state.
                worker.reset_batch_len(worker_buffer.len() as u64);
            }
            BatchStatus::Flushed => {
                worker.emit_empty_queue();
                // Set crashed and exit if the predictor is dead.
                if worker.get_predictor_state() == PredictorStatus::Dead {
                    worker.set_worker_state(WorkerStatus::Crashed);
                    return;
                }
            }
            BatchStatus::Exit => return,
        }
    }
}

/// Wait for the first request in a batch.
/// If the batch cannot continue, then a branch status is returned.
/// Wakes early when the predictor crashes and is unrecoverable.
/// Returns early when the buffer is non empty, as a result of a preferred batch size being
/// scheduled.
async fn recv_first_request_in_batch<P: Predictor>(
    receiver: &mut InputReceiver<P>,
    worker: &InferenceWorker,
    buffer: &mut WorkerBuffer<P>,
    next_inf: &mut Instant,
    batch_times: &mut BatchTimes,
    job_tx: &JobSender<P>,
) -> Result<(), BatchStatus<P>> {
    // Buffer might not be empty when a preferred batch size was met in the previous accumulation loop.
    if !buffer.is_empty() {
        batch_times.set_deadline(worker.batch_timeout(), next_inf);
        return Ok(());
    }

    select! {
        user_input = receiver.recv() => {
            if let Some(msg) = user_input {
                debug!("Received first item in batch, starting timer");
                worker.notify_one();
                buffer.push(msg);
                worker.increment_len();
                batch_times.start();
                batch_times.set_deadline(worker.batch_timeout(), next_inf);
                Ok(())
            } else {
                debug!("Receiver closed, setting state to WorkerStatus::Exit");
                // None indicates the channel is closed. In this case set the state to exit.
                worker.set_worker_state(WorkerStatus::Exit);
                Err(BatchStatus::Exit)
            }
        }
        // Wake when the predictor is dead due to a crash, leaving the worker in a crashed state.
        _ = job_tx.closed() => {
            worker.emit_empty_queue();
            worker.set_worker_state(WorkerStatus::Crashed);
            Err(BatchStatus::Exit)
        }
    }
}

/// Fill a batch based on the defined batch constraints. Returns the
/// [BatchTrigger] when the batch finishes successfully, and
/// [BatchEarlyReturnType] when the batch is unable to be filled due to a
/// predictor crash, or the application is shutting down, wrapped in [BatchOutcome].
async fn fill_batch<P: Predictor>(
    receiver: &mut InputReceiver<P>,
    worker: &InferenceWorker,
    buffer: &mut WorkerBuffer<P>,
    next_inf: &Instant,
    batch_times: &mut BatchTimes,
    job_tx: &JobSender<P>,
    signals: &PredictorSignals,
) -> BatchOutcome {
    // Batch size 1 is satisfied on first read.
    if worker.batch_size() == 1 {
        return BatchOutcome::EntireBatch(EntireBatchOutcome::Capacity);
    }

    let batch_start = Instant::now();

    // Set the timer for a batch accumulation timeout.
    let timer = sleep_until(*next_inf);
    tokio::pin!(timer);

    loop {
        // Evaluate the winner between an inference request being queued, batch timeout, a
        // singal for either a panic of idle, or the job queue being closed (also may inidcate a
        // crash).
        select! {
            user_input = receiver.recv() => {
                if let Some(msg) = user_input {
                    // Only one requester gets notified when a slot opens.
                    worker.notify_one();
                    buffer.push(msg);
                    batch_times.record_push(buffer.len(), worker.preferred_batch_sizes());
                    worker.increment_len();

                    if let Some(outcome) = worker.evaluate_batch_candidate(buffer, &batch_start) {
                        return outcome
                    }
                } else {
                    worker.set_worker_state(WorkerStatus::Exit);
                    return BatchOutcome::EarlyExit(BatchEarlyReturnType::Shutdown);
                };
            }
            _ = &mut timer => {
                debug!("batch triggered by timeout with {} items", buffer.len());
                return BatchOutcome::EntireBatch(EntireBatchOutcome::Timeout);
            }
            // The inference thread exited (its predictor is Dead), so this batch can never run.
            // End it now so its requests fail straight away rather than at the batch timeout.
            _ = job_tx.closed() => return BatchOutcome::EarlyExit(BatchEarlyReturnType::Crash),
            // The predictor panicked.
            _ = signals.panic_signal.notified() => {
                // Handle spurious wakeup OR a very fast rebuild, which could happen for small
                // models or cheap model state.
                if worker.get_predictor_state() != PredictorStatus::Alive {
                    return BatchOutcome::EarlyExit(BatchEarlyReturnType::Crash);
                }
            }
            // When the predictor is idle and a preferred size is met.
            _ = signals.idle_signal.notified() => {
                // Only submit the batch if the predictor is still idle and a batch size is
                // currently met.
                if let Some(p_size) = worker.trigger_preferred_batch(buffer.len()) {
                    return BatchOutcome::PreferredSize(p_size)
                }
            }
        }
    }
}

/// Accumulate the next batch of inference data.
/// Starts timer for the batch upon receiving the first record for the batch or when the buffer
/// already has requests queued, from the oldest queued request.
///
/// The batch ends when it is full, its timeout fires, the inference thread exits, or a preferred
/// batch size is satisfied when the predictor goes idle. It is then returned as [`BatchStatus::Ready`],
/// or failed and reported as [`BatchStatus::Flushed`] if the batch is not successfully filled. Returns
/// [`BatchStatus::Exit`], with the state set to Exit, when the request channel closes. `buffer` is
/// left empty in every case except a preferred-size split, which leaves the requests past the
/// preferred size in `buffer` as the start of the next batch.
///
/// [`BatchStatus::Exit`] may also be returned when the predictor crashes.
#[must_use]
async fn accumulate_next_batch<P: Predictor + 'static>(
    receiver: &mut InputReceiver<P>,
    worker: &InferenceWorker,
    buffer: &mut WorkerBuffer<P>,
    next_inf: &mut Instant,
    batch_times: &mut BatchTimes,
    job_tx: &JobSender<P>,
    signals: &PredictorSignals,
) -> BatchStatus<P> {
    // Wait for first item in batch to start batch timer or resumes from leftover inference
    // requests.
    if let Err(status) =
        recv_first_request_in_batch(receiver, worker, buffer, next_inf, batch_times, job_tx).await
    {
        return status;
    }

    let batch_outcome = fill_batch(
        receiver,
        worker,
        buffer,
        next_inf,
        batch_times,
        job_tx,
        signals,
    )
    .await;
    let (ready, trigger) = match batch_outcome {
        BatchOutcome::EntireBatch(trigger) => (buffer.swap_replace(), trigger.into()),
        BatchOutcome::PreferredSize(outcome) => {
            batch_times.split(outcome.size_idx);
            (buffer.take_front(outcome.size), outcome.into())
        }
        BatchOutcome::BatchWeight => {
            let live = buffer.take_on_weight_spill();
            // On a spill from weight, the buffer will have 1 item. The timestamp here may drift on
            // the order of microseconds, which is ok.
            batch_times.start();
            (live, BatchTrigger::MaxWeight)
        }
        BatchOutcome::EarlyExit(early_return_reason) => {
            return handle_batch_early_exit(worker, receiver, buffer, early_return_reason);
        }
    };
    BatchStatus::Ready {
        buffer: ready,
        trigger,
    }
}

/// Handle the case where a batch cannot be successfully completed.
/// The behavior diverges between a shutdown and a crash, and different statuses are reported back
/// upstream.
#[inline]
fn handle_batch_early_exit<P: Predictor>(
    worker: &InferenceWorker,
    receiver: &mut InputReceiver<P>,
    buffer: &mut WorkerBuffer<P>,
    exit_type: BatchEarlyReturnType,
) -> BatchStatus<P> {
    if exit_type == BatchEarlyReturnType::Crash {
        debug!("Inference worker crashed draining the receiver and dispatching errors");
        handle_crashed_inf(receiver, buffer);
        worker.reset_batch_len(buffer.len() as u64);
        BatchStatus::Flushed
    } else {
        debug!("Batch closed early due to shutdown");
        BatchStatus::Exit
    }
}

/// Fails the current batch and every request waiting in the request channel with `InternalError`,
/// because the predictor they were routed to cannot serve them. Requests do not wait for a rebuild.
/// Leaves `buffer` empty.
fn handle_crashed_inf<P: Predictor>(receiver: &mut InputReceiver<P>, buffer: &mut WorkerBuffer<P>) {
    // Drain the receiver. New requests are not routed here while the predictor is not `Alive`,
    // so this only catches requests routed before it went down.
    while let Ok(msg) = receiver.try_recv() {
        buffer.push(msg);
    }
    let dead_buffer = buffer.swap_replace();
    let (batch, _) = dead_buffer.split();
    let InferenceBatch { sender_buffer, .. } = batch;
    dispatch::send_errors_on_crash::<P>(sender_buffer);
}

/// Hands a ready batch to the inference thread, or fails it if the predictor is not `Alive` by the
/// time a job slot is free.
///
/// The wait for the slot and the send are split with `reserve`, so the predictor check happens
/// after the wait, at the moment of handoff. A batch that waited while the predictor panicked is
/// failed here instead of landing in the job channel and waiting out the rebuild.
///
/// One narrow race remains: if the predictor panics between the check and `permit.send`, the batch
/// lands in the job channel after the inference thread's post-panic flush. The inference thread
/// fails it after the rebuild.
async fn run_inference<P: Predictor>(
    mut buffer: WorkerBuffer<P>,
    job_sender: &JobSender<P>,
    worker: &InferenceWorker,
    recv: &mut InputReceiver<P>,
) -> BatchHandoffResult {
    if buffer.is_empty() {
        return BatchHandoffResult::Sent;
    }

    // First attempt to acquire permit.
    let Ok(permit) = job_sender.reserve().await else {
        return BatchHandoffResult::Dead;
    };

    // Ensure the predictor is still alive.
    if worker.get_predictor_state() != PredictorStatus::Alive {
        drop(permit);
        handle_crashed_inf(recv, &mut buffer);
        return BatchHandoffResult::Flushed;
    };

    // Capture the timestamp of the batch queue before the send.
    let dispatch_ts = Instant::now();

    // Claim the predictor before sending the batch.
    // Prevents a fast batch setting the predictor back to idle.
    worker.set_predictor_busy();
    let (batch, queued_times) = buffer.split();
    // Only send when alive.
    permit.send(batch);

    // Emit the duration each inference request was queued.
    worker.emit_request_queued_duration(queued_times, dispatch_ts);
    BatchHandoffResult::Sent
}

/// Entry point to worker lifecycle.
pub(crate) fn run_worker<P: Predictor + 'static, E: std::fmt::Debug + Send + 'static>(
    worker: InferenceWorker,
    receiver: InputReceiver<P>,
    handoff: RunnerHandoff<P, E>,
) {
    let span = info_span!("batchinf_accumulator", worker_id = worker.worker_id);
    tokio::task::spawn(
        async move { worker_loop(worker, receiver, handoff).await }.instrument(span),
    );
}
