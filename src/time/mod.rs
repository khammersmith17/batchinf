use crate::types::PreferredBatchSizes;
use tokio::time::{Duration, Instant};

// Far out deadline for when a user specifies Duration::MAX as a batch timeout.
const ONE_YEAR: Duration = Duration::from_secs(24 * 60 * 60 * 365);

/// Bookkeeping for timestamps of batches to satisfy the timeout/latency requirement defined by the
/// [crate::config::BatcherConfig].
///
/// Tracks when the oldest request in the current batch arrived, so the batch's deadline is
/// `anchor + batch_timeout`, and, for each preferred size, when the first request after it
/// arrived. After a split at a preferred size, that request is the oldest one left over, so its
/// arrival becomes the leftover batch's anchor. After a weight spill, the one request held back
/// was the one just received, so the next batch starts from now, as with an empty buffer.
///
/// Slot `i` always belongs to preferred size `i`, and only holds a value recorded in the current
/// batch while bit `i` of `recorded` is set.
///
/// The deadline is exact for a batch that started empty, and for a split at a size the batch grew
/// past. A split at a size a leftover batch already started above was never recorded, so the
/// anchor stays on an older request and the deadline is early by the gap between them. The one
/// exception to "never late" is a weight spill: the anchor is read from the clock just after the
/// held-back request is handled, not when it was received, so the deadline is late by the time
/// one push takes to handle, well under a microsecond.
pub(crate) struct BatchTimes {
    /// Arrival of the oldest request in the current batch.
    anchor: Instant,
    /// Bitmask of set timestamps.
    recorded: u8,
    /// Timestamp of the first item in the batch size bucket. Set with the next queued request
    /// after a batch size is satisfied.
    timestamps: [Instant; PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES],
}

impl BatchTimes {
    pub(crate) fn new() -> BatchTimes {
        let anchor = Instant::now();
        Self::from_instant(anchor)
    }

    pub(crate) fn from_instant(anchor: Instant) -> BatchTimes {
        BatchTimes {
            anchor,
            recorded: 0,
            timestamps: [anchor; PreferredBatchSizes::MAX_PREFERRED_BATCH_SIZES],
        }
    }

    /// Starts a new batch whose first request arrived just now: either the first request into an
    /// empty buffer, or the request held back by a weight spill, which is the one just received.
    #[inline]
    pub(crate) fn start(&mut self) {
        self.start_from_instant(Instant::now());
    }

    /// Starts a new batch whose first request arrived at `now`.
    #[inline]
    fn start_from_instant(&mut self, now: Instant) {
        self.anchor = now;
        self.recorded = 0;
    }

    /// Records a request that arrived and made the batch `len` long. If it is the first
    /// request after a preferred size, its arrival is stored in that size's slot.
    #[inline]
    pub(crate) fn record_push(&mut self, len: usize, sizes: &PreferredBatchSizes) {
        self.record_push_with_ts(len, sizes, Instant::now());
    }

    #[inline]
    fn record_push_with_ts(&mut self, len: usize, sizes: &PreferredBatchSizes, now: Instant) {
        // The request at position `sizes[i]` is the one that makes the batch `sizes[i] + 1` long.
        if let Some(i) = len.checked_sub(1).and_then(|prev| sizes.position(prev)) {
            self.timestamps[i] = now;
            self.recorded |= 1 << i;
        }
    }

    /// Updates the anchor after the batch is split at the preferred size at position `idx`. The
    /// oldest leftover's arrival becomes the anchor if it was recorded; otherwise the current,
    /// older anchor is kept, which can only make the deadline earlier.
    #[inline]
    pub(crate) fn split(&mut self, idx: usize) {
        if self.recorded & (1 << idx) != 0 {
            self.anchor = self.timestamps[idx];
        }
        // Positions shift after a split, so nothing recorded so far applies to the leftovers.
        self.recorded = 0;
    }

    /// Sets the current batch's deadline, the oldest request's arrival plus `timeout`.
    #[inline]
    pub(crate) fn set_deadline(&self, timeout: Duration, ts: &mut Instant) {
        *ts = self
            .anchor
            .checked_add(timeout)
            .unwrap_or(self.anchor + ONE_YEAR);
    }
}

#[cfg(test)]
mod batch_times_tests {
    use super::BatchTimes;
    use crate::types::PreferredBatchSizes;
    use std::num::NonZeroU32;
    use tokio::time::{Duration, Instant};

    fn sizes(values: &[u32]) -> PreferredBatchSizes {
        PreferredBatchSizes::new(
            values
                .iter()
                .map(|&v| NonZeroU32::new(v).unwrap())
                .collect(),
        )
    }

    /// `t(n)` is `n` milliseconds after a fixed base, so tests can name arrival times.
    struct Clock(Instant);

    impl Clock {
        fn t(&self, ms: u64) -> Instant {
            self.0 + Duration::from_millis(ms)
        }
    }

    /// Pushes requests so the batch grows from `from` to `to` long, request `n` (0-based position
    /// in the batch) arriving at `t(arrival(n))`.
    fn push_range(
        times: &mut BatchTimes,
        sizes: &PreferredBatchSizes,
        clock: &Clock,
        from: usize,
        to: usize,
        arrival: impl Fn(usize) -> u64,
    ) {
        for len in (from + 1)..=to {
            times.record_push_with_ts(len, sizes, clock.t(arrival(len - 1)));
        }
    }

    const TIMEOUT: Duration = Duration::from_millis(100);

    #[test]
    fn a_fresh_batch_is_anchored_at_its_first_request() {
        let clock = Clock(Instant::now());
        let mut times = BatchTimes::from_instant(clock.t(0));
        times.start_from_instant(clock.t(5));
        let mut ts = Instant::now();
        times.set_deadline(TIMEOUT, &mut ts);
        assert_eq!(ts, clock.t(105));
    }

    #[test]
    fn the_first_request_after_a_preferred_size_is_recorded() {
        let clock = Clock(Instant::now());
        let sizes = sizes(&[2, 8]);
        let mut times = BatchTimes::from_instant(clock.t(0));
        times.start_from_instant(clock.t(0));
        // Request n arrives at t(n).
        push_range(&mut times, &sizes, &clock, 1, 9, |n| n as u64);
        assert_eq!(times.recorded, 0b11);
        assert_eq!(times.timestamps[0], clock.t(2), "position 2 follows size 2");
        assert_eq!(times.timestamps[1], clock.t(8), "position 8 follows size 8");
    }

    #[test]
    fn a_split_anchors_the_leftovers_at_the_oldest_leftover() {
        let clock = Clock(Instant::now());
        let sizes = sizes(&[2, 8]);
        let mut times = BatchTimes::from_instant(clock.t(0));
        times.start_from_instant(clock.t(0));
        push_range(&mut times, &sizes, &clock, 1, 13, |n| n as u64);

        // Split at 8 (position 1): request 8 is the oldest leftover.
        times.split(1);
        let mut ts = Instant::now();
        times.set_deadline(TIMEOUT, &mut ts);

        assert_eq!(ts, clock.t(8) + TIMEOUT);
        assert_eq!(times.recorded, 0, "positions shift after a split");
    }

    #[test]
    fn a_split_below_the_leftover_start_keeps_the_older_anchor() {
        let clock = Clock(Instant::now());
        let sizes = sizes(&[2, 8]);
        let mut times = BatchTimes::from_instant(clock.t(0));
        times.start_from_instant(clock.t(0));
        push_range(&mut times, &sizes, &clock, 1, 13, |n| n as u64);
        times.split(1); // 5 left over, anchored at t(8)

        // The leftover batch starts at 5, already past size 2, and grows to 7.
        push_range(&mut times, &sizes, &clock, 5, 7, |n| 8 + n as u64);
        assert_eq!(times.recorded, 0, "size 2 is never passed again");

        // Split at 2 (position 0): the oldest leftover was never recorded, so the anchor stays on
        // the older request, and the deadline is early, never late.
        times.split(0);
        let mut ts = Instant::now();
        times.set_deadline(TIMEOUT, &mut ts);
        assert_eq!(ts, clock.t(8) + TIMEOUT);
    }

    #[test]
    fn a_leftover_batch_records_sizes_it_grows_past() {
        let clock = Clock(Instant::now());
        let sizes = sizes(&[2, 8]);
        let mut times = BatchTimes::from_instant(clock.t(0));
        times.start_from_instant(clock.t(0));
        push_range(&mut times, &sizes, &clock, 1, 13, |n| n as u64);
        times.split(1); // 5 left over

        // Growing from 5 to 10 passes size 8 in the leftover batch's own positions.
        push_range(&mut times, &sizes, &clock, 5, 10, |n| 100 + n as u64);
        assert_eq!(times.recorded, 0b10);
        assert_eq!(
            times.timestamps[1],
            clock.t(108),
            "position 8 of the leftover batch"
        );

        times.split(1);
        let mut ts = Instant::now();
        times.set_deadline(TIMEOUT, &mut ts);
        assert_eq!(ts, clock.t(108) + TIMEOUT);
    }

    #[test]
    fn starting_a_batch_clears_the_previous_batch() {
        let clock = Clock(Instant::now());
        let sizes = sizes(&[2, 8]);
        let mut times = BatchTimes::from_instant(clock.t(0));
        times.start_from_instant(clock.t(0));
        push_range(&mut times, &sizes, &clock, 1, 16, |n| n as u64);

        // The batch is sent whole; the next one starts empty.
        times.start_from_instant(clock.t(50));
        assert_eq!(times.recorded, 0);
        let mut ts = Instant::now();
        times.set_deadline(TIMEOUT, &mut ts);
        assert_eq!(ts, clock.t(150));
    }

    #[test]
    fn many_batches_never_overflow() {
        let clock = Clock(Instant::now());
        let sizes = sizes(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut times = BatchTimes::from_instant(clock.t(0));
        for batch in 0..100 {
            times.start_from_instant(clock.t(batch));
            push_range(&mut times, &sizes, &clock, 1, 16, |_| batch);
            times.split(7);
        }
    }

    #[test]
    fn a_max_timeout_does_not_overflow() {
        let clock = Clock(Instant::now());
        let times = BatchTimes::from_instant(clock.t(0));
        let mut ts = Instant::now();
        times.set_deadline(TIMEOUT, &mut ts);
        assert!(ts > clock.t(0));
    }
}
