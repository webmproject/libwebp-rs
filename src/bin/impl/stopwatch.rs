// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Helper functions to measure elapsed time.

use std::time::Instant;

/// Monotonic stopwatch for measuring elapsed wall-clock time in seconds.
#[derive(Debug, Copy, Clone, Default)]
pub struct Stopwatch(Option<Instant>);

/// Resets `watch` to the current monotonic timestamp.
#[inline]
#[allow(non_snake_case)]
pub fn StopwatchReset(watch: &mut Stopwatch) {
    watch.reset();
}

/// Returns elapsed seconds since the previous reset and resets `watch` to now.
///
/// Returns `0.0` if `watch` has not been reset yet.
#[inline]
#[allow(non_snake_case)]
pub fn StopwatchReadAndReset(watch: &mut Stopwatch) -> f64 {
    watch.read_and_reset()
}

// -----------------------------------------------------------------------------
// ==== RUST PORT ====
// -----------------------------------------------------------------------------

impl Stopwatch {
    /// Creates an unstarted stopwatch. Call [`Stopwatch::reset`] or
    /// [`StopwatchReset`] to start timing.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self(None)
    }

    /// Resets the stopwatch to the current monotonic timestamp.
    #[inline]
    pub fn reset(&mut self) {
        self.0 = Some(Instant::now());
    }

    /// Returns elapsed seconds since the previous reset and resets to now.
    ///
    /// Returns `0.0` if the stopwatch has not been reset yet.
    #[inline]
    pub fn read_and_reset(&mut self) -> f64 {
        let now = Instant::now();
        match self.0.replace(now) {
            Some(prev) => now.saturating_duration_since(prev).as_secs_f64(),
            None => 0.0,
        }
    }
}
