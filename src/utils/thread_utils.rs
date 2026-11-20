// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Multi-threaded worker

use libc::{c_int, c_void};

/// State of the worker thread object
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WebPWorkerStatus {
    /// object is unusable
    #[default]
    NotOk = 0,
    /// ready to work
    Ok,
    /// busy finishing the current task
    Work,
}

/// Function to be called by the worker thread. Takes two opaque pointers as
/// arguments (data1 and data2), and should return false in case of error.
pub type WebPWorkerHook = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;

/// Synchronization object used to launch job in the worker thread
#[repr(C)]
#[derive(Debug, Default)]
pub struct WebPWorker {
    /// platform-dependent implementation worker details
    pub implementation: *mut c_void,
    pub status: WebPWorkerStatus,
    /// hook to call
    pub hook: Option<WebPWorkerHook>,
    /// first argument passed to 'hook'
    pub data1: *mut c_void,
    /// second argument passed to 'hook'
    pub data2: *mut c_void,
    /// return value of the last call to 'hook'
    // TODO(dchakarwarti): This should probably be a bool.
    pub had_error: c_int,
}

/// The interface for all thread-worker related functions. All these functions
/// must be implemented.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct WebPWorkerInterface {
    /// Must be called first, before any other method.
    pub init: Option<unsafe extern "C" fn(worker: *mut WebPWorker)>,
    /// Must be called to initialize the object and spawn the thread. Re-entrant.
    /// Will potentially launch the thread. Returns false in case of error.
    pub reset: Option<unsafe extern "C" fn(worker: *mut WebPWorker) -> c_int>,
    /// Makes sure the previous work is finished. Returns true if worker->had_error
    /// was not set and no error condition was triggered by the working thread.
    pub sync: Option<unsafe extern "C" fn(worker: *mut WebPWorker) -> c_int>,
    /// Triggers the thread to call hook() with data1 and data2 arguments. These
    /// hook/data1/data2 values can be changed at any time before calling this
    /// function, but not be changed afterward until the next call to Sync().
    pub launch: Option<unsafe extern "C" fn(worker: *mut WebPWorker)>,
    /// This function is similar to Launch() except that it calls the
    /// hook directly instead of using a thread. Convenient to bypass the thread
    /// mechanism while still using the WebPWorker structs. Sync() must
    /// still be called afterward (for error reporting).
    pub execute: Option<unsafe extern "C" fn(worker: *mut WebPWorker)>,
    /// Kill the thread and terminate the object. To use the object again, one
    /// must call Reset() again.
    pub end: Option<unsafe extern "C" fn(worker: *mut WebPWorker)>,
}
