// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Multi-threaded worker

use crate::utils::thread_utils::{WebPWorker, WebPWorkerInterface, WebPWorkerStatus};
use crate::utils::{WebPSafeCalloc, WebPSafeFree};
use libc::{c_int, c_void};
use std::mem::size_of;
use std::ptr;

#[cfg(not(target_os = "windows"))]
use libc::{
    pthread_cond_destroy, pthread_cond_init, pthread_cond_signal, pthread_cond_t,
    pthread_cond_wait, pthread_create, pthread_join, pthread_mutex_destroy, pthread_mutex_init,
    pthread_mutex_lock, pthread_mutex_t, pthread_mutex_unlock, pthread_t,
};

#[cfg(feature = "webp_use_thread")]
mod use_thread {

    use super::*;

    // TODO: b/425837989 - Remove Windows API definitions from this file.

    #[cfg(target_os = "windows")]
    pub type HANDLE = isize;

    #[repr(C)]
    #[cfg(target_os = "windows")]
    #[derive(Clone, Copy)]
    pub struct SRWLOCK {
        pub Ptr: *mut c_void,
    }

    #[repr(C)]
    #[cfg(target_os = "windows")]
    #[derive(Clone, Copy)]
    pub struct CONDITION_VARIABLE {
        pub Ptr: *mut c_void,
    }

    #[cfg(target_os = "windows")]
    pub type pthread_t = HANDLE;
    #[cfg(target_os = "windows")]
    pub type pthread_mutex_t = SRWLOCK;
    #[cfg(target_os = "windows")]
    pub type pthread_cond_t = CONDITION_VARIABLE;

    pub struct WebPWorkerImpl {
        pub mutex: pthread_mutex_t,
        pub condition: pthread_cond_t,
        pub thread: pthread_t,
    }

    //------------------------------------------------------------------------------
    // simplistic pthread emulation layer

    #[cfg(target_os = "windows")]
    #[inline(always)]
    // TODO(cpitrat): unsafe can be removed?
    unsafe fn WaitForSingleObject(hHandle: isize, dwMilliseconds: u32) -> u32 {
        unsafe {
            WaitForSingleObjectEx(hHandle, dwMilliseconds, /* bAlertable= */ 0)
        }
    }

    #[cfg(target_os = "windows")]
    unsafe extern "system" {
        fn InitializeSRWLock(Mutex: *mut pthread_mutex_t);
        fn AcquireSRWLockExclusive(Mutex: *mut pthread_mutex_t);
        fn ReleaseSRWLockExclusive(Mutex: *mut pthread_mutex_t);
        fn InitializeConditionVariable(conditionVariable: *mut pthread_cond_t);
        fn WakeConditionVariable(conditionVariable: *mut pthread_cond_t);
        fn SleepConditionVariableSRW(
            conditionVariable: *mut pthread_cond_t,
            SRWLock: *mut pthread_mutex_t,
            dwMilliseconds: u32,
            Flags: u32,
        ) -> i32;
        fn CloseHandle(hObject: pthread_t) -> i32;
        fn WaitForSingleObjectEx(hHandle: isize, dwMilliseconds: u32, bAlertable: i32) -> u32;
        fn SetThreadPriority(thread: isize, nPriority: c_int) -> i32;
        fn _beginthreadex(
            security: *mut c_void,
            stack_size: u32,
            start_address: *mut c_void,
            arg: *mut c_void,
            initflag: u32,
            thrdaddr: *mut u32,
        ) -> usize;

    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_create(
        thread: *mut pthread_t,
        attr: *mut c_void,
        start: extern "C" fn(*mut c_void) -> *mut c_void,
        arg: *mut c_void,
    ) -> c_int {
        unsafe {
            *thread = _beginthreadex(
                ptr::null_mut(), /* void *security */
                0,               /* unsigned stack_size */
                start as *mut c_void,
                arg,
                0, /* unsigned initflag */
                ptr::null_mut(),
            ) as pthread_t; /* unsigned *thrdaddr */
            if thread.is_null() {
                return 1;
            }
            const THREAD_PRIORITY_ABOVE_NORMAL: c_int = 1;
            SetThreadPriority(*thread, THREAD_PRIORITY_ABOVE_NORMAL);
            0
        }
    }

    #[cfg(target_os = "windows")]
    const INFINITE: u32 = 0xFFFFFFFF;

    #[cfg(target_os = "windows")]
    const WAIT_OBJECT_0: u32 = 0x0;

    #[cfg(target_os = "windows")]
    // TODO(cpitrat): unsafe can be removed?
    pub unsafe fn pthread_join(thread: pthread_t, value_ptr: *mut c_void) -> c_int {
        unsafe {
            (WaitForSingleObject(thread, INFINITE) != WAIT_OBJECT_0 || CloseHandle(thread) == 0)
                as c_int
        }
    }

    /// Mutex
    #[cfg(target_os = "windows")]
    // TODO(cpitrat): unsafe can be removed?
    pub unsafe fn pthread_mutex_init(
        mutex: *mut pthread_mutex_t,
        _mutexattr: *mut c_void,
    ) -> c_int {
        unsafe {
            InitializeSRWLock(mutex);
            0
        }
    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_mutex_lock(mutex: *mut pthread_mutex_t) -> c_int {
        unsafe {
            AcquireSRWLockExclusive(mutex);
        }
        0
    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_mutex_unlock(mutex: *mut pthread_mutex_t) -> c_int {
        unsafe {
            ReleaseSRWLockExclusive(mutex);
        }
        0
    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_mutex_destroy(mutex: *mut pthread_mutex_t) -> c_int {
        let _ = mutex;
        0
    }

    /// Condition
    #[cfg(target_os = "windows")]
    // TODO(cpitrat): unsafe can be removed?
    pub unsafe fn pthread_cond_destroy(condition: *mut pthread_cond_t) -> c_int {
        unsafe {
            let _ = condition;
            0
        }
    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_cond_init(
        condition: *mut pthread_cond_t,
        _cond_attr: *mut c_void,
    ) -> c_int {
        unsafe {
            InitializeConditionVariable(condition);
        }
        0
    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_cond_signal(condition: *mut pthread_cond_t) -> c_int {
        unsafe {
            WakeConditionVariable(condition);
        }
        0
    }

    #[cfg(target_os = "windows")]
    pub unsafe fn pthread_cond_wait(
        condition: *mut pthread_cond_t,
        mutex: *mut pthread_mutex_t,
    ) -> c_int {
        unsafe {
            let ok = SleepConditionVariableSRW(condition, mutex, INFINITE, 0);
            (ok == 0) as c_int
        }
    }

    //------------------------------------------------------------------------------

    pub extern "C" fn thread_loop(ptr: *mut c_void) -> *mut c_void {
        unsafe {
            let worker = ptr as *mut WebPWorker;
            let worker_impl = (*worker).implementation as *mut WebPWorkerImpl;
            let mut done = false;
            while !done {
                pthread_mutex_lock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                while ((*worker).status == WebPWorkerStatus::Ok) {
                    // wait in idling mode
                    pthread_cond_wait(
                        &mut (*worker_impl).condition as *mut pthread_cond_t,
                        &mut (*worker_impl).mutex as *mut pthread_mutex_t,
                    );
                }
                if ((*worker).status == WebPWorkerStatus::Work) {
                    ((*WebPGetWorkerInterface()).execute.expect("execute hook must be set"))(
                        worker,
                    );
                    (*worker).status = WebPWorkerStatus::Ok;
                } else if (*worker).status == WebPWorkerStatus::NotOk {
                    // finish the worker
                    done = true;
                }
                // signal to the main thread that we're done (for Sync())
                // Note the associated mutex does not need to be held when signaling the
                // condition. Unlocking the mutex first may improve performance in some
                // implementations, avoiding the case where the waiting thread can't
                // reacquire the mutex when woken.
                pthread_mutex_unlock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                pthread_cond_signal(&mut (*worker_impl).condition as *mut pthread_cond_t);
            }
        }

        ptr::null_mut() as *mut c_void
    }

    /// main thread state control
    pub unsafe fn change_state(worker: *mut WebPWorker, new_status: WebPWorkerStatus) {
        unsafe {
            // No-op when attempting to change state on a thread that didn't come up.
            // Checking 'status' without acquiring the lock first would result in a data
            // race.
            let worker_impl = (*worker).implementation as *mut WebPWorkerImpl;
            if worker_impl.is_null() {
                return;
            }

            pthread_mutex_lock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
            if ((*worker).status >= WebPWorkerStatus::Ok) {
                // wait for the worker to finish
                while ((*worker).status != WebPWorkerStatus::Ok) {
                    pthread_cond_wait(
                        &mut (*worker_impl).condition as *mut pthread_cond_t,
                        &mut (*worker_impl).mutex as *mut pthread_mutex_t,
                    );
                }
                // assign new status and release the working thread if needed
                if (new_status != WebPWorkerStatus::Ok) {
                    (*worker).status = new_status;
                    // Note the associated mutex does not need to be held when signaling the
                    // condition. Unlocking the mutex first may improve performance in some
                    // implementations, avoiding the case where the waiting thread can't
                    // reacquire the mutex when woken.
                    pthread_mutex_unlock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                    pthread_cond_signal(&mut (*worker_impl).condition as *mut pthread_cond_t);
                    return;
                }
            }
            pthread_mutex_unlock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
        }
    }
}

#[cfg(feature = "webp_use_thread")]
use use_thread::*;

//------------------------------------------------------------------------------

unsafe extern "C" fn init(worker: *mut WebPWorker) {
    // SAFETY: `worker` is a valid, writable `*mut WebPWorker` per the C API contract.
    unsafe {
        ptr::write(worker, WebPWorker::default());
    }
}

#[must_use]
unsafe extern "C" fn sync(worker: *mut WebPWorker) -> c_int {
    unsafe {
        #[cfg(feature = "webp_use_thread")]
        {
            change_state(worker, WebPWorkerStatus::Ok);
        }
        debug_assert!((*worker).status <= WebPWorkerStatus::Ok);

        if (*worker).had_error != 0 {
            0
        } else {
            1
        }
    }
}

#[must_use]
unsafe extern "C" fn reset(worker: *mut WebPWorker) -> c_int {
    unsafe {
        #[inline(always)]
        unsafe fn goto_error(worker: *mut WebPWorker) -> c_int {
            unsafe {
                WebPSafeFree((*worker).implementation as *mut c_void);
                (*worker).implementation = ptr::null_mut();
            }
            0
        }

        let mut ok = 1;
        (*worker).had_error = 0;
        if (*worker).status < WebPWorkerStatus::Ok {
            #[cfg(feature = "webp_use_thread")]
            {
                let worker_impl =
                    WebPSafeCalloc(1, size_of::<WebPWorkerImpl>()) as *mut WebPWorkerImpl;
                (*worker).implementation = worker_impl as *mut c_void;
                if worker_impl.is_null() {
                    return 0;
                }
                if (pthread_mutex_init(
                    &mut (*worker_impl).mutex as *mut pthread_mutex_t,
                    ptr::null_mut(),
                ) != 0)
                {
                    return goto_error(worker);
                }
                if (pthread_cond_init(
                    &mut (*worker_impl).condition as *mut pthread_cond_t,
                    ptr::null_mut(),
                ) != 0)
                {
                    pthread_mutex_destroy(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                    return goto_error(worker);
                }
                pthread_mutex_lock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                ok = if pthread_create(
                    &mut (*worker_impl).thread as *mut pthread_t,
                    ptr::null_mut(),
                    thread_loop,
                    worker as *mut c_void,
                ) == 0
                {
                    1
                } else {
                    0
                };
                if (ok != 0) {
                    (*worker).status = WebPWorkerStatus::Ok;
                }
                pthread_mutex_unlock(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                if (ok == 0) {
                    pthread_mutex_destroy(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                    pthread_cond_destroy(&mut (*worker_impl).condition as *mut pthread_cond_t);
                    return goto_error(worker);
                }
            }
            #[cfg(not(feature = "webp_use_thread"))]
            {
                (*worker).status = WebPWorkerStatus::Ok;
            }
        } else if ((*worker).status > WebPWorkerStatus::Ok) {
            ok = sync(worker);
        }
        debug_assert!(ok == 0 || ((*worker).status == WebPWorkerStatus::Ok));
        ok
    }
}

unsafe extern "C" fn execute(worker: *mut WebPWorker) {
    unsafe {
        if (*worker).hook.is_some() {
            (*worker).had_error |=
                if ((*worker).hook.expect("hook must be set"))((*worker).data1, (*worker).data2)
                    == 0
                {
                    1
                } else {
                    0
                };
        }
    }
}

unsafe extern "C" fn launch(worker: *mut WebPWorker) {
    unsafe {
        #[cfg(feature = "webp_use_thread")]
        {
            change_state(worker, WebPWorkerStatus::Work);
        }
        #[cfg(not(feature = "webp_use_thread"))]
        {
            execute(worker);
        }
    }
}

unsafe extern "C" fn end(worker: *mut WebPWorker) {
    unsafe {
        #[cfg(feature = "webp_use_thread")]
        {
            if !(*worker).implementation.is_null() {
                let worker_impl = (*worker).implementation as *mut WebPWorkerImpl;
                change_state(worker, WebPWorkerStatus::NotOk);
                pthread_join((*worker_impl).thread, ptr::null_mut());
                pthread_mutex_destroy(&mut (*worker_impl).mutex as *mut pthread_mutex_t);
                pthread_cond_destroy(&mut (*worker_impl).condition as *mut pthread_cond_t);
                WebPSafeFree(worker_impl as *mut c_void);
                (*worker).implementation = ptr::null_mut();
            }
        }
        #[cfg(not(feature = "webp_use_thread"))]
        {
            (*worker).status = WebPWorkerStatus::NotOk;
            debug_assert!((*worker).implementation.is_null());
        }
        debug_assert!((*worker).status == WebPWorkerStatus::NotOk);
    }
}

//------------------------------------------------------------------------------

static mut G_WORKER_INTERFACE: WebPWorkerInterface = WebPWorkerInterface {
    init: Some(init),
    reset: Some(reset),
    sync: Some(sync),
    launch: Some(launch),
    execute: Some(execute),
    end: Some(end),
};

/// Install a new set of threading functions, overriding the defaults. This
/// should be done before any workers are started, i.e., before any encoding or
/// decoding takes place. The contents of the interface struct are copied, it
/// is safe to free the corresponding memory after this call. This function is
/// not thread-safe. Return false in case of invalid pointer or methods.
#[unsafe(export_name = prefix!(WebPSetWorkerInterface))]
#[must_use]
pub unsafe extern "C" fn WebPSetWorkerInterface(winterface: *const WebPWorkerInterface) -> c_int {
    unsafe {
        if (winterface.is_null()
            || (*winterface).init.is_none()
            || (*winterface).reset.is_none()
            || (*winterface).sync.is_none()
            || (*winterface).launch.is_none()
            || (*winterface).execute.is_none()
            || (*winterface).end.is_none())
        {
            0
        } else {
            G_WORKER_INTERFACE = (*winterface).clone();
            1
        }
    }
}

/// Retrieve the currently set thread worker interface.
///
/// The returned pointer is non-null, aligned, and valid for `'static`. Reads through it
/// must not race with `WebPSetWorkerInterface`, which overwrites the interface in place.
#[unsafe(export_name = prefix!(WebPGetWorkerInterface))]
pub extern "C" fn WebPGetWorkerInterface() -> *const WebPWorkerInterface {
    &raw const G_WORKER_INTERFACE
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::thread_utils::*;
    use googletest::prelude::*;
    use libc::{c_int, c_void};
    use std::ptr;
    use std::sync::RwLock;

    // Because some tests are modifying the WebPSetWorkerInterface, they can break other tests if
    // run concurrently.
    // So tests must take this lock to avoid flakiness.
    static WORKER_INTERFACE_LOCK: RwLock<()> = RwLock::new(());

    extern "C" fn dummy_hook_success(_data1: *mut c_void, _data2: *mut c_void) -> c_int {
        1
    }

    extern "C" fn dummy_hook_fail(_data1: *mut c_void, _data2: *mut c_void) -> c_int {
        0
    }

    extern "C" fn set_data_hook(data1: *mut c_void, data2: *mut c_void) -> c_int {
        unsafe {
            *(data1 as *mut i32) = *(data2 as *const i32);
        }
        1
    }

    #[gtest]
    fn test_init() -> Result<()> {
        let lock = WORKER_INTERFACE_LOCK.read().unwrap();
        let interface = WebPGetWorkerInterface();
        verify_false!(interface.is_null())?;
        let mut worker: WebPWorker = unsafe { std::mem::zeroed() };
        // Set some fields to non-zero to ensure Init zeros them out and sets status.
        worker.status = WebPWorkerStatus::Work;
        worker.had_error = 1;
        worker.hook = Some(dummy_hook_success);
        let mut dummy_data: i32 = 0;
        worker.data1 = &mut dummy_data as *mut _ as *mut c_void;

        unsafe { ((*interface).init.expect("init hook must be set"))(&mut worker) };

        verify_eq!(worker.status, WebPWorkerStatus::NotOk)?;
        verify_true!(worker.implementation.is_null())?;
        verify_true!(worker.hook.is_none())?;
        verify_true!(worker.data1.is_null())?;
        verify_true!(worker.data2.is_null())?;
        verify_eq!(worker.had_error, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_reset_end() -> Result<()> {
        let lock = WORKER_INTERFACE_LOCK.read().unwrap();
        let interface = WebPGetWorkerInterface();
        verify_false!(interface.is_null())?;
        let mut worker: WebPWorker = unsafe { std::mem::zeroed() };
        unsafe { ((*interface).init.expect("init hook must be set"))(&mut worker) };
        verify_eq!(worker.status, WebPWorkerStatus::NotOk)?;

        // First reset, should succeed and change status to OK
        let result = unsafe { ((*interface).reset.expect("reset hook must be set"))(&mut worker) };
        verify_eq!(result, 1)?;
        verify_eq!(worker.status, WebPWorkerStatus::Ok)?;
        verify_eq!(worker.implementation.is_null(), !cfg!(feature = "webp_use_thread"))?;

        // Call end to clean up
        unsafe { ((*interface).end.expect("end hook must be set"))(&mut worker) };
        verify_eq!(worker.status, WebPWorkerStatus::NotOk)?;
        verify_true!(worker.implementation.is_null())?;
        Ok(())
    }

    #[gtest]
    fn test_execute() -> Result<()> {
        let lock = WORKER_INTERFACE_LOCK.read().unwrap();
        let interface = WebPGetWorkerInterface();
        verify_false!(interface.is_null())?;
        let mut worker: WebPWorker = unsafe { std::mem::zeroed() };
        unsafe { ((*interface).init.expect("init hook must be set"))(&mut worker) };
        // Execute shouldn't do anything on a non-OK worker.
        // We can't really test this without side-effects, but at least it shouldn't crash.
        unsafe { ((*interface).execute.expect("execute hook must be set"))(&mut worker) };

        // Reset to get it to a usable state.
        let reset_result =
            unsafe { ((*interface).reset.expect("reset hook must be set"))(&mut worker) };
        verify_eq!(reset_result, 1)?;

        worker.hook = Some(dummy_hook_success);
        unsafe { ((*interface).execute.expect("execute hook must be set"))(&mut worker) };
        verify_eq!(worker.had_error, 0)?;

        worker.hook = Some(dummy_hook_fail);
        unsafe { ((*interface).execute.expect("execute hook must be set"))(&mut worker) };
        verify_eq!(worker.had_error, 1)?;

        // had_error is sticky, it is or'd.
        worker.hook = Some(dummy_hook_success);
        unsafe { ((*interface).execute.expect("execute hook must be set"))(&mut worker) };
        verify_eq!(worker.had_error, 1)?;

        // with no hook, had_error should not change
        worker.had_error = 0;
        worker.hook = None;
        unsafe { ((*interface).execute.expect("execute hook must be set"))(&mut worker) };
        verify_eq!(worker.had_error, 0)?;

        unsafe { ((*interface).end.expect("end hook must be set"))(&mut worker) };
        Ok(())
    }

    #[gtest]
    fn test_launch_sync_success() -> Result<()> {
        let lock = WORKER_INTERFACE_LOCK.read().unwrap();
        let interface = WebPGetWorkerInterface();
        verify_false!(interface.is_null())?;
        let mut worker: WebPWorker = unsafe { std::mem::zeroed() };
        unsafe { ((*interface).init.expect("init hook must be set"))(&mut worker) };
        let reset_result =
            unsafe { ((*interface).reset.expect("reset hook must be set"))(&mut worker) };
        verify_eq!(reset_result, 1)?;

        let mut data = 0i32;
        let expected_data = 123i32;
        worker.hook = Some(set_data_hook);
        worker.data1 = &mut data as *mut i32 as *mut c_void;
        worker.data2 = &expected_data as *const i32 as *mut c_void;

        unsafe { ((*interface).launch.expect("launch hook must be set"))(&mut worker) };
        // After launch, status is WORK. Sync will wait for it to be OK.
        let sync_result =
            unsafe { ((*interface).sync.expect("sync hook must be set"))(&mut worker) };
        verify_eq!(sync_result, 1)?; // no error
        verify_eq!(data, expected_data)?;
        verify_eq!(worker.had_error, 0)?;
        verify_eq!(worker.status, WebPWorkerStatus::Ok)?;

        unsafe { ((*interface).end.expect("end hook must be set"))(&mut worker) };
        Ok(())
    }

    #[gtest]
    fn test_launch_sync_fail() -> Result<()> {
        let lock = WORKER_INTERFACE_LOCK.read().unwrap();
        let interface = WebPGetWorkerInterface();
        verify_false!(interface.is_null())?;
        let mut worker: WebPWorker = unsafe { std::mem::zeroed() };
        unsafe { ((*interface).init.expect("init hook must be set"))(&mut worker) };
        let reset_result =
            unsafe { ((*interface).reset.expect("reset hook must be set"))(&mut worker) };
        verify_eq!(reset_result, 1)?;

        worker.hook = Some(dummy_hook_fail);

        unsafe { ((*interface).launch.expect("launch hook must be set"))(&mut worker) };

        let sync_result =
            unsafe { ((*interface).sync.expect("sync hook must be set"))(&mut worker) };
        verify_eq!(sync_result, 0)?; // error reported by sync
        verify_eq!(worker.had_error, 1)?;
        verify_eq!(worker.status, WebPWorkerStatus::Ok)?;

        unsafe { ((*interface).end.expect("end hook must be set"))(&mut worker) };
        Ok(())
    }

    #[gtest]
    fn test_set_worker_interface() -> Result<()> {
        let lock = WORKER_INTERFACE_LOCK.write().unwrap();
        // extern "C" functions for the dummy interface
        unsafe extern "C" fn dummy_init(worker: *mut WebPWorker) {
            if !worker.is_null() {
                // SAFETY: worker is verified non-null and points to the test's live WebPWorker.
                unsafe { (*worker).had_error = 100 };
            }
        }
        unsafe extern "C" fn dummy_reset(_worker: *mut WebPWorker) -> c_int {
            101
        }
        unsafe extern "C" fn dummy_sync(_worker: *mut WebPWorker) -> c_int {
            102
        }
        unsafe extern "C" fn dummy_launch(worker: *mut WebPWorker) {
            if !worker.is_null() {
                // SAFETY: worker is verified non-null and points to the test's live WebPWorker.
                unsafe { (*worker).had_error = 103 };
            }
        }
        unsafe extern "C" fn dummy_execute(worker: *mut WebPWorker) {
            if !worker.is_null() {
                // SAFETY: worker is verified non-null and points to the test's live WebPWorker.
                unsafe { (*worker).had_error = 104 };
            }
        }
        unsafe extern "C" fn dummy_end(worker: *mut WebPWorker) {
            if !worker.is_null() {
                // SAFETY: worker is verified non-null and points to the test's live WebPWorker.
                unsafe { (*worker).had_error = 105 };
            }
        }

        let original_interface_ptr = WebPGetWorkerInterface();
        verify_false!(original_interface_ptr.is_null())?;
        let original_interface = unsafe { (*original_interface_ptr).clone() };

        struct WorkerInterfaceGuard(WebPWorkerInterface);
        impl Drop for WorkerInterfaceGuard {
            fn drop(&mut self) {
                // SAFETY: Restoring the valid original worker interface.
                unsafe {
                    let _ = WebPSetWorkerInterface(&self.0);
                }
            }
        }
        let _guard = WorkerInterfaceGuard(original_interface.clone());

        let dummy_interface = WebPWorkerInterface {
            init: Some(dummy_init),
            reset: Some(dummy_reset),
            sync: Some(dummy_sync),
            launch: Some(dummy_launch),
            execute: Some(dummy_execute),
            end: Some(dummy_end),
        };

        // Test setting a valid interface
        verify_eq!(unsafe { WebPSetWorkerInterface(&dummy_interface) }, 1)?;

        let new_interface = unsafe { &*WebPGetWorkerInterface() };
        let mut test_worker = WebPWorker::default();

        let Some(init) = new_interface.init else {
            return fail!("new_interface.init should be Some");
        };
        unsafe { init(&mut test_worker) };
        verify_eq!(test_worker.had_error, 100)?;

        let Some(reset) = new_interface.reset else {
            return fail!("new_interface.reset should be Some");
        };
        verify_eq!(unsafe { reset(&mut test_worker) }, 101)?;

        let Some(sync) = new_interface.sync else {
            return fail!("new_interface.sync should be Some");
        };
        verify_eq!(unsafe { sync(&mut test_worker) }, 102)?;

        let Some(launch) = new_interface.launch else {
            return fail!("new_interface.launch should be Some");
        };
        unsafe { launch(&mut test_worker) };
        verify_eq!(test_worker.had_error, 103)?;

        let Some(execute) = new_interface.execute else {
            return fail!("new_interface.execute should be Some");
        };
        unsafe { execute(&mut test_worker) };
        verify_eq!(test_worker.had_error, 104)?;

        let Some(end) = new_interface.end else {
            return fail!("new_interface.end should be Some");
        };
        unsafe { end(&mut test_worker) };
        verify_eq!(test_worker.had_error, 105)?;

        // Test setting a null interface pointer
        verify_eq!(unsafe { WebPSetWorkerInterface(ptr::null()) }, 0)?;

        // Test setting an interface with a null function pointer for each field.
        let mut iface_with_null = dummy_interface.clone();
        iface_with_null.init = None;
        verify_eq!(unsafe { WebPSetWorkerInterface(&iface_with_null) }, 0)?;

        iface_with_null = dummy_interface.clone();
        iface_with_null.reset = None;
        verify_eq!(unsafe { WebPSetWorkerInterface(&iface_with_null) }, 0)?;

        iface_with_null = dummy_interface.clone();
        iface_with_null.sync = None;
        verify_eq!(unsafe { WebPSetWorkerInterface(&iface_with_null) }, 0)?;

        iface_with_null = dummy_interface.clone();
        iface_with_null.launch = None;
        verify_eq!(unsafe { WebPSetWorkerInterface(&iface_with_null) }, 0)?;

        iface_with_null = dummy_interface.clone();
        iface_with_null.execute = None;
        verify_eq!(unsafe { WebPSetWorkerInterface(&iface_with_null) }, 0)?;

        iface_with_null = dummy_interface.clone();
        iface_with_null.end = None;
        verify_eq!(unsafe { WebPSetWorkerInterface(&iface_with_null) }, 0)?;

        // Restore original interface to not affect other tests
        verify_eq!(unsafe { WebPSetWorkerInterface(&original_interface) }, 1)?;
        let restored_interface = unsafe { &*WebPGetWorkerInterface() };
        let mut restored_worker = WebPWorker::default();
        restored_worker.had_error = 999;
        let Some(init) = restored_interface.init else {
            return fail!("restored_interface.init should be Some");
        };
        unsafe { init(&mut restored_worker) };
        // Original init resets had_error to 0 (dummy_init would set it to 100).
        verify_eq!(restored_worker.had_error, 0)?;
        verify_eq!(restored_worker.status, WebPWorkerStatus::NotOk)?;

        let Some(reset) = restored_interface.reset else {
            return fail!("restored_interface.reset should be Some");
        };
        verify_eq!(unsafe { reset(&mut restored_worker) }, 1)?;

        let Some(end) = restored_interface.end else {
            return fail!("restored_interface.end should be Some");
        };
        unsafe { end(&mut restored_worker) };
        verify_eq!(restored_worker.status, WebPWorkerStatus::NotOk)?;

        Ok(())
    }
}
