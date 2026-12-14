// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Misc. common utility functions

use crate::webp::encode::WebPPicture;
use libc::{c_int, c_void, free, memcpy, size_t};
use std::{
    alloc::{alloc, alloc_zeroed, dealloc, Layout},
    mem, ptr,
};

#[cfg(feature = "print_mem_info")]
use libc::{abort, atexit};

#[cfg(all(
    feature = "print_mem_info",
    any(feature = "malloc_fail_at", feature = "malloc_limit")
))]
use std::env;

//------------------------------------------------------------------------------
// Memory allocation

/// This is the maximum memory amount that libwebp will ever try to allocate.
pub const WEBP_MAX_ALLOCABLE_MEMORY: u64 = if cfg!(feature = "webp_max_allocable_memory_53m") {
    53_000_000 // 53 MB
} else if cfg!(target_pointer_width = "64") {
    1u64 << 34 // 16 GiB
} else {
    // For 32-bit targets, this value is kept below i32::MAX (to avoid valgrind warnings).
    (1u64 << 31) - (1 << 16)
};

/// Returns false if the u64 value cannot be represented by a size_t,
/// indicating an overflow would occur.
#[inline(always)]
#[must_use]
pub fn check_size_overflow(size: u64) -> bool {
    size_t::try_from(size).is_ok()
}

/// Fallibly allocates a `Vec<T>` of length `n` filled with `val`, returning `None` if the size
/// exceeds `WEBP_MAX_ALLOCABLE_MEMORY` / active allocation limits or on OOM.
#[inline]
pub fn try_vec_filled<T: Clone>(n: usize, val: T) -> Option<Vec<T>> {
    if !check_size_arguments_overflow(n as u64, mem::size_of::<T>()) {
        return None;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    v.resize(n, val);
    Some(v)
}

// If PRINT_MEM_INFO is defined, extra info (like total memory used, number of
// alloc/free etc) is printed. For debugging/tuning purpose only (it's slow,
// and not multi-thread safe!).
// An interesting alternative is valgrind's 'massif' tool:
//    https://valgrind.org/docs/manual/ms-manual.html
// Here is an example command line:
/*    valgrind --tool=massif --massif-out-file=massif.out \
               --stacks=yes --alloc-fn=webp_safe_malloc --alloc-fn=webp_safe_calloc
      ms_print massif.out
*/
// In addition:
// * if PRINT_MEM_TRAFFIC is defined, all the details of the malloc/free cycles are printed.
// * if MALLOC_FAIL_AT is defined, the global environment variable $MALLOC_FAIL_AT is used to
//   simulate a memory error when calloc or malloc is called for the nth time. Example usage: export
//   MALLOC_FAIL_AT=50 && ./examples/cwebp input.png
// * if MALLOC_LIMIT is defined, the global environment variable $MALLOC_LIMIT sets the maximum
//   amount of memory (in bytes) made available to libwebp. This can be used to emulate environment
//   with very limited memory. Example: export MALLOC_LIMIT=64000000 && ./examples/dwebp
//   picture.webp

//------------------------------------------------------------------------------
// Checked memory allocation

// TODO(b/433219009): These variables are unused when the PRINT_MEM_INFO
// feature is disabled and should be conditionally compiled.
static mut NUM_MALLOC_CALLS: c_int = 0;
static mut NUM_CALLOC_CALLS: c_int = 0;
static mut NUM_FREE_CALLS: c_int = 0;

#[cfg(feature = "print_mem_info")]
static mut COUNTDOWN_TO_FAIL: c_int = 0; // 0 = off

#[cfg(feature = "print_mem_info")]
#[repr(C)]
pub struct MemBlock {
    pub ptr: *mut c_void,
    pub size: size_t,
    pub next: *mut MemBlock,
}

#[cfg(feature = "print_mem_info")]
static mut ALL_BLOCKS: *mut MemBlock = ptr::null_mut();

#[cfg(feature = "print_mem_info")]
static mut TOTAL_MEM: size_t = 0;

#[cfg(feature = "print_mem_info")]
static mut TOTAL_MEM_ALLOCATED: size_t = 0;

#[cfg(feature = "print_mem_info")]
static mut HIGH_WATER_MARK: size_t = 0;

#[cfg(feature = "print_mem_info")]
static mut MEM_LIMIT: size_t = 0;

#[cfg(feature = "print_mem_info")]
static mut EXIT_REGISTERED: bool = false;

#[cfg(feature = "print_mem_info")]
pub fn print_mem_info() {
    eprintln!("\nMEMORY INFO:");
    unsafe {
        eprintln!("num calls to: malloc = {:4}", NUM_MALLOC_CALLS);
        eprintln!("              calloc = {:4}", NUM_CALLOC_CALLS);
        eprintln!("              free   = {:4}", NUM_FREE_CALLS);
        eprintln!("total_mem: {}", TOTAL_MEM as u32);
        eprintln!("total_mem allocated: {}", TOTAL_MEM_ALLOCATED as u32);
        eprintln!("high-water mark: {}", HIGH_WATER_MARK as u32);
        while !ALL_BLOCKS.is_null() {
            let b: *mut MemBlock = ALL_BLOCKS;
            ALL_BLOCKS = (*b).next;
            free(b as *mut c_void);
        }
    }
}

#[cfg(feature = "print_mem_info")]
pub fn increment(v: *mut c_int) {
    if unsafe { !EXIT_REGISTERED } {
        #[cfg(feature = "malloc_fail_at")]
        {
            if let Ok(malloc_fail_at_str) = env::var("MALLOC_FAIL_AT") {
                if !malloc_fail_at_str.is_empty() {
                    if let Ok(malloc_fail_at) = malloc_fail_at_str.parse::<i32>() {
                        unsafe {
                            COUNTDOWN_TO_FAIL = malloc_fail_at;
                        }
                    }
                }
            }
        }

        #[cfg(feature = "malloc_limit")]
        {
            if let Ok(malloc_limit_str) = env::var("MALLOC_LIMIT") {
                if let Ok(limit) = malloc_limit_str.parse::<size_t>() {
                    // TODO(b/433219009): Figure out how to expose this as a
                    // user-configurable usize variable in the Blaze build.
                    if limit > 1 {
                        unsafe {
                            MEM_LIMIT = limit;
                        }
                    }
                }
            }
        }

        unsafe {
            atexit(print_mem_info);
            EXIT_REGISTERED = true;
        }
    }
    unsafe {
        *v += 1;
    }
}

#[cfg(feature = "print_mem_info")]
fn add_mem(mem_ptr: *mut c_void, size: size_t) {
    if !mem_ptr.is_null() {
        let b: *mut MemBlock = {
            let mem_block_ptr = unsafe { alloc(Layout::new::<MemBlock>()) };
            if mem_block_ptr.is_null() {
                eprintln!("Memory allocation for MemBlock failed! Exiting.");
                unsafe { abort() };
            }
            mem_block_ptr as *mut MemBlock
        };

        unsafe {
            (*b).next = ALL_BLOCKS;
            ALL_BLOCKS = b as *mut MemBlock;

            (*b).ptr = mem_ptr;
            (*b).size = size;

            TOTAL_MEM += size;
            TOTAL_MEM_ALLOCATED += size;
        }

        if cfg!(feature = "print_mem_info") {
            if cfg!(feature = "malloc_fail_at") {
                unsafe {
                    eprintln!(
                        "fail-count: {:5} [mem={}]",
                        NUM_MALLOC_CALLS + NUM_CALLOC_CALLS,
                        TOTAL_MEM as u32,
                    );
                }
            } else {
                unsafe {
                    eprintln!("Mem: {} (+{})", TOTAL_MEM as u32, size as u32);
                }
            }
        }

        unsafe {
            if TOTAL_MEM > HIGH_WATER_MARK {
                HIGH_WATER_MARK = TOTAL_MEM;
            }
        }
    }
}

#[cfg(feature = "print_mem_info")]
pub fn sub_mem(mem_ptr: *mut c_void) {
    if !mem_ptr.is_null() {
        let mut b: *mut *mut MemBlock = &raw mut ALL_BLOCKS;
        // Inefficient search, but that's just for debugging.
        unsafe {
            while *b != ptr::null_mut() && (**b).ptr != mem_ptr {
                b = &mut (**b).next
            }

            if *b == ptr::null_mut() {
                eprintln!("Invalid pointer free! ({:p})", mem_ptr);
                abort();
            }

            let block: *mut MemBlock = *b;

            *b = (*block).next;
            TOTAL_MEM -= (*block).size;

            #[cfg(feature = "print_mem_traffic")]
            eprintln!("Mem: {} (-{})", TOTAL_MEM as u32, (*block).size as u32);

            let layout =
                Layout::from_size_align_unchecked((*block).size, mem::align_of::<MemBlock>());

            dealloc(block as *mut u8, layout);
        }
    }
}

#[cfg(not(feature = "print_mem_info"))]
pub fn increment(_v: *mut c_int) {}

#[cfg(not(feature = "print_mem_info"))]
fn add_mem(_ptr: *mut c_void, _size: size_t) {}

#[cfg(not(feature = "print_mem_info"))]
pub fn sub_mem(_ptr: *mut c_void) {}

/// Returns 0 in case of overflow of nmemb * size.
#[must_use]
pub fn check_size_arguments_overflow(nmemb: u64, size: size_t) -> bool {
    let Some(total_size) = nmemb.checked_mul(size as u64) else {
        return false;
    };

    if nmemb == 0 {
        return true;
    }
    if size as u64 > WEBP_MAX_ALLOCABLE_MEMORY / nmemb as u64 {
        return false;
    }
    if !check_size_overflow(total_size) {
        return false;
    }

    #[cfg(feature = "print_mem_info")]
    {
        #[cfg(feature = "malloc_fail_at")]
        {
            unsafe {
                if COUNTDOWN_TO_FAIL > 0 {
                    COUNTDOWN_TO_FAIL -= 1;
                    if COUNTDOWN_TO_FAIL == 0 {
                        return false; // fake fail!
                    }
                }
            }
        }
        #[cfg(feature = "malloc_limit")]
        {
            unsafe {
                if MEM_LIMIT > 0 {
                    let Some(new_total_mem) = total_size.checked_add(TOTAL_MEM as u64) else {
                        return false;
                    };

                    if !check_size_overflow(new_total_mem)
                        || new_total_mem
                            > MEM_LIMIT
                                .try_into()
                                .expect("MEM_LIMIT overflow: {new_total_mem} doesn't fit in u64")
                    {
                        return false; // fake fail!
                    }
                }
            }
        }
    }

    true
}

/// size-checking safe malloc/calloc: verify that the requested size is not too
/// large, or return NULL. You don't need to call these for constructs like
/// malloc(sizeof(foo)), but only if there's picture-dependent size involved
/// somewhere (like: malloc(num_pixels * sizeof(*something))). That's why this
/// safe malloc() borrows the signature from calloc(), pointing at the dangerous
/// underlying multiply involved.
///
/// # Safety-usable invariant
///
/// Any non-null pointer returned by `WebPSafeMalloc(nmemb, size)` points to an
/// exclusively owned, live, writable allocation of `nmemb * size` bytes (with
/// `nmemb > 0`, `size > 0`, and `nmemb * size <= isize::MAX` without overflow),
/// aligned to at least `align_of::<u64>()`, `align_of::<f64>()`, and
/// `align_of::<*const ()>()`.
#[must_use]
pub fn WebPSafeMalloc(nmemb: u64, size: size_t) -> *mut c_void {
    webp_safe_malloc(nmemb, size)
}

/// Over-approximation of C's `max_align_t`: a type whose alignment is at least
/// as strict as `max_align_t` on every target, and possibly stricter. We define
/// it here because `libc::max_align_t` is not available on all targets (notably
/// 32-bit ARM Android and `windows-msvc`).
///
/// Over-approximating is the safe direction for `ALLOC_ALIGN`, which
/// `webp_safe_malloc` passes to `std::alloc::alloc` when allocating buffers for
/// C callers. Requesting a stricter alignment than `max_align_t` merely
/// over-aligns the allocation, whereas requesting a weaker alignment could
/// return a pointer misaligned for a C type. (By contrast, code that wraps C
/// `malloc` and checks whether `malloc` satisfies a requested `Layout` must
/// not over-approximate `max_align_t`.)
///
/// The union combines `f64`, `u64`, `*const ()`, and `u128`. Including `u128`
/// raises the alignment to 16 bytes on targets whose C ABI gives `long double`
/// or `__int128` 16-byte alignment; leaving `u128` enabled on 32-bit targets as
/// well is what makes this an over-approximation where C's `max_align_t` is
/// only 8-byte aligned.
#[repr(C)]
union MaxAlign {
    _f64: f64,
    // On aarch64 Apple targets `long double` is just `double`, so C's
    // `max_align_t` is 8-byte aligned; leaving `u128` out keeps the union
    // equal to it rather than above it. Other Apple targets are unaffected:
    // x86_64 has a 16-byte aligned `max_align_t` from x87 `long double`.
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64")))]
    _u128: u128,
    _u64: u64,
    _ptr: *const (),
}

/// Alignment of the blocks handed out by `webp_safe_malloc`/`webp_safe_calloc`.
///
/// These mimic C `malloc`, whose result callers may use to store any type, so
/// the blocks must be aligned for every fundamental type: at least
/// `max_align_t`, see `MaxAlign`.
const ALLOC_ALIGN: usize = mem::align_of::<MaxAlign>();

#[must_use]
pub fn webp_safe_malloc(nmemb: u64, size: size_t) -> *mut c_void {
    increment(&raw mut NUM_MALLOC_CALLS);

    if !check_size_arguments_overflow(nmemb, size) {
        return ptr::null_mut();
    }
    if nmemb == 0 || size == 0 {
        return ptr::null_mut();
    }
    debug_assert!(nmemb as size_t * size > 0);

    let Ok(layout) = Layout::from_size_align(nmemb as size_t * size, ALLOC_ALIGN) else {
        return ptr::null_mut();
    };
    // SAFETY: `alloc` is undefined behavior for a zero-sized `layout`. The
    // `nmemb == 0 || size == 0` check above returns early, and
    // `check_size_arguments_overflow` rules out a wrapping product, so
    // `nmemb * size`, and therefore `layout`, has a non-zero size here.
    let ptr = unsafe { alloc(layout) };

    if ptr.is_null() {
        return ptr::null_mut();
    }

    let void_ptr = ptr as *mut c_void;

    add_mem(void_ptr, nmemb as size_t * size);

    void_ptr
}

/// Note that webp_safe_calloc() expects the second argument type to be 'size_t'
/// in order to favor the "calloc(num_foo, sizeof(foo))" pattern.
#[must_use]
pub fn WebPSafeCalloc(nmemb: u64, size: size_t) -> *mut c_void {
    webp_safe_calloc(nmemb, size)
}

/// # Safety-usable invariant
///
/// Any non-null pointer returned by `webp_safe_calloc(nmemb, size)` points to an
/// exclusively owned, live, zero-initialized, writable allocation of
/// `nmemb * size` bytes (with `nmemb > 0`, `size > 0`, and
/// `nmemb * size <= isize::MAX` without overflow), aligned to at least
/// `align_of::<u64>()`, `align_of::<f64>()`, and `align_of::<*const ()>()`.
#[must_use]
pub fn webp_safe_calloc(nmemb: u64, size: size_t) -> *mut c_void {
    increment(&raw mut NUM_CALLOC_CALLS);

    if !check_size_arguments_overflow(nmemb, size) {
        return ptr::null_mut();
    }
    if nmemb == 0 || size == 0 {
        return ptr::null_mut();
    }
    debug_assert!(nmemb as size_t * size > 0);

    let Ok(layout) = Layout::from_size_align(nmemb as size_t * size, ALLOC_ALIGN) else {
        return ptr::null_mut();
    };
    // SAFETY: `alloc_zeroed` is undefined behavior for a zero-sized `layout`.
    // The `nmemb == 0 || size == 0` check above returns early, and
    // `check_size_arguments_overflow` rules out a wrapping product, so
    // `nmemb * size`, and therefore `layout`, has a non-zero size here.
    let ptr = unsafe { alloc_zeroed(layout) };

    if ptr.is_null() {
        return ptr::null_mut();
    }

    let void_ptr = ptr as *mut c_void;

    add_mem(void_ptr, nmemb as size_t * size);

    void_ptr
}

/// Companion deallocation function to the above allocations.
#[unsafe(export_name = prefix!(WebPSafeFree))]
pub extern "C" fn WebPSafeFree(ptr: *mut c_void) {
    webp_safe_free(ptr)
}

pub fn webp_safe_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        increment(&raw mut NUM_FREE_CALLS);

        sub_mem(ptr);
    }
    unsafe {
        // TODO(b/433219009): Check if it's safe to allocate memory with alloc
        // and then deallocate it with free.
        free(ptr);
    }
}

// Public API functions

/// Allocates 'size' bytes of memory. Returns NULL upon error. Memory
/// must be deallocated by calling WebPFree(). This function is made available
/// by the core 'libwebp' library.
#[must_use]
#[unsafe(export_name = prefix!(WebPMalloc))]
pub extern "C" fn WebPMalloc(size: size_t) -> *mut c_void {
    WebPSafeMalloc(1, size)
}

/// Releases memory returned by the WebPDecode*() functions (from decode.h).
#[unsafe(export_name = prefix!(WebPFree))]
pub extern "C" fn WebPFree(ptr: *mut c_void) {
    WebPSafeFree(ptr);
}

//------------------------------------------------------------------------------
// Alignment

pub const WEBP_ALIGN_CST: usize = 31;

#[inline(always)]
pub fn webp_align<T>(ptr: *mut T) -> *mut T {
    ptr.map_addr(|addr| (addr + WEBP_ALIGN_CST) & !WEBP_ALIGN_CST)
}

pub trait WebPRawPtr {
    fn webp_addr(self) -> usize;
}

impl<P> WebPRawPtr for *const P {
    #[inline(always)]
    fn webp_addr(self) -> usize {
        self as usize
    }
}

impl<P> WebPRawPtr for *mut P {
    #[inline(always)]
    fn webp_addr(self) -> usize {
        self as usize
    }
}

/// Returns true if 'ptr' is aligned to the boundary required by 'T', and
/// false if size_of::<T>() is not a power of 2.
/// Note: 'T' should be a primitive scalar or pointer type whose alignment
/// requirement equals its size. Avoid passing aggregate struct types to this
/// function as size_of::<T>() may not equal its alignment requirement.
#[inline(always)]
pub fn webp_is_aligned<T>(ptr: impl WebPRawPtr) -> bool {
    (mem::size_of::<T>() & (mem::size_of::<T>() - 1)) == 0
        && (ptr.webp_addr() & (mem::size_of::<T>() - 1)) == 0
}

/// memcpy() is the safe way of moving potentially unaligned 32b memory.
///
/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 initialized bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn webp_mem_to_u32(ptr: *const u8) -> u32 {
    let mut a = 0;
    // SAFETY: Caller guarantees `ptr` points to at least 4 initialized bytes
    // within a single live allocation.
    unsafe { ptr::copy_nonoverlapping(ptr, &mut a as *mut u32 as *mut u8, mem::size_of::<u32>()) };
    a
}

/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 initialized bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn webp_mem_to_i32(ptr: *const u8) -> i32 {
    // The following leads to a logically incorrect value for the case where ptr
    // points to a value that doesn't fit in an i32::MAX. However, this function
    // is only used in contexts of a 32-bit value, so it's a non-issue.
    // SAFETY: Caller guarantees `ptr` points to at least 4 initialized bytes
    // within a single live allocation.
    unsafe { webp_mem_to_u32(ptr) as i32 }
}

/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 writable bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn webp_u32_to_mem(ptr: *mut u8, val: u32) {
    // SAFETY: Caller guarantees `ptr` points to at least 4 writable bytes
    // within a single live allocation.
    unsafe {
        ptr::copy_nonoverlapping(&val as *const u32 as *const u8, ptr, mem::size_of::<u32>())
    };
}

/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 writable bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn webp_int32_to_mem(ptr: *mut u8, val: i32) {
    // The following leads to a logically incorrect value for the case where ptr
    // points to a negative value. However, this function is only used in
    // contexts of a 32-bit value, so it's a non-issue.
    // SAFETY: Caller guarantees `ptr` points to at least 4 writable bytes
    // within a single live allocation.
    unsafe { webp_u32_to_mem(ptr, val as u32) };
}

/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 writable bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn WebPUint32ToMem(ptr: *mut u8, val: u32) {
    // SAFETY: Caller guarantees `ptr` points to at least 4 writable bytes
    // within a single live allocation.
    unsafe { ptr.cast::<u32>().write_unaligned(val) }
}

/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 writable bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn WebPInt32ToMem(ptr: *mut u8, val: i32) {
    // SAFETY: Caller guarantees `ptr` points to at least 4 writable bytes
    // within a single live allocation.
    unsafe { ptr.cast::<i32>().write_unaligned(val) }
}

/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 initialized bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn WebPMemToInt32(ptr: *const u8) -> i32 {
    // SAFETY: Caller guarantees `ptr` points to at least 4 initialized bytes
    // within a single live allocation.
    unsafe { ptr.cast::<i32>().read_unaligned() }
}

/// memcpy() is the safe way of moving potentially unaligned 32b memory.
///
/// # Safety
///
/// The caller must ensure that `ptr` points to at least 4 initialized bytes
/// within a single live allocation.
#[inline(always)]
pub unsafe fn webp_mem_to_uint32(ptr: *const u8) -> u32 {
    // SAFETY: Caller guarantees `ptr` points to at least 4 initialized bytes
    // within a single live allocation.
    unsafe { ptr.cast::<u32>().read_unaligned() }
}

//------------------------------------------------------------------------------
// Reading/writing data.

// Read 16, 24 or 32 bits stored in little-endian order.

/// # Safety
///
/// The caller must ensure that `data` is valid for reads of at least 2 bytes.
#[inline(always)]
pub unsafe fn get_le16(data: *const u8) -> c_int {
    // Rust doesn't have implicit integer promotion, so we need to cast to c_int explicitly.
    let low_byte = unsafe { *data.offset(0) } as c_int;
    let high_byte = (unsafe { *data.offset(1) } as c_int) << 8;
    low_byte | high_byte
}

/// # Safety
///
/// The caller must ensure that `data` is valid for reads of at least 3 bytes.
#[inline(always)]
pub unsafe fn get_le24(data: *const u8) -> c_int {
    let high_byte = (unsafe { *data.offset(2) } as c_int) << 16;
    // SAFETY: Caller guarantees `data` is valid for reads of at least 3 bytes.
    (unsafe { get_le16(data) }) | high_byte
}

/// # Safety
///
/// The caller must ensure that `data` is valid for reads of at least 4 bytes.
#[inline(always)]
pub unsafe fn get_le32(data: *const u8) -> u32 {
    // SAFETY: Caller guarantees `data` is valid for reads of at least 4 bytes.
    unsafe { get_le16(data) as u32 | ((get_le16(data.offset(2)) as u32) << 16) }
}

// Store 16, 24 or 32 bits in little-endian order.

/// # Safety
///
/// The caller must ensure that `data` is valid for writes of at least 2 bytes.
#[inline(always)]
pub unsafe fn put_le16(data: *mut u8, val: c_int) {
    debug_assert!(val as u64 <= u16::MAX as u64, "Value {} does not fit in a u16", val);
    unsafe { *data.offset(0) = (val & 0xff) as u8 };
    unsafe { *data.offset(1) = ((val >> 8) & 0xff) as u8 };
}

/// # Safety
///
/// The caller must ensure that `data` is valid for writes of at least 3 bytes.
#[inline(always)]
pub unsafe fn put_le24(data: *mut u8, val: c_int) {
    debug_assert!(val as u64 <= 0xFFFFFF, "Value {} does not fit in 24 bits", val);
    // SAFETY: Caller guarantees `data` is valid for writes of at least 3 bytes.
    unsafe { put_le16(data, val & 0xffff) };
    unsafe { *data.offset(2) = ((val >> 16) & 0xff) as u8 };
}

/// # Safety
///
/// The caller must ensure that `data` is valid for writes of at least 4 bytes.
#[inline(always)]
pub unsafe fn put_le32(data: *mut u8, val: u32) {
    // SAFETY: Caller guarantees `data` is valid for writes of at least 4 bytes.
    unsafe { put_le16(data, (val & 0xffff) as c_int) };
    // SAFETY: `data` is valid for 4 bytes, so `data.offset(2)` is in bounds and valid for the 2
    // bytes `put_le16` writes.
    unsafe { put_le16(data.offset(2), (val >> 16) as c_int) };
}

// NOTE on C Portability: This function is much simpler than its C equivalent.
// In C, we need preprocessor macros to manually select the fastest
// implementation for a given compiler (e.g., `__builtin_clz` vs.
// `_BitScanReverse`).
//
// In rust, we use the standard `.leading_zeros()` method, and the compiler
// automatically generates the most efficient machine code for the target CPU
// (e.g., the `LZCNT` or `CLZ` instruction).

/// Returns (int)floor(log2(n)). n must be > 0.
#[inline(always)]
pub fn BitsLog2Floor(n: u32) -> c_int {
    31 ^ n.leading_zeros() as c_int
}

/// counts the number of trailing zero
#[inline(always)]
pub fn BitsCtz(n: u32) -> c_int {
    n.trailing_zeros() as c_int
}

//------------------------------------------------------------------------------
// Pixel copying.

/// Returns true if |stride| >= step * width.
#[must_use]
#[inline(always)]
pub fn check_stride(stride: c_int, step: c_int, width: c_int) -> bool {
    if width <= 0 || step <= 0 {
        return false;
    }
    let min_stride = (step as u64) * (width as u64);
    // Do not use abs(stride) as abs(INT_MIN) is undefined behavior.
    let abs_stride = if stride < 0 { -(stride as i64) as u64 } else { stride as u64 };
    abs_stride >= min_stride
}

/// Copy width x height pixels from 'src' to 'dst' honoring the strides.
#[unsafe(export_name = prefix!(WebPCopyPlane))]
pub extern "C" fn WebPCopyPlane(
    mut src: *const u8,
    src_stride: c_int,
    mut dst: *mut u8,
    dst_stride: c_int,
    width: c_int,
    mut height: c_int,
) {
    debug_assert!(!src.is_null() && !dst.is_null());
    debug_assert!(check_stride(src_stride, 1, width) && check_stride(dst_stride, 1, width));

    loop {
        if height <= 0 {
            break;
        }
        height -= 1;
        unsafe {
            memcpy(
                dst as *mut c_void,
                src as *const c_void,
                width.try_into().expect("width overflow: {width} doesn't fit in size_t"),
            );
            src = src.offset(
                src_stride
                    .try_into()
                    .expect("src_stride overflow: {src_stride} doesn't fit in isize"),
            );
            dst = dst.offset(
                dst_stride
                    .try_into()
                    .expect("dst_stride overflow: {dst_stride} doesn't fit in isize"),
            );
        }
    }
}

/// Copy ARGB pixels from 'src' to 'dst' honoring strides. 'src' and 'dst' are
/// assumed to be already allocated and using ARGB data.
///
/// # Safety
/// - `src` must be non-null, properly aligned, and valid for reads of an initialized `WebPPicture`;
///   `dst` must be non-null, properly aligned, and valid for reads and writes of an initialized
///   `WebPPicture`.
/// - Both pictures must be in ARGB format (`(*src).use_argb` and `(*dst).use_argb`) with matching
///   non-negative dimensions (`(*src).width == (*dst).width >= 0` and `(*src).height ==
///   (*dst).height >= 0`), where `4 * (*src).width`, `4 * (*src).argb_stride`, and `4 *
///   (*dst).argb_stride` do not overflow `c_int` and `|argb_stride| >= width`.
/// - When `(*src).height > 0` and `(*src).width > 0`, `(*src).argb` and `(*dst).argb` must be
///   non-null and valid for reads and writes respectively across `height` rows of `4 * width` bytes
///   stepped by `4 * argb_stride` bytes within their respective allocations, and the source and
///   destination row byte ranges must not overlap.
// SAFETY: `prefix!(WebPCopyPixels)` exports a unique C ABI symbol matching the declaration in
// `src/utils/utils.h`.
#[unsafe(export_name = prefix!(WebPCopyPixels))]
pub unsafe extern "C" fn WebPCopyPixels(src: *const WebPPicture, dst: *mut WebPPicture) {
    debug_assert!(!src.is_null() && !dst.is_null());

    // SAFETY: By the function's `# Safety` contract, `src` and `dst` are non-null, properly
    // aligned, and point to initialized `WebPPicture`s whose `argb` buffers are valid and
    // non-overlapping for `height` rows of `4 * width` bytes stepped by `4 * argb_stride` bytes.
    unsafe {
        debug_assert_eq!((*src).width, (*dst).width);
        debug_assert_eq!((*src).height, (*dst).height);
        debug_assert!((*src).use_argb != 0 && (*dst).use_argb != 0);
        WebPCopyPlane(
            (*src).argb as *const u8,
            4 * (*src).argb_stride as c_int,
            (*dst).argb as *mut u8,
            4 * (*dst).argb_stride as c_int,
            4 * (*src).width as c_int,
            (*src).height as c_int,
        );
    }
}

//------------------------------------------------------------------------------
// Unique colors.

/// Returns count of unique colors in 'pic', assuming pic->use_argb is true.
/// If the unique color count is more than MAX_PALETTE_SIZE, returns
/// MAX_PALETTE_SIZE+1.
/// If 'palette' is not NULL and number of unique colors is less than or equal to
/// MAX_PALETTE_SIZE, also outputs the actual unique colors into 'palette'.
/// Note: 'palette' is assumed to be an array already allocated with at least
/// MAX_PALETTE_SIZE elements.
pub fn webp_get_color_palette(pic: *const WebPPicture, palette: *mut u32) -> c_int {
    super::get_color_palette(pic, palette)
}

//------------------------------------------------------------------------------

#[cfg(feature = "webp_need_log_table_8bit")]
pub const WEBP_LOG_TABLE_8BIT: [u8; 256] = [
    // 31 ^ clz(i)
    0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

//------------------------------------------------------------------------------

// `libc::max_align_t` is exactly what `MaxAlign` exists to avoid depending on,
// since `libc` only defines it for some targets. Run the check on the targets
// this port is built for; `libc` defines `max_align_t` on all of them except
// 32-bit ARM Android and windows-msvc.
#[cfg(all(
    test,
    any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        all(target_os = "android", not(target_arch = "arm")),
        all(target_os = "windows", target_env = "gnu"),
    )
))]
mod tests {
    use super::ALLOC_ALIGN;
    use std::mem;

    #[test]
    fn alloc_align_covers_libc_max_align_t() {
        let malloc_align = mem::align_of::<libc::max_align_t>();
        assert!(
            ALLOC_ALIGN >= malloc_align,
            "ALLOC_ALIGN ({ALLOC_ALIGN}) is weaker than C malloc's guarantee ({malloc_align})"
        );
    }
}
