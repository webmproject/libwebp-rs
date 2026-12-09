// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Paginated token buffer
//!
//!  A 'token' is a bit value associated with a probability, either fixed
//! or a later-to-be-determined after statistics have been collected.
//! For dynamic probability, we just record the slot id (idx) for the probability
//! value in the final probability array (uint8_t* probas in vp8_emit_tokens).

#[cfg(not(feature = "webp_disable_token_buffer"))]
pub use webp_enable_token_buffer::*;

#[cfg(not(feature = "webp_disable_token_buffer"))]
pub(crate) mod webp_enable_token_buffer {
    use crate::dec::{NUM_BANDS, NUM_CTX, NUM_PROBAS};
    use crate::dsp::VP8_ENC_BANDS;
    use crate::enc::{
        vp8_bit_cost, vp8_record_stats, ProbaT, VP8Cat3, VP8Cat4, VP8Cat5, VP8Cat6, VP8Residual,
        VP8TBuffer,
    };
    use crate::utils::{vp8_put_bit, VP8BitWriter, WebPSafeFree, WebPSafeMalloc};
    use libc::{c_int, c_void, size_t};
    use std::ptr;

    /// we use pages to reduce the number of memcpy()
    /// minimum number of token per page
    const MIN_PAGE_SIZE: c_int = 8192;
    const FIXED_PROBA_BIT: u32 = 1 << 14;

    /// bit #15: bit value
    /// bit #14: flags for constant proba or idx
    /// bits #0..13: slot or constant proba
    type TokenT = u16;

    #[repr(C)]
    pub struct VP8Tokens {
        /// pointer to next page
        next: *mut VP8Tokens,
    }
    // TODO: b/425837989 - Triple check if this works on all platforms after full port.
    /// Token data is located in memory just after the 'next' field.
    /// This macro is used to return their address and hide the trick.
    #[inline(always)]
    unsafe fn token_data(p: *const VP8Tokens) -> *const TokenT {
        unsafe { p.add(1) as *const TokenT }
    }

    //------------------------------------------------------------------------------

    /// initialize an empty buffer
    pub unsafe fn vp8_tbuffer_init(b: *mut VP8TBuffer, page_size: c_int) {
        unsafe {
            (*b).tokens = ptr::null_mut();
            (*b).pages = ptr::null_mut();
            (*b).last_page = &mut (*b).pages;
            (*b).left = 0;
            (*b).page_size = if page_size < MIN_PAGE_SIZE { MIN_PAGE_SIZE } else { page_size };
            (*b).error = 0;
        }
    }

    /// de-allocate pages memory
    pub unsafe fn vp8_tbuffer_clear(b: *mut VP8TBuffer) {
        if !b.is_null() {
            let mut p = unsafe { (*b).pages };
            while !p.is_null() {
                let next = unsafe { (*p).next };
                WebPSafeFree(p as *mut c_void);
                p = next;
            }
            unsafe { vp8_tbuffer_init(b, (*b).page_size) };
        }
    }

    #[must_use]
    fn tbuffer_new_page(b: &mut VP8TBuffer) -> c_int {
        let page = if b.error == 0 {
            let size = size_of::<VP8Tokens>() + b.page_size as size_t * size_of::<TokenT>();
            WebPSafeMalloc(1, size) as *mut VP8Tokens
        } else {
            ptr::null_mut()
        };
        if page.is_null() {
            b.error = 1;
            return 0;
        }
        unsafe {
            (*page).next = ptr::null_mut();

            *b.last_page = page;
            b.last_page = &mut (*page).next;
            b.left = b.page_size;
            b.tokens = token_data(page) as *mut TokenT;
        }

        1
    }

    //------------------------------------------------------------------------------

    #[inline(always)]
    fn token_id(t: c_int, b: c_int, ctx: c_int) -> u32 {
        (NUM_PROBAS as c_int * (ctx + NUM_CTX as c_int * (b + NUM_BANDS as c_int * t))) as u32
    }

    #[inline(always)]
    fn add_token(b: &mut VP8TBuffer, bit: u32, proba_idx: u32, stats: *mut ProbaT) -> u32 {
        debug_assert!(proba_idx < FIXED_PROBA_BIT);
        debug_assert!(bit <= 1);
        if b.left > 0 || (tbuffer_new_page(b) != 0) {
            b.left -= 1;
            let slot = (*b).left;
            unsafe {
                *b.tokens.add(slot as usize) = ((bit << 15) | proba_idx) as u16;
            }
        }
        vp8_record_stats(bit as c_int, stats);
        bit
    }

    #[inline(always)]
    fn add_constant_token(b: &mut VP8TBuffer, bit: u32, proba: u32) {
        debug_assert!(proba < 256);
        debug_assert!(bit <= 1);
        if b.left > 0 || (tbuffer_new_page(b) != 0) {
            b.left -= 1;
            let slot = b.left;
            unsafe {
                *b.tokens.add(slot as usize) = ((bit << 15) | FIXED_PROBA_BIT | proba) as u16;
            }
        }
    }

    /// record the coding of coefficients without knowing the probabilities yet
    pub unsafe fn vp8_record_coeff_tokens(
        ctx: c_int,
        res: *const VP8Residual,
        tokens: *mut VP8TBuffer,
    ) -> c_int {
        let res = unsafe { &*res };
        let tokens = unsafe { &mut *tokens };
        let coeffs = res.coeffs;
        let coeff_type = res.coeff_type;
        let last = res.last;
        let mut n = res.first;
        let mut base_id = token_id(coeff_type, n, ctx);
        // should be stats[VP8_ENC_BANDS[n]], but it's equivalent for n=0 or 1
        let mut s = unsafe { (*res.stats.add(n as usize))[ctx as usize].as_mut_ptr() };
        if add_token(tokens, (last >= 0) as u32, base_id + 0, s) == 0 {
            return 0;
        }

        while n < 16 {
            let c = unsafe { *coeffs.add(n as usize) };
            n += 1;
            let sign = c < 0;
            let v = if sign { -c } else { c } as u32;
            if unsafe { add_token(tokens, (v != 0) as u32, base_id + 1, s.add(1)) } == 0 {
                base_id = token_id(coeff_type, VP8_ENC_BANDS[n as usize] as c_int, 0); // ctx=0
                s = unsafe { (*res.stats.add(VP8_ENC_BANDS[n as usize] as usize))[0].as_mut_ptr() };
                continue;
            }
            if unsafe { add_token(tokens, (v > 1) as u32, base_id + 2, s.add(2)) } == 0 {
                base_id = token_id(coeff_type, VP8_ENC_BANDS[n as usize] as c_int, 1); // ctx=1
                s = unsafe { (*res.stats.add(VP8_ENC_BANDS[n as usize] as usize))[1].as_mut_ptr() };
            } else {
                if unsafe { add_token(tokens, (v > 4) as u32, base_id + 3, s.add(3)) } == 0 {
                    if unsafe { add_token(tokens, (v != 2) as u32, base_id + 4, s.add(4)) } != 0 {
                        unsafe { add_token(tokens, (v == 4) as u32, base_id + 5, s.add(5)) };
                    }
                } else if unsafe { add_token(tokens, (v > 10) as u32, base_id + 6, s.add(6)) } == 0
                {
                    if unsafe { add_token(tokens, (v > 6) as u32, base_id + 7, s.add(7)) } == 0 {
                        add_constant_token(tokens, (v == 6) as u32, 159);
                    } else {
                        add_constant_token(tokens, (v >= 9) as u32, 165);
                        add_constant_token(tokens, ((v & 1) == 0) as u32, 145);
                    }
                } else {
                    let mut residue: u32 = v - 3;
                    let (mut mask, mut tab) = if residue < (8 << 1) {
                        // VP8Cat3  (3b)
                        unsafe {
                            add_token(tokens, 0, base_id + 8, s.add(8));
                            add_token(tokens, 0, base_id + 9, s.add(9));
                        }
                        residue -= 8 << 0;
                        (1 << 2, unsafe { VP8Cat3 })
                    } else if residue < (8 << 2) {
                        // VP8Cat4  (4b)
                        unsafe {
                            add_token(tokens, 0, base_id + 8, s.add(8));
                            add_token(tokens, 1, base_id + 9, s.add(9));
                        }
                        residue -= 8 << 1;
                        (1 << 3, unsafe { VP8Cat4 })
                    } else if residue < (8 << 3) {
                        // VP8Cat5  (5b)
                        unsafe {
                            add_token(tokens, 1, base_id + 8, s.add(8));
                            add_token(tokens, 0, base_id + 10, s.add(10));
                        }
                        residue -= 8 << 2;
                        (1 << 4, unsafe { VP8Cat5 })
                    } else {
                        // VP8Cat6 (11b)
                        unsafe {
                            add_token(tokens, 1, base_id + 8, s.add(8));
                            add_token(tokens, 1, base_id + 10, s.add(10));
                        }
                        residue -= 8 << 3;
                        (1 << 10, unsafe { VP8Cat6 })
                    };
                    while mask != 0 {
                        unsafe {
                            add_constant_token(tokens, ((residue & mask) != 0) as u32, *tab as u32);
                            tab = tab.add(1);
                        }
                        mask >>= 1;
                    }
                }
                base_id = token_id(coeff_type, VP8_ENC_BANDS[n as usize] as c_int, 2); // ctx=2
                s = unsafe { (*res.stats.add(VP8_ENC_BANDS[n as usize] as usize))[2].as_mut_ptr() };
            }
            add_constant_token(tokens, sign as u32, 128);
            if n == 16 || add_token(tokens, (n <= last) as u32, base_id + 0, s) == 0 {
                return 1; // EOB
            }
        }
        return 1;
    }

    //------------------------------------------------------------------------------
    // Final coding pass, with known probabilities

    /// Finalizes bitstream when probabilities are known.
    /// Deletes the allocated token memory if final_pass is true.
    #[must_use]
    pub unsafe fn vp8_emit_tokens(
        b: *mut VP8TBuffer,
        bw: *mut VP8BitWriter,
        probas: *const u8,
        final_pass: c_int,
    ) -> c_int {
        let mut p = unsafe { (*b).pages };
        debug_assert!(unsafe { (*b).error } == 0);
        while !p.is_null() {
            let next = unsafe { (*p).next };
            let left = if next.is_null() { unsafe { (*b).left } } else { 0 };
            let mut n = unsafe { (*b).page_size };
            let tokens = unsafe { token_data(p) };
            while n > left {
                n -= 1;
                let token = unsafe { *tokens.add(n as usize) };
                let bit = (token >> 15) & 1;
                if (token as u32 & FIXED_PROBA_BIT) != 0 {
                    // constant proba
                    unsafe { vp8_put_bit(bw, bit as c_int, (token & 0xff) as c_int) };
                } else {
                    unsafe {
                        vp8_put_bit(
                            bw,
                            bit as c_int,
                            *probas.add((token & 0x3fff) as usize) as c_int,
                        )
                    };
                }
            }
            if final_pass != 0 {
                WebPSafeFree(p as *mut c_void);
            }
            p = next;
        }
        if final_pass != 0 {
            unsafe { (*b).pages = ptr::null_mut() };
        }
        1
    }

    /// Size estimation
    ///
    /// Estimate the final coded size given a set of 'probas'.
    pub unsafe fn vp8_estimate_token_size(b: *mut VP8TBuffer, probas: *const u8) -> size_t {
        let mut size: size_t = 0;
        let mut p = unsafe { (*b).pages };
        debug_assert!(unsafe { (*b).error } == 0);
        while !p.is_null() {
            let next = unsafe { (*p).next };
            let left = if next.is_null() { unsafe { (*b).left } } else { 0 };
            let mut n = unsafe { (*b).page_size };
            let tokens = unsafe { token_data(p) };
            while n > left {
                n -= 1;
                let token = unsafe { *tokens.add(n as usize) };
                let bit = token as c_int & (1 << 15);
                size += if (token as u32 & FIXED_PROBA_BIT) != 0 {
                    vp8_bit_cost(bit, (token & 0xff) as u8)
                } else {
                    vp8_bit_cost(bit, unsafe { *probas.add(token as usize & 0x3fff) })
                } as size_t;
            }
            p = next;
        }

        size
    }
}

//------------------------------------------------------------------------------

#[cfg(feature = "webp_disable_token_buffer")]
mod webp_disable_token_buffer {
    use crate::enc::VP8TBuffer;
    use libc::c_int;

    pub unsafe fn vp8_tbuffer_init(b: *mut VP8TBuffer, page_size: c_int) {}

    pub unsafe fn vp8_tbuffer_clear(b: *mut VP8TBuffer) {}
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    use crate::enc::{
        vp8_emit_tokens, vp8_estimate_token_size, vp8_record_coeff_tokens, VP8Residual,
    };
    use crate::enc::{
        vp8_init_residual, vp8_tbuffer_clear, vp8_tbuffer_init, VP8Encoder, VP8TBuffer,
    };
    use crate::utils::{
        vp8_bit_writer_finish, vp8_bit_writer_init, vp8_bit_writer_size, vp8_bit_writer_wipe_out,
        VP8BitWriter,
    };
    use googletest::prelude::*;
    use libc::c_int;
    use std::ptr;

    #[gtest]
    fn test_tbuffer_init_clear() {
        let mut buf: VP8TBuffer = unsafe { std::mem::zeroed() };
        unsafe { vp8_tbuffer_init(&mut buf, 1024) };
        #[cfg(not(feature = "webp_disable_token_buffer"))]
        {
            expect_true!(buf.pages.is_null());
            expect_eq!(buf.left, 0);
            expect_eq!(buf.page_size, 8192);
        }
        expect_eq!(buf.error, 0);

        unsafe { vp8_tbuffer_clear(&mut buf) };
        #[cfg(not(feature = "webp_disable_token_buffer"))]
        {
            expect_true!(buf.pages.is_null());
            expect_eq!(buf.left, 0);
            expect_eq!(buf.page_size, 8192);
        }
        expect_eq!(buf.error, 0);
    }

    #[gtest]
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    fn test_record_emit_estimate_tokens() {
        let mut buf: VP8TBuffer = unsafe { std::mem::zeroed() };
        let mut enc: VP8Encoder = unsafe { std::mem::zeroed() };
        let mut res: VP8Residual = unsafe { std::mem::zeroed() };
        let coeffs: [i16; 16] = [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

        unsafe { vp8_tbuffer_init(&mut buf, 1024) };
        enc.proba.dirty = 1; // force cost calculation
        unsafe { vp8_init_residual(0, 0, &mut enc, &mut res) };
        res.first = 0;
        res.last = 1;
        res.coeffs = coeffs.as_ptr();

        let ok = unsafe { vp8_record_coeff_tokens(0, &res, &mut buf) };
        expect_eq!(ok, 1);
        // Expect some tokens to be added.
        expect_false!(buf.pages.is_null());
        expect_that!(buf.left, lt(buf.page_size));

        let probas = [128u8; 12];
        let size = unsafe { vp8_estimate_token_size(&mut buf, probas.as_ptr()) };
        expect_that!(size, gt(0));

        let mut bw: VP8BitWriter = unsafe { std::mem::zeroed() };
        expect_eq!(unsafe { vp8_bit_writer_init(&mut bw, 1024) }, 1);
        let emit_ok = unsafe { vp8_emit_tokens(&mut buf, &mut bw, probas.as_ptr(), 0) };
        expect_eq!(emit_ok, 1);
        unsafe { vp8_bit_writer_finish(&mut bw) };
        expect_that!(unsafe { vp8_bit_writer_size(&bw) }, gt(0));

        unsafe { vp8_bit_writer_wipe_out(&mut bw) };
        unsafe { vp8_tbuffer_clear(&mut buf) };
    }
}
