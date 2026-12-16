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
    use crate::utils::{
        bit_writer_resize, VP8BitWriter, WebPSafeFree, WebPSafeMalloc, K_NEW_RANGE_256, K_NORM_256,
    };
    use libc::{c_int, c_void, size_t};
    use std::ptr;

    /// we use pages to reduce the number of memcpy()
    /// minimum number of token per page
    const MIN_PAGE_SIZE: c_int = 8192;
    const FIXED_PROBA_BIT: u32 = 1 << 14;
    /// Maximum tokens a single 16-coefficient block can emit: 1 + 16 * 19.
    const MAX_TOKENS_PER_BLOCK: c_int = 305;

    /// Identity table for branchless fixed-probability lookup in `vp8_emit_tokens`.
    static FIXED_PROBA_TABLE: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 256 {
            t[i] = i as u8;
            i += 1;
        }
        t
    };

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

    #[cold]
    #[inline(never)]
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

    const TYPE_STRIDE: u32 = (NUM_BANDS * NUM_CTX * NUM_PROBAS) as u32;
    const BAND_STRIDE: u32 = (NUM_CTX * NUM_PROBAS) as u32;
    const CTX_STRIDE: u32 = NUM_PROBAS as u32;

    #[inline(always)]
    fn add_token(
        b: &mut VP8TBuffer,
        left: &mut c_int,
        tok_ptr: &mut *mut TokenT,
        bit: u32,
        proba_idx: u32,
        stats: *mut ProbaT,
    ) -> u32 {
        debug_assert!(proba_idx < FIXED_PROBA_BIT);
        debug_assert!(bit <= 1);
        if *left <= 0 {
            b.left = *left;
            if tbuffer_new_page(b) == 0 {
                vp8_record_stats(bit as c_int, stats);
                return bit;
            }
            *left = b.left;
            *tok_ptr = b.tokens;
        }
        *left -= 1;
        unsafe {
            *(*tok_ptr).add(*left as usize) = ((bit << 15) | proba_idx) as u16;
        }
        vp8_record_stats(bit as c_int, stats);
        bit
    }

    #[inline(always)]
    fn add_constant_token(
        b: &mut VP8TBuffer,
        left: &mut c_int,
        tok_ptr: &mut *mut TokenT,
        bit: u32,
        proba: u32,
    ) {
        debug_assert!(proba < 256);
        debug_assert!(bit <= 1);
        if *left <= 0 {
            b.left = *left;
            if tbuffer_new_page(b) == 0 {
                return;
            }
            *left = b.left;
            *tok_ptr = b.tokens;
        }
        *left -= 1;
        unsafe {
            *(*tok_ptr).add(*left as usize) = ((bit << 15) | FIXED_PROBA_BIT | proba) as u16;
        }
    }

    #[cold]
    #[inline(never)]
    fn vp8_record_coeff_tokens_slow(
        tokens: &mut VP8TBuffer,
        res: &VP8Residual,
        mut left: c_int,
        mut tok_ptr: *mut TokenT,
        type_base: u32,
        last: c_int,
        mut n: usize,
        mut base_id: u32,
        mut s: *mut ProbaT,
    ) -> c_int {
        unsafe {
            let coeffs = res.coeffs;
            if add_token(tokens, &mut left, &mut tok_ptr, (last >= 0) as u32, base_id, s) == 0 {
                tokens.left = left;
                return 0;
            }
            let last = last as usize;

            while n < 16 {
                let c = *coeffs.add(n);
                n += 1;
                let sign = c < 0;
                let v = if sign { -c } else { c } as u32;
                let band = VP8_ENC_BANDS[n] as usize;
                let band_base = type_base + (band as u32) * BAND_STRIDE;
                if add_token(
                    tokens,
                    &mut left,
                    &mut tok_ptr,
                    (v != 0) as u32,
                    base_id + 1,
                    s.add(1),
                ) == 0
                {
                    base_id = band_base; // ctx=0
                    s = (*res.stats.add(band))[0].as_mut_ptr();
                    continue;
                }
                if add_token(
                    tokens,
                    &mut left,
                    &mut tok_ptr,
                    (v > 1) as u32,
                    base_id + 2,
                    s.add(2),
                ) == 0
                {
                    base_id = band_base + CTX_STRIDE; // ctx=1
                    s = (*res.stats.add(band))[1].as_mut_ptr();
                } else {
                    if add_token(
                        tokens,
                        &mut left,
                        &mut tok_ptr,
                        (v > 4) as u32,
                        base_id + 3,
                        s.add(3),
                    ) == 0
                    {
                        if add_token(
                            tokens,
                            &mut left,
                            &mut tok_ptr,
                            (v != 2) as u32,
                            base_id + 4,
                            s.add(4),
                        ) != 0
                        {
                            add_token(
                                tokens,
                                &mut left,
                                &mut tok_ptr,
                                (v == 4) as u32,
                                base_id + 5,
                                s.add(5),
                            );
                        }
                    } else if add_token(
                        tokens,
                        &mut left,
                        &mut tok_ptr,
                        (v > 10) as u32,
                        base_id + 6,
                        s.add(6),
                    ) == 0
                    {
                        if add_token(
                            tokens,
                            &mut left,
                            &mut tok_ptr,
                            (v > 6) as u32,
                            base_id + 7,
                            s.add(7),
                        ) == 0
                        {
                            add_constant_token(
                                tokens,
                                &mut left,
                                &mut tok_ptr,
                                (v == 6) as u32,
                                159,
                            );
                        } else {
                            add_constant_token(
                                tokens,
                                &mut left,
                                &mut tok_ptr,
                                (v >= 9) as u32,
                                165,
                            );
                            add_constant_token(
                                tokens,
                                &mut left,
                                &mut tok_ptr,
                                ((v & 1) == 0) as u32,
                                145,
                            );
                        }
                    } else {
                        let mut residue: u32 = v - 3;
                        let (mut mask, mut tab) = if residue < (8 << 1) {
                            // VP8Cat3  (3b)
                            add_token(tokens, &mut left, &mut tok_ptr, 0, base_id + 8, s.add(8));
                            add_token(tokens, &mut left, &mut tok_ptr, 0, base_id + 9, s.add(9));
                            residue -= 8 << 0;
                            (1 << 2, VP8Cat3)
                        } else if residue < (8 << 2) {
                            // VP8Cat4  (4b)
                            add_token(tokens, &mut left, &mut tok_ptr, 0, base_id + 8, s.add(8));
                            add_token(tokens, &mut left, &mut tok_ptr, 1, base_id + 9, s.add(9));
                            residue -= 8 << 1;
                            (1 << 3, VP8Cat4)
                        } else if residue < (8 << 3) {
                            // VP8Cat5  (5b)
                            add_token(tokens, &mut left, &mut tok_ptr, 1, base_id + 8, s.add(8));
                            add_token(tokens, &mut left, &mut tok_ptr, 0, base_id + 10, s.add(10));
                            residue -= 8 << 2;
                            (1 << 4, VP8Cat5)
                        } else {
                            // VP8Cat6 (11b)
                            add_token(tokens, &mut left, &mut tok_ptr, 1, base_id + 8, s.add(8));
                            add_token(tokens, &mut left, &mut tok_ptr, 1, base_id + 10, s.add(10));
                            residue -= 8 << 3;
                            (1 << 10, VP8Cat6)
                        };
                        while mask != 0 {
                            add_constant_token(
                                tokens,
                                &mut left,
                                &mut tok_ptr,
                                ((residue & mask) != 0) as u32,
                                *tab as u32,
                            );
                            tab = tab.add(1);
                            mask >>= 1;
                        }
                    }
                    base_id = band_base + 2 * CTX_STRIDE; // ctx=2
                    s = (*res.stats.add(band))[2].as_mut_ptr();
                }
                add_constant_token(tokens, &mut left, &mut tok_ptr, sign as u32, 128);
                if n == 16
                    || add_token(
                        tokens,
                        &mut left,
                        &mut tok_ptr,
                        (n <= last) as u32,
                        base_id,
                        s,
                    ) == 0
                {
                    tokens.left = left;
                    return 1; // EOB
                }
            }
            tokens.left = left;
            1
        }
    }

    /// record the coding of coefficients without knowing the probabilities yet
    pub unsafe fn vp8_record_coeff_tokens(
        ctx: c_int,
        res: *const VP8Residual,
        tokens: *mut VP8TBuffer,
    ) -> c_int {
        unsafe {
            let res = &*res;
            let tokens = &mut *tokens;
            let mut left = tokens.left;
            let mut tok_ptr = tokens.tokens;
            let type_base = (res.coeff_type as u32) * TYPE_STRIDE;
            let last = res.last;
            let mut n = res.first as usize;
            let mut base_id = type_base + (n as u32) * BAND_STRIDE + (ctx as u32) * CTX_STRIDE;
            // should be stats[VP8_ENC_BANDS[n]], but it's equivalent for n=0 or 1
            let mut s = (*res.stats.add(n))[ctx as usize].as_mut_ptr();

            if last < 0 {
                if left > 0 {
                    left -= 1;
                    *tok_ptr.add(left as usize) = base_id as u16;
                    vp8_record_stats(0, s);
                    tokens.left = left;
                } else {
                    add_token(tokens, &mut left, &mut tok_ptr, 0, base_id, s);
                    tokens.left = left;
                }
                return 0;
            }

            if left < MAX_TOKENS_PER_BLOCK {
                return vp8_record_coeff_tokens_slow(
                    tokens, res, left, tok_ptr, type_base, last, n, base_id, s,
                );
            }

            // Fast path: page has room for the entire block (no per-token page checks).
            let coeffs = res.coeffs;
            let mut cur = tok_ptr.add(left as usize);
            cur = cur.sub(1);
            *cur = ((1 << 15) | base_id) as u16;
            vp8_record_stats(1, s);
            let last = last as usize;

            while n < 16 {
                let c = *coeffs.add(n);
                n += 1;
                let band = *VP8_ENC_BANDS.get_unchecked(n) as usize;
                let band_base = type_base + (band as u32) * BAND_STRIDE;
                if c == 0 {
                    cur = cur.sub(1);
                    *cur = (base_id + 1) as u16;
                    vp8_record_stats(0, s.add(1));
                    base_id = band_base; // ctx=0
                    s = (*res.stats.add(band))[0].as_mut_ptr();
                    continue;
                }
                cur = cur.sub(1);
                *cur = ((1 << 15) | (base_id + 1)) as u16;
                vp8_record_stats(1, s.add(1));
                let sign = (c < 0) as u32;
                let v = c.unsigned_abs() as u32;
                if v == 1 {
                    cur = cur.sub(1);
                    *cur = (base_id + 2) as u16;
                    vp8_record_stats(0, s.add(2));
                    base_id = band_base + CTX_STRIDE; // ctx=1
                    s = (*res.stats.add(band))[1].as_mut_ptr();
                } else {
                    cur = cur.sub(1);
                    *cur = ((1 << 15) | (base_id + 2)) as u16;
                    vp8_record_stats(1, s.add(2));
                    if v <= 4 {
                        cur = cur.sub(1);
                        *cur = (base_id + 3) as u16;
                        vp8_record_stats(0, s.add(3));
                        if v == 2 {
                            cur = cur.sub(1);
                            *cur = (base_id + 4) as u16;
                            vp8_record_stats(0, s.add(4));
                        } else {
                            cur = cur.sub(1);
                            *cur = ((1 << 15) | (base_id + 4)) as u16;
                            vp8_record_stats(1, s.add(4));
                            let b5 = (v == 4) as u32;
                            cur = cur.sub(1);
                            *cur = ((b5 << 15) | (base_id + 5)) as u16;
                            vp8_record_stats(b5 as c_int, s.add(5));
                        }
                    } else if v <= 10 {
                        cur = cur.sub(1);
                        *cur = ((1 << 15) | (base_id + 3)) as u16;
                        vp8_record_stats(1, s.add(3));
                        cur = cur.sub(1);
                        *cur = (base_id + 6) as u16;
                        vp8_record_stats(0, s.add(6));
                        if v <= 6 {
                            cur = cur.sub(1);
                            *cur = (base_id + 7) as u16;
                            vp8_record_stats(0, s.add(7));
                            let b = (v == 6) as u32;
                            cur = cur.sub(1);
                            *cur = ((b << 15) | FIXED_PROBA_BIT | 159) as u16;
                        } else {
                            cur = cur.sub(1);
                            *cur = ((1 << 15) | (base_id + 7)) as u16;
                            vp8_record_stats(1, s.add(7));
                            let b1 = (v >= 9) as u32;
                            cur = cur.sub(1);
                            *cur = ((b1 << 15) | FIXED_PROBA_BIT | 165) as u16;
                            let b2 = ((v & 1) == 0) as u32;
                            cur = cur.sub(1);
                            *cur = ((b2 << 15) | FIXED_PROBA_BIT | 145) as u16;
                        }
                    } else {
                        cur = cur.sub(1);
                        *cur = ((1 << 15) | (base_id + 3)) as u16;
                        vp8_record_stats(1, s.add(3));
                        cur = cur.sub(1);
                        *cur = ((1 << 15) | (base_id + 6)) as u16;
                        vp8_record_stats(1, s.add(6));
                        let mut residue: u32 = v - 3;
                        let (mut mask, mut tab) = if residue < (8 << 1) {
                            // VP8Cat3  (3b)
                            cur = cur.sub(1);
                            *cur = (base_id + 8) as u16;
                            vp8_record_stats(0, s.add(8));
                            cur = cur.sub(1);
                            *cur = (base_id + 9) as u16;
                            vp8_record_stats(0, s.add(9));
                            residue -= 8 << 0;
                            (1 << 2, VP8Cat3)
                        } else if residue < (8 << 2) {
                            // VP8Cat4  (4b)
                            cur = cur.sub(1);
                            *cur = (base_id + 8) as u16;
                            vp8_record_stats(0, s.add(8));
                            cur = cur.sub(1);
                            *cur = ((1 << 15) | (base_id + 9)) as u16;
                            vp8_record_stats(1, s.add(9));
                            residue -= 8 << 1;
                            (1 << 3, VP8Cat4)
                        } else if residue < (8 << 3) {
                            // VP8Cat5  (5b)
                            cur = cur.sub(1);
                            *cur = ((1 << 15) | (base_id + 8)) as u16;
                            vp8_record_stats(1, s.add(8));
                            cur = cur.sub(1);
                            *cur = (base_id + 10) as u16;
                            vp8_record_stats(0, s.add(10));
                            residue -= 8 << 2;
                            (1 << 4, VP8Cat5)
                        } else {
                            // VP8Cat6 (11b)
                            cur = cur.sub(1);
                            *cur = ((1 << 15) | (base_id + 8)) as u16;
                            vp8_record_stats(1, s.add(8));
                            cur = cur.sub(1);
                            *cur = ((1 << 15) | (base_id + 10)) as u16;
                            vp8_record_stats(1, s.add(10));
                            residue -= 8 << 3;
                            (1 << 10, VP8Cat6)
                        };
                        while mask != 0 {
                            let b = ((residue & mask) != 0) as u32;
                            cur = cur.sub(1);
                            *cur = ((b << 15) | FIXED_PROBA_BIT | (*tab as u32)) as u16;
                            tab = tab.add(1);
                            mask >>= 1;
                        }
                    }
                    base_id = band_base + 2 * CTX_STRIDE; // ctx=2
                    s = (*res.stats.add(band))[2].as_mut_ptr();
                }
                cur = cur.sub(1);
                *cur = ((sign << 15) | FIXED_PROBA_BIT | 128) as u16;
                if n == 16 {
                    break;
                }
                if n <= last {
                    cur = cur.sub(1);
                    *cur = ((1 << 15) | base_id) as u16;
                    vp8_record_stats(1, s);
                } else {
                    cur = cur.sub(1);
                    *cur = base_id as u16;
                    vp8_record_stats(0, s);
                    break;
                }
            }
            tokens.left = cur.offset_from(tok_ptr) as c_int;
            1
        }
    }

    //------------------------------------------------------------------------------
    // Final coding pass, with known probabilities

    #[inline(always)]
    fn emit_byte_inner(
        bw: &mut VP8BitWriter,
        buf: &mut *mut u8,
        pos: &mut usize,
        max_pos: &mut usize,
        run: &mut c_int,
        bits: i32,
    ) {
        if (bits & 0xff) != 0xff {
            let extra = (*run as usize) + 1;
            unsafe {
                if *max_pos - *pos < extra {
                    bw.pos = *pos;
                    bw.run = *run;
                    if !bit_writer_resize(bw, extra) {
                        *buf = bw.buf;
                        *max_pos = bw.max_pos;
                        return;
                    }
                    *buf = bw.buf;
                    *max_pos = bw.max_pos;
                }
                if (bits & 0x100) != 0 && *pos > 0 {
                    *(*buf).add(*pos - 1) += 1;
                }
                if *run > 0 {
                    let fill: u8 = if (bits & 0x100) != 0 { 0x00 } else { 0xff };
                    while *run > 0 {
                        *(*buf).add(*pos) = fill;
                        *pos += 1;
                        *run -= 1;
                    }
                }
                *(*buf).add(*pos) = (bits & 0xff) as u8;
                *pos += 1;
            }
        } else {
            *run += 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn flush_4bytes_slow(
        bw: &mut VP8BitWriter,
        buf: &mut *mut u8,
        pos: &mut usize,
        max_pos: &mut usize,
        run: &mut c_int,
        bits32: u64,
    ) {
        emit_byte_inner(bw, buf, pos, max_pos, run, (bits32 >> 24) as i32);
        emit_byte_inner(bw, buf, pos, max_pos, run, ((bits32 >> 16) & 0xff) as i32);
        emit_byte_inner(bw, buf, pos, max_pos, run, ((bits32 >> 8) & 0xff) as i32);
        emit_byte_inner(bw, buf, pos, max_pos, run, (bits32 & 0xff) as i32);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    #[inline(never)]
    unsafe fn vp8_emit_tokens_bmi2(
        b: *mut VP8TBuffer,
        bw: *mut VP8BitWriter,
        probas: *const u8,
        final_pass: c_int,
    ) -> c_int {
        // SAFETY: Caller upholds all `vp8_emit_tokens` preconditions and confirmed AVX2+BMI1+BMI2+LZCNT.
        unsafe { vp8_emit_tokens_impl::<true>(b, bw, probas, final_pass) }
    }

    /// Finalizes bitstream when probabilities are known.
    /// Deletes the allocated token memory if final_pass is true.
    #[must_use]
    pub unsafe fn vp8_emit_tokens(
        b: *mut VP8TBuffer,
        bw: *mut VP8BitWriter,
        probas: *const u8,
        final_pass: c_int,
    ) -> c_int {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: Runtime feature detection above confirmed AVX2+BMI1+BMI2+LZCNT support.
            return unsafe { vp8_emit_tokens_bmi2(b, bw, probas, final_pass) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { vp8_emit_tokens_impl::<true>(b, bw, probas, final_pass) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe { vp8_emit_tokens_impl::<false>(b, bw, probas, final_pass) }
    }

    #[inline(always)]
    unsafe fn vp8_emit_tokens_impl<const USE_LZCNT: bool>(
        b: *mut VP8TBuffer,
        bw: *mut VP8BitWriter,
        probas: *const u8,
        final_pass: c_int,
    ) -> c_int {
        unsafe {
            let mut p = (*b).pages;
            debug_assert!((*b).error == 0);
            let mut range = (*bw).range;
            let mut value = (*bw).value as u32 as u64;
            let mut nb_bits = (*bw).nb_bits;
            let mut run = (*bw).run;
            let mut pos = (*bw).pos;
            let mut max_pos = (*bw).max_pos;
            let mut buf = (*bw).buf;
            let page_size = (*b).page_size as usize;
            let fixed_base = FIXED_PROBA_TABLE.as_ptr();

            while !p.is_null() {
                let next = (*p).next;
                let left = if next.is_null() { (*b).left as usize } else { 0 };
                let tokens = token_data(p);
                let mut cur = tokens.add(page_size);
                let end = tokens.add(left);
                while cur > end {
                    cur = cur.sub(1);
                    let token = *cur;
                    let fixed_ptr = fixed_base.wrapping_add((token & 0xff) as usize);
                    let dyn_ptr = probas.wrapping_add((token & 0x3fff) as usize);
                    let p_ptr =
                        if (token & (FIXED_PROBA_BIT as u16)) != 0 { fixed_ptr } else { dyn_ptr };
                    let prob = *p_ptr as i32;

                    let split = (range * prob) >> 8;
                    let split_plus_1 = split + 1;
                    let bit_is_1 = (token as i16) < 0;
                    let mask = ((token as i16) >> 15) as i64 as u64;
                    value += (split_plus_1 as u64) & mask;

                    let shift: u32;
                    if USE_LZCNT {
                        // `range` is in 127..=254 and `prob <= 255`, so both `range - split`
                        // and `split + 1` lie in 1..=255.
                        let new_r_plus_1 = (if bit_is_1 { range - split } else { split_plus_1 }) as u32;
                        shift = new_r_plus_1.leading_zeros() ^ 24;
                        range = (new_r_plus_1.wrapping_shl(shift).wrapping_sub(1)) as i32;
                    } else {
                        let r_if_1 = (range - 1) - split;
                        let r = ((if bit_is_1 { r_if_1 } else { split }) as usize) & 0xff;
                        shift = *K_NORM_256.get_unchecked(r) as u32;
                        range = *K_NEW_RANGE_256.get_unchecked(r) as i32;
                    }
                    value <<= shift;
                    nb_bits += shift as c_int;
                    if nb_bits > 24 {
                        let s = (nb_bits - 16) as u32;
                        let bits32 = value >> s;
                        value -= bits32 << s;
                        nb_bits -= 32;
                        if run == 0 && (bits32 & 0xff) != 0xff && max_pos - pos >= 4 {
                            if (bits32 >> 32) != 0 && pos > 0 {
                                *buf.add(pos - 1) += 1;
                            }
                            ptr::write_unaligned(buf.add(pos) as *mut u32, (bits32 as u32).to_be());
                            pos += 4;
                        } else {
                            flush_4bytes_slow(
                                &mut *bw,
                                &mut buf,
                                &mut pos,
                                &mut max_pos,
                                &mut run,
                                bits32,
                            );
                        }
                    }
                }
                if final_pass != 0 {
                    WebPSafeFree(p as *mut c_void);
                }
                p = next;
            }

            // Drain any remaining buffered bytes (0..3 bytes) so nb_bits <= 0.
            while nb_bits > 0 {
                let s = (8 + nb_bits) as u32;
                let bits = (value >> s) as i32;
                value -= (bits as u64) << s;
                nb_bits -= 8;
                emit_byte_inner(&mut *bw, &mut buf, &mut pos, &mut max_pos, &mut run, bits);
            }

            (*bw).range = range;
            (*bw).value = value as i32;
            (*bw).nb_bits = nb_bits;
            (*bw).run = run;
            (*bw).pos = pos;

            if final_pass != 0 {
                (*b).pages = ptr::null_mut();
            }
        }
        1
    }

    /// Size estimation
    ///
    /// Estimate the final coded size given a set of 'probas'.
    pub unsafe fn vp8_estimate_token_size(b: *mut VP8TBuffer, probas: *const u8) -> size_t {
        let mut size: size_t = 0;
        unsafe {
            let mut p = (*b).pages;
            debug_assert!((*b).error == 0);
            while !p.is_null() {
                let next = (*p).next;
                let left = if next.is_null() { (*b).left } else { 0 };
                let mut n = (*b).page_size;
                let tokens = token_data(p);
                while n > left {
                    n -= 1;
                    let token = *tokens.add(n as usize);
                    let bit = token as c_int & (1 << 15);
                    size += if (token as u32 & FIXED_PROBA_BIT) != 0 {
                        vp8_bit_cost(bit, (token & 0xff) as u8)
                    } else {
                        vp8_bit_cost(bit, *probas.add(token as usize & 0x3fff))
                    } as size_t;
                }
                p = next;
            }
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
