// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! WebPPicture tools for measuring distortion

pub use picture_psnr_enc::*;

#[cfg(not(any(feature = "webp_disable_stats", feature = "webp_reduce_size")))]
mod picture_psnr_enc {

    use crate::dsp::{
        VP8AccumulateSSE, VP8SSIMDspInit, VP8SSIMGet, VP8SSIMGetClipped, VP8_SSIM_KERNEL,
    };
    use crate::enc::{WebPPictureFree, WebPPictureView, WebPPictureYUVAToARGB};
    use crate::utils::try_vec_filled;
    use crate::webp::encode::{webp_picture_init, WebPPicture};
    use libc::{c_double, c_float, c_int, ptrdiff_t, size_t};
    use std::mem::MaybeUninit;
    use std::ptr;

    type AccumulateFunc = fn(*const u8, ptrdiff_t, *const u8, ptrdiff_t, c_int, c_int) -> c_double;

    //------------------------------------------------------------------------------
    // local-min distortion
    //
    // For every pixel in the *reference* picture, we search for the local best
    // match in the compressed image. This is not a symmetrical measure.

    /// search radius. Shouldn't be too large.
    const RADIUS: c_int = 2;

    fn accumulate_lsim(
        src: *const u8,
        src_stride: ptrdiff_t,
        ref_: *const u8,
        ref_stride: ptrdiff_t,
        w: c_int,
        h: c_int,
    ) -> c_double {
        let mut total_sse = 0.;
        for y in 0..h {
            let y_0 = (y - RADIUS).max(0);
            let y_1 = (y + RADIUS + 1).min(h);
            for x in 0..w {
                let x_0 = (x - RADIUS).max(0);
                let x_1 = (x + RADIUS + 1).min(w);
                let mut best_sse = 255. * 255.;
                let value =
                    unsafe { *ref_.offset(y as isize * ref_stride + x as isize) } as c_double;
                for j in y_0..y_1 {
                    let s = unsafe { src.offset(j as isize * src_stride) };
                    for i in x_0..x_1 {
                        let diff = unsafe { *s.add(i as usize) as c_double - value };
                        let sse = diff * diff;
                        if sse < best_sse {
                            best_sse = sse;
                        }
                    }
                }
                total_sse += best_sse;
            }
        }
        total_sse
    }

    fn accumulate_sse(
        mut src: *const u8,
        src_stride: ptrdiff_t,
        mut ref_: *const u8,
        ref_stride: ptrdiff_t,
        w: c_int,
        h: c_int,
    ) -> c_double {
        let mut total_sse: c_double = 0.;
        for _y in 0..h {
            unsafe {
                total_sse += VP8AccumulateSSE.expect("VP8AccumulateSSE must be set")(src, ref_, w)
                    as c_double;
                src = src.wrapping_offset(src_stride);
                ref_ = ref_.wrapping_offset(ref_stride);
            }
        }
        total_sse
    }

    //------------------------------------------------------------------------------

    fn accumulate_ssim(
        src: *const u8,
        src_stride: ptrdiff_t,
        ref_: *const u8,
        ref_stride: ptrdiff_t,
        w: c_int,
        h: c_int,
    ) -> c_double {
        let w0 = VP8_SSIM_KERNEL.min(w);
        let w1 = w - VP8_SSIM_KERNEL - 1;
        let h0 = VP8_SSIM_KERNEL.min(h);
        let h1 = h - VP8_SSIM_KERNEL - 1;
        let mut sum: c_double = 0.;
        for y in 0..h0 {
            for x in 0..w {
                sum += unsafe {
                    VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                        src, src_stride, ref_, ref_stride, x, y, w, h,
                    )
                };
            }
        }
        for y in (0.max(h0))..h1 {
            for x in 0..w0 {
                sum += unsafe {
                    VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                        src, src_stride, ref_, ref_stride, x, y, w, h,
                    )
                };
            }
            for x in (0.max(w0))..w1 {
                let off1: ptrdiff_t = (x - VP8_SSIM_KERNEL) as ptrdiff_t
                    + (y - VP8_SSIM_KERNEL) as ptrdiff_t * src_stride;
                let off2: ptrdiff_t = (x - VP8_SSIM_KERNEL) as ptrdiff_t
                    + (y - VP8_SSIM_KERNEL) as ptrdiff_t * ref_stride;
                sum += unsafe {
                    VP8SSIMGet.expect("VP8SSIMGet must be set")(
                        src.offset(off1),
                        src_stride,
                        ref_.offset(off2),
                        ref_stride,
                    )
                };
            }
            for x in (0.max(w0).max(w1))..w {
                sum += unsafe {
                    VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                        src, src_stride, ref_, ref_stride, x, y, w, h,
                    )
                };
            }
        }
        for y in (0.max(h0).max(h1))..h {
            for x in 0..w {
                sum += unsafe {
                    VP8SSIMGetClipped.expect("VP8SSIMGetClipped must be set")(
                        src, src_stride, ref_, ref_stride, x, y, w, h,
                    )
                };
            }
        }
        sum
    }

    //------------------------------------------------------------------------------
    // Distortion

    /// Max value returned in case of exact similarity.
    const MIN_DISTORTION_DB: c_double = 99.;

    fn get_psnr(v: c_double, size: c_double) -> c_double {
        if v > 0. && size > 0. {
            -4.3429448 * (v / (size * 255. * 255.)).ln()
        } else {
            MIN_DISTORTION_DB
        }
    }

    fn get_log_ssim(v: c_double, size: c_double) -> c_double {
        let v = if size > 0. { v / size } else { 1. };
        if v < 1. {
            -10.0 * (1. as c_double - v).log10()
        } else {
            MIN_DISTORTION_DB
        }
    }

    /// Compute the single distortion for packed planes of samples.
    /// 'src' will be compared to 'ref_', and the raw distortion stored into
    /// '*distortion'. The refined metric (log(MSE), log(1 - ssim),...' will be
    /// stored in '*result'.
    /// 'x_step' is the horizontal stride (in bytes) between samples.
    /// 'src/ref_stride' is the byte distance between rows.
    /// Returns false in case of error (bad parameter, memory allocation error, ...).
    #[must_use]
    #[unsafe(export_name = prefix!(WebPPlaneDistortion))]
    pub extern "C" fn WebPPlaneDistortion(
        mut src: *const u8,
        mut src_stride: size_t,
        mut ref_: *const u8,
        mut ref_stride: size_t,
        width: c_int,
        height: c_int,
        x_step: size_t,
        type_: c_int,
        distortion: *mut c_float,
        result: *mut c_float,
    ) -> c_int {
        let mut allocated: Option<Vec<u8>> = None;
        let metric: AccumulateFunc = if type_ == 0 {
            accumulate_sse
        } else if type_ == 1 {
            accumulate_ssim
        } else {
            accumulate_lsim
        };
        if src.is_null()
            || ref_.is_null()
            || width <= 0
            || height <= 0
            || x_step == 0
            || src_stride / (width as size_t) < x_step
            || ref_stride / (width as size_t) < x_step
            || result.is_null()
            || distortion.is_null()
        {
            return 0;
        }

        unsafe {
            VP8SSIMDspInit();
        }
        if x_step != 1 {
            // extract a packed plane if needed
            let Some(plane_size) = (width as usize).checked_mul(height as usize) else {
                return 0;
            };
            let Some(total_size) = plane_size.checked_mul(2) else {
                return 0;
            };
            let Some(buf) = try_vec_filled(total_size, 0) else {
                return 0;
            };
            let buf = allocated.insert(buf);
            let (tmp1, tmp2) = buf.split_at_mut(plane_size);
            for y in 0..height {
                for x in 0..width {
                    // SAFETY: `src` and `ref_` are non-null (checked above), and the caller
                    // guarantees they point to `height` rows of `src_stride` / `ref_stride`
                    // bytes; the stride checks above (`*_stride >= x_step * width`) keep each
                    // row access within one stride.
                    let (src_val, ref_val) = unsafe {
                        (
                            *src.add(x as usize * x_step + y as usize * src_stride),
                            *ref_.add(x as usize * x_step + y as usize * ref_stride),
                        )
                    };
                    tmp1[x as usize + y as usize * width as usize] = src_val;
                    tmp2[x as usize + y as usize * width as usize] = ref_val;
                }
            }
            src = tmp1.as_ptr();
            src_stride = width as size_t;
            ref_ = tmp2.as_ptr();
            ref_stride = width as size_t;
        }
        // SAFETY: `distortion` is non-null (checked above) and caller guarantees it points to
        // an allocated, properly aligned, writable `c_float`. Either `x_step != 1` (so `src` and
        // `ref_` point to `tmp1`/`tmp2` of `width * height` initialized bytes with stride `width`)
        // or the caller guarantees `src` and `ref_` are valid for `height` rows of `width` bytes
        // spaced by signed `src_stride as ptrdiff_t` and `ref_stride as ptrdiff_t` bytes.
        unsafe {
            *distortion =
                metric(src, src_stride as ptrdiff_t, ref_, ref_stride as ptrdiff_t, width, height)
                    as c_float;
        }

        unsafe {
            *result = if type_ == 1 {
                get_log_ssim(*distortion as c_double, width as c_double * height as c_double)
            } else {
                get_psnr(*distortion as c_double, width as c_double * height as c_double)
            } as c_float;
        }
        1
    }

    /// uint32_t 0x000000ff is 0x00,00,00,ff in memory
    #[cfg(target_endian = "big")]
    const BLUE_OFFSET: usize = 3;

    /// uint32_t 0x000000ff is 0xff,00,00,00 in memory
    #[cfg(not(target_endian = "big"))]
    const BLUE_OFFSET: usize = 0;

    /// Compute PSNR, SSIM or LSIM distortion metric between two pictures. Results
    /// are in dB, stored in results[] in the B/G/R/A/All order. The distortion is
    /// always performed using ARGB samples. Hence if the input is YUV(A), the
    /// picture will be internally converted to ARGB (just for the measurement).
    /// Warning: this function is rather CPU-intensive.
    #[must_use]
    #[unsafe(export_name = prefix!(WebPPictureDistortion))]
    pub unsafe extern "C" fn WebPPictureDistortion(
        src: *const WebPPicture,
        ref_: *const WebPPicture,
        type_: c_int,
        results: *mut c_float,
    ) -> c_int {
        let mut w = 0;
        let mut h = 0;
        let mut ok = 0;
        let mut p0 = MaybeUninit::<WebPPicture>::zeroed();
        let mut p1 = MaybeUninit::<WebPPicture>::zeroed();
        let mut total_size: c_double = 0.;
        let mut total_distortion: c_double = 0.;
        if src.is_null()
            || ref_.is_null()
            || unsafe { (*src).width != (*ref_).width || (*src).height != (*ref_).height }
            || results.is_null()
        {
            return 0;
        }

        unsafe { VP8SSIMDspInit() };
        if unsafe {
            webp_picture_init(p0.as_mut_ptr()) == 0 || webp_picture_init(p1.as_mut_ptr()) == 0
        } {
            return 0;
        }
        let mut p0 = unsafe { p0.assume_init() };
        let mut p1 = unsafe { p1.assume_init() };
        w = unsafe { (*src).width };
        h = unsafe { (*src).height };
        if unsafe { WebPPictureView(src, 0, 0, w, h, &mut p0) } == 0 {
            return goto_error(ok, &mut p0, &mut p1);
        }
        if unsafe { WebPPictureView(ref_, 0, 0, w, h, &mut p1) } == 0 {
            return goto_error(ok, &mut p0, &mut p1);
        }

        // We always measure distortion in ARGB space.
        if p0.use_argb == 0 && unsafe { WebPPictureYUVAToARGB(&mut p0) } == 0 {
            return goto_error(ok, &mut p0, &mut p1);
        }
        if p1.use_argb == 0 && unsafe { WebPPictureYUVAToARGB(&mut p1) } == 0 {
            return goto_error(ok, &mut p0, &mut p1);
        }
        if p0.argb_stride < w || p1.argb_stride < w {
            return goto_error(ok, &mut p0, &mut p1);
        }
        for c in 0..4 {
            let mut distortion = 0.;
            let stride0 = 4 * p0.argb_stride as size_t;
            let stride1 = 4 * p1.argb_stride as size_t;
            // results are reported as BGRA
            let offset = c ^ BLUE_OFFSET;
            if unsafe {
                WebPPlaneDistortion(
                    (p0.argb as *const u8).add(offset),
                    stride0,
                    (p1.argb as *const u8).add(offset),
                    stride1,
                    w,
                    h,
                    4,
                    type_,
                    &mut distortion,
                    results.add(c),
                )
            } == 0
            {
                return goto_error(ok, &mut p0, &mut p1);
            }
            total_distortion += distortion as c_double;
            total_size += (w * h) as c_double;
        }

        unsafe {
            *results.add(4) = if type_ == 1 {
                get_log_ssim(total_distortion, total_size)
            } else {
                get_psnr(total_distortion, total_size)
            } as c_float;
        }
        ok = 1;

        fn goto_error(ok: c_int, p0: &mut WebPPicture, p1: &mut WebPPicture) -> c_int {
            unsafe {
                WebPPictureFree(p0);
                WebPPictureFree(p1);
            }
            ok
        }

        goto_error(ok, &mut p0, &mut p1)
    }
}

#[cfg(any(feature = "webp_disable_stats", feature = "webp_reduce_size"))]
mod picture_psnr_enc {
    use crate::webp::encode::WebPPicture;
    use libc::{c_float, c_int, size_t};

    /// Compute the single distortion for packed planes of samples.
    /// 'src' will be compared to 'ref_', and the raw distortion stored into
    /// '*distortion'. The refined metric (log(MSE), log(1 - ssim),...' will be
    /// stored in '*result'.
    /// 'x_step' is the horizontal stride (in bytes) between samples.
    /// 'src/ref_stride' is the byte distance between rows.
    /// Returns false in case of error (bad parameter, memory allocation error, ...).
    #[must_use]
    #[unsafe(export_name = prefix!(WebPPlaneDistortion))]
    pub extern "C" fn WebPPlaneDistortion(
        src: *const u8,
        src_stride: size_t,
        ref_: *const u8,
        ref_stride: size_t,
        width: c_int,
        height: c_int,
        x_step: size_t,
        type_: c_int,
        distortion: *mut c_float,
        result: *mut c_float,
    ) -> c_int {
        if distortion.is_null() || result.is_null() {
            return 0;
        }
        unsafe {
            *distortion = 0.;
            *result = 0.;
        }
        1
    }

    /// Compute PSNR, SSIM or LSIM distortion metric between two pictures. Results
    /// are in dB, stored in results[] in the B/G/R/A/All order. The distortion is
    /// always performed using ARGB samples. Hence if the input is YUV(A), the
    /// picture will be internally converted to ARGB (just for the measurement).
    /// Warning: this function is rather CPU-intensive.
    #[must_use]
    #[unsafe(export_name = prefix!(WebPPictureDistortion))]
    pub extern "C" fn WebPPictureDistortion(
        src: *const WebPPicture,
        ref_: *const WebPPicture,
        type_: c_int,
        results: *mut c_float,
    ) -> c_int {
        if results.is_null() {
            return 0;
        }
        for i in 0..5 {
            unsafe {
                *results.add(i) = 0.;
            }
        }
        1
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::enc::{WebPPictureAlloc, WebPPictureDistortion, WebPPictureFree};
    use crate::webp::encode::{webp_picture_init, WebPEncCSP, WebPPicture};
    use googletest::prelude::*;
    use libc::c_float;
    use std::mem::MaybeUninit;
    use std::ptr;

    #[gtest]
    fn test_webp_picture_distortion_null_picture() {
        let result = unsafe { WebPPictureDistortion(ptr::null(), ptr::null(), 0, ptr::null_mut()) };
        expect_eq!(result, 0);
    }

    #[gtest]
    #[cfg(not(any(feature = "webp_disable_stats", feature = "webp_reduce_size")))]
    fn test_webp_picture_distortion_same_picture() {
        let mut pic = MaybeUninit::<WebPPicture>::zeroed();
        let mut results = [0.0 as c_float; 5];
        let mut pic = unsafe {
            webp_picture_init(pic.as_mut_ptr());
            let mut pic = pic.assume_init();
            pic.width = 10;
            pic.height = 10;
            pic.use_argb = 1;
            WebPPictureAlloc(&mut pic);
            pic
        };
        let result = unsafe { WebPPictureDistortion(&pic, &pic, 0, results.as_mut_ptr()) };
        expect_eq!(result, 1);
        for i in 0..5 {
            expect_eq!(results[i] as f64, 99.0);
        }
        unsafe {
            WebPPictureFree(&mut pic as *mut _);
        }
    }

    #[gtest]
    fn test_webp_picture_distortion_different_pictures() {
        let mut pic1 = MaybeUninit::<WebPPicture>::zeroed();
        let mut pic2 = MaybeUninit::<WebPPicture>::zeroed();
        let mut results = [0.0 as c_float; 5];
        let mut pic1 = unsafe {
            webp_picture_init(pic1.as_mut_ptr());
            let mut pic1 = pic1.assume_init();
            pic1.width = 10;
            pic1.height = 10;
            pic1.use_argb = 1;
            WebPPictureAlloc(&mut pic1);
            pic1
        };
        let mut pic2 = unsafe {
            webp_picture_init(pic2.as_mut_ptr());
            let mut pic2 = pic2.assume_init();
            pic2.width = 10;
            pic2.height = 10;
            pic2.use_argb = 1;
            WebPPictureAlloc(&mut pic2);
            pic2
        };
        unsafe {
            *pic2.argb = 0xffffffff;
        }

        let result = unsafe { WebPPictureDistortion(&pic1, &pic2, 0, results.as_mut_ptr()) };
        expect_eq!(result, 1);
        for i in 0..5 {
            expect_ne!(results[i] as f64, 99.0);
        }
        unsafe {
            WebPPictureFree(&mut pic1 as *mut _);
            WebPPictureFree(&mut pic2 as *mut _);
        }
    }

    #[gtest]
    #[cfg(not(any(feature = "webp_disable_stats", feature = "webp_reduce_size")))]
    fn test_webp_picture_distortion_null_inputs() {
        let mut out: [c_float; 5] = [0.0; 5];
        let mut picture_mu = MaybeUninit::<WebPPicture>::uninit();
        unsafe {
            expect_eq!(webp_picture_init(picture_mu.as_mut_ptr()), 1);
            let mut picture = picture_mu.assume_init();
            picture.width = 16;
            picture.height = 16;
            expect_eq!(WebPPictureAlloc(&mut picture), 1);

            expect_eq!(WebPPictureDistortion(ptr::null(), ptr::null(), 0, ptr::null_mut()), 0);
            expect_eq!(WebPPictureDistortion(ptr::null(), &picture, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture, ptr::null(), 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture, &picture, 0, ptr::null_mut()), 0);
            WebPPictureFree(&mut picture);
        }
    }

    #[gtest]
    #[cfg(not(any(feature = "webp_disable_stats", feature = "webp_reduce_size")))]
    fn test_picture_distortion_api_bad_param() {
        let mut picture_mu = MaybeUninit::<WebPPicture>::uninit();
        unsafe {
            expect_eq!(webp_picture_init(picture_mu.as_mut_ptr()), 1);
            let mut picture = picture_mu.assume_init();
            picture.width = 16;
            picture.height = 16;
            picture.colorspace = WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit;
            expect_eq!(WebPPictureAlloc(&mut picture), 1);

            for k in 0..(picture.y_stride * picture.height) as usize {
                *picture.y.add(k) = (k & 0xff) as u8;
            }
            for k in 0..(picture.uv_stride * ((picture.height + 1) / 2)) as usize {
                *picture.u.add(k) = (k & 0xff) as u8;
                *picture.v.add(k) = ((k * 3) & 0xff) as u8;
            }
            if !picture.a.is_null() {
                for k in 0..(picture.a_stride * picture.height) as usize {
                    *picture.a.add(k) = (k & 0xff) as u8;
                }
            }

            let mut out: [c_float; 5] = [0.0; 5];
            for type_ in 0..=2 {
                expect_eq!(WebPPictureDistortion(&picture, &picture, type_, out.as_mut_ptr()), 1);
                for c in 0..5 {
                    expect_ge!(out[c], 99.0);
                }
            }

            // test some non-comparability cases
            let mut picture2 = ptr::read(&picture);
            picture2.width /= 2;
            expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);

            let mut picture2 = ptr::read(&picture);
            picture2.height /= 2;
            expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);

            let mut picture2 = ptr::read(&picture);
            picture2.y = ptr::null_mut();
            expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);

            let mut picture2 = ptr::read(&picture);
            picture2.u = ptr::null_mut();
            expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);

            let mut picture2 = ptr::read(&picture);
            picture2.v = ptr::null_mut();
            expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);

            if picture.colorspace == WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit
                && !picture.a.is_null()
            {
                let mut picture2 = ptr::read(&picture);
                picture2.a = ptr::null_mut();
                expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
                expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);
            }

            WebPPictureFree(&mut picture);
        }
    }

    #[gtest]
    #[cfg(not(any(feature = "webp_disable_stats", feature = "webp_reduce_size")))]
    fn test_picture_distortion_argba_api_bad_param() {
        let mut picture_mu = MaybeUninit::<WebPPicture>::uninit();
        unsafe {
            expect_eq!(webp_picture_init(picture_mu.as_mut_ptr()), 1);
            let mut picture = picture_mu.assume_init();
            picture.width = 16;
            picture.height = 16;
            picture.use_argb = 1;
            expect_eq!(WebPPictureAlloc(&mut picture), 1);

            for k in 0..(picture.argb_stride * picture.height) as usize {
                *picture.argb.add(k) = (k as u32).wrapping_mul(148676);
            }

            let mut out: [c_float; 5] = [0.0; 5];
            for type_ in 0..=2 {
                expect_eq!(WebPPictureDistortion(&picture, &picture, type_, out.as_mut_ptr()), 1);
                for c in 0..5 {
                    expect_ge!(out[c], 99.0);
                }
            }

            let mut picture2 = ptr::read(&picture);
            picture2.argb = ptr::null_mut();
            expect_eq!(WebPPictureDistortion(&picture, &picture2, 0, out.as_mut_ptr()), 0);
            expect_eq!(WebPPictureDistortion(&picture2, &picture, 0, out.as_mut_ptr()), 0);

            WebPPictureFree(&mut picture);
        }
    }

    #[gtest]
    #[cfg(all(
        target_os = "linux",
        target_pointer_width = "64",
        not(any(feature = "webp_disable_stats", feature = "webp_reduce_size"))
    ))]
    fn test_webp_plane_distortion_large_stride_ssim() -> Result<()> {
        use crate::enc::WebPPlaneDistortion;
        use libc::c_int;

        let w: c_int = 8;
        let h: c_int = 11;
        // At `y = 6`, `(y - VP8_SSIM_KERNEL) * large_stride = 3_000_000_000` exceeds
        // `c_int::MAX`, exercising `isize` row-offset widening in both `accumulate_ssim` and
        // `ssim_get_clipped_rust`.
        let large_stride: usize = 1_000_000_000;
        let map_size: usize = h as usize * large_stride;

        // SAFETY: `mmap` with `MAP_PRIVATE | MAP_ANONYMOUS` and fd `-1` requests a fresh lazy
        // anonymous mapping of non-zero length `map_size` with no aliasing references; return
        // value is checked against `MAP_FAILED` before pointer use.
        let map = unsafe {
            libc::mmap(
                ptr::null_mut(),
                map_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if map == libc::MAP_FAILED {
            // Skip under constrained virtual address-space limits (e.g. RLIMIT_AS).
            return Ok(());
        }
        let base = map.cast::<u8>();

        let mut src_tight = vec![0u8; (w * h) as usize];
        let mut ref_tight = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            // SAFETY: `mmap` succeeded, so `[base, base + map_size)` is a single live,
            // zero-initialized (`MAP_ANONYMOUS`), `u8`-aligned allocation with exclusive access
            // during this loop, and `y * large_stride + w <= map_size <= isize::MAX as usize`.
            let row =
                unsafe { std::slice::from_raw_parts_mut(base.add(y * large_stride), w as usize) };
            for x in 0..w as usize {
                let s = ((x * 17 + y * 31) & 0xff) as u8;
                let r = ((x * 13 + y * 29 + 5) & 0xff) as u8;
                src_tight[y * w as usize + x] = s;
                ref_tight[y * w as usize + x] = r;
                row[x] = s;
            }
        }

        for type_ in [0, 1, 2] {
            let mut disto_tight: c_float = 0.0;
            let mut result_tight: c_float = 0.0;
            let mut disto_large_src: c_float = 0.0;
            let mut result_large_src: c_float = 0.0;
            expect_eq!(
                WebPPlaneDistortion(
                    src_tight.as_ptr(),
                    w as usize,
                    ref_tight.as_ptr(),
                    w as usize,
                    w,
                    h,
                    1,
                    type_,
                    &mut disto_tight,
                    &mut result_tight,
                ),
                1
            );
            expect_eq!(
                WebPPlaneDistortion(
                    base.cast_const(),
                    large_stride,
                    ref_tight.as_ptr(),
                    w as usize,
                    w,
                    h,
                    1,
                    type_,
                    &mut disto_large_src,
                    &mut result_large_src,
                ),
                1
            );
            expect_float_eq!(disto_tight, disto_large_src, "src large_stride, type={type_}");
            expect_float_eq!(result_tight, result_large_src, "src large_stride, type={type_}");

            let mut disto_rev_tight: c_float = 0.0;
            let mut result_rev_tight: c_float = 0.0;
            let mut disto_large_ref: c_float = 0.0;
            let mut result_large_ref: c_float = 0.0;
            expect_eq!(
                WebPPlaneDistortion(
                    ref_tight.as_ptr(),
                    w as usize,
                    src_tight.as_ptr(),
                    w as usize,
                    w,
                    h,
                    1,
                    type_,
                    &mut disto_rev_tight,
                    &mut result_rev_tight,
                ),
                1
            );
            expect_eq!(
                WebPPlaneDistortion(
                    ref_tight.as_ptr(),
                    w as usize,
                    base.cast_const(),
                    large_stride,
                    w,
                    h,
                    1,
                    type_,
                    &mut disto_large_ref,
                    &mut result_large_ref,
                ),
                1
            );
            expect_float_eq!(disto_rev_tight, disto_large_ref, "ref large_stride, type={type_}");
            expect_float_eq!(result_rev_tight, result_large_ref, "ref large_stride, type={type_}");
        }

        // SAFETY: `map` and `map_size` match the successful `mmap` call above, and `base`/`row`
        // are no longer accessed afterwards.
        unsafe {
            libc::munmap(map, map_size);
        }
        Ok(())
    }
}
