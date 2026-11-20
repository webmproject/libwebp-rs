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
    use crate::utils::{check_size_arguments_overflow, try_vec_filled};
    use crate::webp::encode::{webp_picture_init, WebPPicture};
    use libc::{c_double, c_float, c_int, size_t};
    use std::mem::MaybeUninit;
    use std::ptr;

    type AccumulateFunc = fn(*const u8, c_int, *const u8, c_int, c_int, c_int) -> c_double;

    //------------------------------------------------------------------------------
    // local-min distortion
    //
    // For every pixel in the *reference* picture, we search for the local best
    // match in the compressed image. This is not a symmetrical measure.

    /// search radius. Shouldn't be too large.
    const RADIUS: c_int = 2;

    fn accumulate_lsim(
        src: *const u8,
        src_stride: c_int,
        ref_: *const u8,
        ref_stride: c_int,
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
                    unsafe { *ref_.add(y as usize * ref_stride as usize + x as usize) } as c_double;
                for j in y_0..y_1 {
                    let s = unsafe { src.add(j as usize * src_stride as usize) };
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
        src_stride: c_int,
        mut ref_: *const u8,
        ref_stride: c_int,
        w: c_int,
        h: c_int,
    ) -> c_double {
        let mut total_sse: c_double = 0.;
        for y in 0..h {
            unsafe {
                total_sse += VP8AccumulateSSE.expect("VP8AccumulateSSE must be set")(src, ref_, w)
                    as c_double;
                src = src.offset(src_stride as isize);
                ref_ = ref_.offset(ref_stride as isize);
            }
        }
        total_sse
    }

    //------------------------------------------------------------------------------

    fn accumulate_ssim(
        src: *const u8,
        src_stride: c_int,
        ref_: *const u8,
        ref_stride: c_int,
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
                let off1 = x - VP8_SSIM_KERNEL + (y - VP8_SSIM_KERNEL) * src_stride;
                let off2 = x - VP8_SSIM_KERNEL + (y - VP8_SSIM_KERNEL) * ref_stride;
                sum += unsafe {
                    VP8SSIMGet.expect("VP8SSIMGet must be set")(
                        src.offset(off1 as isize),
                        src_stride,
                        ref_.offset(off2 as isize),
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
        src_stride: size_t,
        mut ref_: *const u8,
        ref_stride: size_t,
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
            || src_stride < x_step * width as usize
            || ref_stride < x_step * width as usize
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
            if width <= 0 || height <= 0 {
                return 0;
            }
            let Some(plane_size) = (width as usize).checked_mul(height as usize) else {
                return 0;
            };
            let Some(total_size) = plane_size.checked_mul(2) else {
                return 0;
            };
            if !check_size_arguments_overflow(total_size as u64, 1) {
                return 0;
            }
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
            ref_ = tmp2.as_ptr();
        }
        unsafe {
            *distortion = metric(src, width, ref_, width, width, height) as c_float;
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
    use libc::{c_float, c_int};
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
}
