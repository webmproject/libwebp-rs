// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Coding tools configuration

use crate::webp::encode::{WebPConfig, WebPImageHint, WebPPreset, WEBP_ENCODER_ABI_VERSION};
use crate::webp::types::webp_abi_is_incompatible;
use libc::{c_float, c_int};

//------------------------------------------------------------------------------
// WebPConfig
//------------------------------------------------------------------------------

/// Internal, version-checked, entry point
#[must_use]
#[unsafe(export_name = prefix!(WebPConfigInitInternal))]
pub unsafe extern "C" fn WebPConfigInitInternal(
    config: *mut WebPConfig,
    preset: WebPPreset,
    quality: c_float,
    version: c_int,
) -> c_int {
    if (webp_abi_is_incompatible(version, WEBP_ENCODER_ABI_VERSION)) {
        return 0; // caller/system version mismatch!
    }
    if config.is_null() {
        return 0;
    }
    let config = unsafe { &mut *config };

    config.quality = quality;
    config.target_size = 0;
    config.target_psnr = 0.;
    config.method = 4;
    config.sns_strength = 50;
    config.filter_strength = 60; // mid-filtering
    config.filter_sharpness = 0;
    config.filter_type = 1; // default: strong (so U/V is filtered too)
    config.partitions = 0;
    config.segments = 4;
    config.pass = 1;
    config.qmin = 0;
    config.qmax = 100;
    config.show_compressed = 0;
    config.preprocessing = 0;
    config.autofilter = 0;
    config.partition_limit = 0;
    config.alpha_compression = 1;
    config.alpha_filtering = 1;
    config.alpha_quality = 100;
    config.lossless = 0;
    config.exact = 0;
    config.image_hint = WebPImageHint::WebPHintDefault;
    config.emulate_jpeg_size = 0;
    config.thread_level = 0;
    config.low_memory = 0;
    config.near_lossless = 100;
    config.use_sharp_yuv = 0;

    // TODO(skal): tune.
    match preset {
        WebPPreset::WebpPresetPicture => {
            config.sns_strength = 80;
            config.filter_sharpness = 4;
            config.filter_strength = 35;
            config.preprocessing &= !2; // no dithering
        }
        WebPPreset::WebpPresetPhoto => {
            config.sns_strength = 80;
            config.filter_sharpness = 3;
            config.filter_strength = 30;
            config.preprocessing |= 2;
        }
        WebPPreset::WebpPresetDrawing => {
            config.sns_strength = 25;
            config.filter_sharpness = 6;
            config.filter_strength = 10;
        }
        WebPPreset::WebpPresetIcon => {
            config.sns_strength = 0;
            config.filter_strength = 0; // disable filtering to retain sharpness
            config.preprocessing &= !2; // no dithering
        }
        WebPPreset::WebpPresetText => {
            config.sns_strength = 0;
            config.filter_strength = 0; // disable filtering to retain sharpness
            config.preprocessing &= !2; // no dithering
            config.segments = 2;
        }
        WebPPreset::WebpPresetDefault => {}
    }
    unsafe { WebPValidateConfig(config) }
}

/// Returns true if 'config' is non-NULL and all configuration parameters are
/// within their valid ranges.
#[must_use]
#[unsafe(export_name = prefix!(WebPValidateConfig))]
pub unsafe extern "C" fn WebPValidateConfig(config: *const WebPConfig) -> c_int {
    if config.is_null() {
        return 0;
    }
    unsafe {
        // Written as negated conditions so that NaN is rejected too.
        if !((*config).quality >= 0. && (*config).quality <= 100.) {
            return 0;
        }
        if (*config).target_size < 0 {
            return 0;
        }
        if !((*config).target_psnr >= 0.) {
            return 0;
        }
        if (*config).method < 0 || (*config).method > 6 {
            return 0;
        }
        if (*config).segments < 1 || (*config).segments > 4 {
            return 0;
        }
        if (*config).sns_strength < 0 || (*config).sns_strength > 100 {
            return 0;
        }
        if (*config).filter_strength < 0 || (*config).filter_strength > 100 {
            return 0;
        }
        if (*config).filter_sharpness < 0 || (*config).filter_sharpness > 7 {
            return 0;
        }
        if (*config).filter_type < 0 || (*config).filter_type > 1 {
            return 0;
        }
        if (*config).autofilter < 0 || (*config).autofilter > 1 {
            return 0;
        }
        if (*config).pass < 1 || (*config).pass > 10 {
            return 0;
        }
        if (*config).qmin < 0 || (*config).qmax > 100 || (*config).qmin > (*config).qmax {
            return 0;
        }
        if (*config).show_compressed < 0 || (*config).show_compressed > 1 {
            return 0;
        }
        if (*config).preprocessing < 0 || (*config).preprocessing > 7 {
            return 0;
        }
        if (*config).partitions < 0 || (*config).partitions > 3 {
            return 0;
        }
        if (*config).partition_limit < 0 || (*config).partition_limit > 100 {
            return 0;
        }
        if (*config).alpha_compression < 0 || (*config).alpha_compression > 1 {
            return 0;
        }
        if (*config).alpha_filtering < 0 || (*config).alpha_filtering > 2 {
            return 0;
        }
        if (*config).alpha_quality < 0 || (*config).alpha_quality > 100 {
            return 0;
        }
        if (*config).lossless < 0 || (*config).lossless > 1 {
            return 0;
        }
        if (*config).near_lossless < 0 || (*config).near_lossless > 100 {
            return 0;
        }
        let image_hint = *(&raw const (*config).image_hint as *const c_int);
        if image_hint < 0 || image_hint >= WebPImageHint::WebPHintLast as c_int {
            return 0;
        }
        if (*config).emulate_jpeg_size < 0 || (*config).emulate_jpeg_size > 1 {
            return 0;
        }
        if (*config).thread_level < 0 || (*config).thread_level > 1 {
            return 0;
        }
        if (*config).low_memory < 0 || (*config).low_memory > 1 {
            return 0;
        }
        if (*config).exact < 0 || (*config).exact > 1 {
            return 0;
        }
        if (*config).use_sharp_yuv < 0 || (*config).use_sharp_yuv > 1 {
            return 0;
        }
    }

    1
}

//------------------------------------------------------------------------------

const MAX_LEVEL: usize = 9;

/// Mapping between -z level and -m / -q parameter settings.
struct LosslessPreset {
    method: u8,
    quality: u8,
}

const LOSSLESS_PRESETS: [LosslessPreset; MAX_LEVEL + 1] = [
    LosslessPreset { method: 0, quality: 0 },
    LosslessPreset { method: 1, quality: 20 },
    LosslessPreset { method: 2, quality: 25 },
    LosslessPreset { method: 3, quality: 30 },
    LosslessPreset { method: 3, quality: 50 },
    LosslessPreset { method: 4, quality: 50 },
    LosslessPreset { method: 4, quality: 75 },
    LosslessPreset { method: 4, quality: 90 },
    LosslessPreset { method: 5, quality: 90 },
    LosslessPreset { method: 6, quality: 100 },
];

/// Activate the lossless compression mode with the desired efficiency level
/// between 0 (fastest, lowest compression) and 9 (slower, best compression).
/// A good default level is '6', providing a fair tradeoff between compression
/// speed and final compressed size.
/// This function will overwrite several fields from config: 'method', 'quality'
/// and 'lossless'. Returns false in case of parameter error.
#[must_use]
#[unsafe(export_name = prefix!(WebPConfigLosslessPreset))]
pub unsafe extern "C" fn WebPConfigLosslessPreset(config: *mut WebPConfig, level: c_int) -> c_int {
    if config.is_null() || level < 0 || level > MAX_LEVEL as c_int {
        return 0;
    }
    let config = unsafe { &mut *config };
    config.lossless = 1;
    config.method = LOSSLESS_PRESETS[level as usize].method as c_int;
    config.quality = LOSSLESS_PRESETS[level as usize].quality as c_float;
    1
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::webp::encode::{WebPConfig, WebPImageHint, WebPPreset, WEBP_ENCODER_ABI_VERSION};
    use googletest::prelude::*;

    #[gtest]
    fn test_web_p_config_init_internal() {
        unsafe {
            let mut config: WebPConfig = std::mem::zeroed();

            // Test with null config
            let res = WebPConfigInitInternal(
                std::ptr::null_mut(),
                WebPPreset::WebpPresetDefault,
                75.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 0);

            // Test with incompatible version
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetDefault,
                75.0,
                WEBP_ENCODER_ABI_VERSION + 0x100,
            );
            expect_eq!(res, 0);

            // Test Default Preset
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetDefault,
                75.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 1);
            expect_eq!(config.quality, 75.0);
            expect_eq!(config.method, 4);
            expect_eq!(config.image_hint, WebPImageHint::WebPHintDefault);
            expect_eq!(config.segments, 4);
            expect_eq!(config.preprocessing, 0);

            // Test Picture Preset
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetPicture,
                80.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 1);
            expect_eq!(config.sns_strength, 80);
            expect_eq!(config.filter_sharpness, 4);
            expect_eq!(config.filter_strength, 35);
            expect_eq!(config.segments, 4);
            expect_eq!(config.preprocessing, 0);

            // Test Photo Preset
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetPhoto,
                80.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 1);
            expect_eq!(config.sns_strength, 80);
            expect_eq!(config.filter_sharpness, 3);
            expect_eq!(config.filter_strength, 30);
            expect_eq!(config.segments, 4);
            expect_eq!(config.preprocessing, 2);

            // Test Drawing Preset
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetDrawing,
                80.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 1);
            expect_eq!(config.sns_strength, 25);
            expect_eq!(config.filter_sharpness, 6);
            expect_eq!(config.filter_strength, 10);
            expect_eq!(config.segments, 4);
            expect_eq!(config.preprocessing, 0);

            // Test Icon Preset
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetIcon,
                80.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 1);
            expect_eq!(config.sns_strength, 0);
            expect_eq!(config.filter_strength, 0);
            expect_eq!(config.segments, 4);
            expect_eq!(config.preprocessing, 0);

            // Test Text Preset
            let res = WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetText,
                80.0,
                WEBP_ENCODER_ABI_VERSION,
            );
            expect_eq!(res, 1);
            expect_eq!(config.sns_strength, 0);
            expect_eq!(config.filter_strength, 0);
            expect_eq!(config.segments, 2);
            expect_eq!(config.preprocessing, 0);
        }
    }

    #[gtest]
    fn test_web_p_validate_config() {
        unsafe {
            let mut config: WebPConfig = std::mem::zeroed();
            WebPConfigInitInternal(
                &mut config,
                WebPPreset::WebpPresetDefault,
                75.0,
                WEBP_ENCODER_ABI_VERSION,
            );

            // Test with null config
            expect_eq!(WebPValidateConfig(std::ptr::null_mut()), 0);

            // Valid config
            expect_eq!(WebPValidateConfig(&config), 1);

            // Test invalid quality
            let original = config.quality;
            config.quality = -1.0;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.quality = 101.0;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.quality = original;

            // Test invalid target_size
            let original = config.target_size;
            config.target_size = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.target_size = original;

            // Test invalid target_psnr
            let original = config.target_psnr;
            config.target_psnr = -1.0;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.target_psnr = original;

            // Test invalid method
            let original = config.method;
            config.method = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.method = 7;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.method = original;

            // Test invalid segments
            let original = config.segments;
            config.segments = 0;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.segments = 5;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.segments = original;

            // Test invalid sns_strength
            let original = config.sns_strength;
            config.sns_strength = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.sns_strength = 101;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.sns_strength = original;

            // Test invalid filter_strength
            let original = config.filter_strength;
            config.filter_strength = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.filter_strength = 101;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.filter_strength = original;

            // Test invalid filter_sharpness
            let original = config.filter_sharpness;
            config.filter_sharpness = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.filter_sharpness = 8;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.filter_sharpness = original;

            // Test invalid filter_type
            let original = config.filter_type;
            config.filter_type = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.filter_type = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.filter_type = original;

            // Test invalid autofilter
            let original = config.autofilter;
            config.autofilter = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.autofilter = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.autofilter = original;

            // Test invalid pass
            let original = config.pass;
            config.pass = 0;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.pass = 11;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.pass = original;

            // Test invalid qmin/qmax
            let original_min = config.qmin;
            let original_max = config.qmax;
            config.qmin = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.qmin = original_min;
            config.qmax = 101;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.qmax = original_max;
            config.qmin = 50;
            config.qmax = 40;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.qmin = original_min;
            config.qmax = original_max;

            // Test invalid show_compressed
            let original = config.show_compressed;
            config.show_compressed = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.show_compressed = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.show_compressed = original;

            // Test invalid preprocessing
            let original = config.preprocessing;
            config.preprocessing = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.preprocessing = 8;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.preprocessing = original;

            // Test invalid partitions
            let original = config.partitions;
            config.partitions = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.partitions = 4;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.partitions = original;

            // Test invalid partition_limit
            let original = config.partition_limit;
            config.partition_limit = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.partition_limit = 101;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.partition_limit = original;

            // Test invalid alpha_compression
            let original = config.alpha_compression;
            config.alpha_compression = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.alpha_compression = original;

            // Test invalid alpha_filtering
            let original = config.alpha_filtering;
            config.alpha_filtering = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.alpha_filtering = original;

            // Test invalid alpha_quality
            let original = config.alpha_quality;
            config.alpha_quality = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.alpha_quality = 101;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.alpha_quality = original;

            // Test invalid lossless
            let original = config.lossless;
            config.lossless = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.lossless = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.lossless = original;

            // Test invalid near_lossless
            let original = config.near_lossless;
            config.near_lossless = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.near_lossless = 101;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.near_lossless = original;

            // Test invalid image_hint
            let original = config.image_hint;
            config.image_hint = WebPImageHint::WebPHintLast;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.image_hint = original;

            // Test invalid emulate_jpeg_size
            let original = config.emulate_jpeg_size;
            config.emulate_jpeg_size = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.emulate_jpeg_size = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.emulate_jpeg_size = original;

            // Test invalid thread_level
            let original = config.thread_level;
            config.thread_level = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.thread_level = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.thread_level = original;

            // Test invalid low_memory
            let original = config.low_memory;
            config.low_memory = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.low_memory = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.low_memory = original;

            // Test invalid exact
            let original = config.exact;
            config.exact = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.exact = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.exact = original;

            // Test invalid use_sharp_yuv
            let original = config.use_sharp_yuv;
            config.use_sharp_yuv = -1;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.use_sharp_yuv = 2;
            expect_eq!(WebPValidateConfig(&config), 0);
            config.use_sharp_yuv = original;
        }
    }

    #[gtest]
    fn test_web_p_config_lossless_preset() {
        let mut config: WebPConfig = unsafe { std::mem::zeroed() };

        // Test null config
        expect_eq!(unsafe { WebPConfigLosslessPreset(std::ptr::null_mut(), 0) }, 0);

        // Test invalid levels
        expect_eq!(unsafe { WebPConfigLosslessPreset(&mut config, -1) }, 0);
        expect_eq!(unsafe { WebPConfigLosslessPreset(&mut config, 10) }, 0);

        // Test valid level 0
        expect_eq!(unsafe { WebPConfigLosslessPreset(&mut config, 0) }, 1);
        expect_eq!(config.lossless, 1);
        expect_eq!(config.method, 0);
        expect_eq!(config.quality, 0.0);

        // Test valid level 9
        expect_eq!(unsafe { WebPConfigLosslessPreset(&mut config, 9) }, 1);
        expect_eq!(config.lossless, 1);
        expect_eq!(config.method, 6);
        expect_eq!(config.quality, 100.0);
    }
}
