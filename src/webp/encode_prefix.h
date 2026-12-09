// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//   Same as encode.h but with the R_WebP* prefix instead of WebP*.
//
// Author: Skal (pascal.massimino@gmail.com)

#ifndef WEBP_WEBP_ENCODE_PREFIX_H_
#define WEBP_WEBP_ENCODE_PREFIX_H_

#include <stddef.h>

// Defines WebPConfig, WebPPicture etc. with the same include guard as libwebp.
// This way libwebp may or may not be linked in the same binary as
// libwebp_rust_rewrite.
#include "./encode.h"        // IWYU pragma: export
#include "./types.h"         // IWYU pragma: export
#include "./types_prefix.h"  // IWYU pragma: export

#ifdef __cplusplus
extern "C" {
#endif

// Return the encoder's version number, packed in hexadecimal using 8bits for
// each of major/minor/revision. E.g: v2.5.7 is 0x020507.
WEBP_EXTERN int R_WebPGetEncoderVersion(void);

//------------------------------------------------------------------------------
// One-stop-shop call! No questions asked:

// Returns the size of the compressed data (pointed to by *output), or 0 if
// an error occurred. The compressed data must be released by the caller
// using the call 'R_WebPFree(*output)'.
// These functions compress using the lossy format, and the quality_factor
// can go from 0 (smaller output, lower quality) to 100 (best quality,
// larger output).
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeRGB(const uint8_t* rgb, int width,
                                                  int height, int stride,
                                                  float quality_factor,
                                                  uint8_t** output);
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeBGR(const uint8_t* bgr, int width,
                                                  int height, int stride,
                                                  float quality_factor,
                                                  uint8_t** output);
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeRGBA(const uint8_t* rgba,
                                                   int width, int height,
                                                   int stride,
                                                   float quality_factor,
                                                   uint8_t** output);
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeBGRA(const uint8_t* bgra,
                                                   int width, int height,
                                                   int stride,
                                                   float quality_factor,
                                                   uint8_t** output);

// These functions are the equivalent of the above, but compressing in a
// lossless manner. Files are usually larger than lossy format, but will
// not suffer any compression loss.
// Note these functions, like the lossy versions, use the library's default
// settings. For lossless this means 'exact' is disabled. RGB values in fully
// transparent areas (that is, areas with alpha values equal to 0) will be
// modified to improve compression. To avoid this, use R_WebPEncode() and set
// WebPConfig::exact to 1.
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeLosslessRGB(const uint8_t* rgb,
                                                          int width, int height,
                                                          int stride,
                                                          uint8_t** output);
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeLosslessBGR(const uint8_t* bgr,
                                                          int width, int height,
                                                          int stride,
                                                          uint8_t** output);
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeLosslessRGBA(
    const uint8_t* rgba, int width, int height, int stride, uint8_t** output);
WEBP_NODISCARD WEBP_EXTERN size_t R_WebPEncodeLosslessBGRA(
    const uint8_t* bgra, int width, int height, int stride, uint8_t** output);

//------------------------------------------------------------------------------
// Coding parameters

// Internal, version-checked, entry point
WEBP_NODISCARD WEBP_EXTERN int R_WebPConfigInitInternal(WebPConfig*, WebPPreset,
                                                        float, int);

// Should always be called, to initialize a fresh WebPConfig structure before
// modification. Returns false in case of version mismatch. R_WebPConfigInit()
// must have succeeded before using the 'config' object.
// Note that the default values are lossless=0 and quality=75.
WEBP_NODISCARD static WEBP_INLINE int R_WebPConfigInit(WebPConfig* config) {
  return R_WebPConfigInitInternal(config, WEBP_PRESET_DEFAULT, 75.f,
                                  WEBP_ENCODER_ABI_VERSION);
}

// This function will initialize the configuration according to a predefined
// set of parameters (referred to by 'preset') and a given quality factor.
// This function can be called as a replacement to R_WebPConfigInit(). Will
// return false in case of error.
WEBP_NODISCARD static WEBP_INLINE int R_WebPConfigPreset(WebPConfig* config,
                                                         WebPPreset preset,
                                                         float quality) {
  return R_WebPConfigInitInternal(config, preset, quality,
                                  WEBP_ENCODER_ABI_VERSION);
}

// Activate the lossless compression mode with the desired efficiency level
// between 0 (fastest, lowest compression) and 9 (slower, best compression).
// A good default level is '6', providing a fair tradeoff between compression
// speed and final compressed size.
// This function will overwrite several fields from config: 'method', 'quality'
// and 'lossless'. Returns false in case of parameter error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPConfigLosslessPreset(WebPConfig* config,
                                                          int level);

// Returns true if 'config' is non-NULL and all configuration parameters are
// within their valid ranges.
WEBP_NODISCARD WEBP_EXTERN int R_WebPValidateConfig(const WebPConfig* config);

//------------------------------------------------------------------------------
// Input / Output

// The following must be called first before any use.
WEBP_EXTERN void R_WebPMemoryWriterInit(WebPMemoryWriter* writer);

// The following must be called to deallocate writer->mem memory. The 'writer'
// object itself is not deallocated.
WEBP_EXTERN void R_WebPMemoryWriterClear(WebPMemoryWriter* writer);
// The custom writer to be used with WebPMemoryWriter as custom_ptr. Upon
// completion, writer.mem and writer.size will hold the coded data.
// writer.mem must be freed by calling R_WebPMemoryWriterClear.
WEBP_NODISCARD WEBP_EXTERN int R_WebPMemoryWrite(const uint8_t* data,
                                                 size_t data_size,
                                                 const WebPPicture* picture);

// Internal, version-checked, entry point
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureInitInternal(WebPPicture*, int);

// Should always be called, to initialize the structure. Returns false in case
// of version mismatch. R_WebPPictureInit() must have succeeded before using the
// 'picture' object.
// Note that, by default, use_argb is false and colorspace is WEBP_YUV420.
WEBP_NODISCARD static WEBP_INLINE int R_WebPPictureInit(WebPPicture* picture) {
  return R_WebPPictureInitInternal(picture, WEBP_ENCODER_ABI_VERSION);
}

//------------------------------------------------------------------------------
// WebPPicture utils

// Convenience allocation / deallocation based on picture->width/height:
// Allocate y/u/v buffers as per colorspace/width/height specification.
// Note! This function will free the previous buffer if needed.
// Returns false in case of memory error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureAlloc(WebPPicture* picture);

// Release the memory allocated by R_WebPPictureAlloc() or
// R_WebPPictureImport*(). Note that this function does _not_ free the memory
// used by the 'picture' object itself. Besides memory (which is reclaimed) all
// other fields of 'picture' are preserved.
WEBP_EXTERN void R_WebPPictureFree(WebPPicture* picture);

// Copy the pixels of *src into *dst, using R_WebPPictureAlloc. Upon return,
// *dst will fully own the copied pixels (this is not a view). The 'dst' picture
// need not be initialized as its content is overwritten. Returns false in case
// of memory allocation error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureCopy(const WebPPicture* src,
                                                 WebPPicture* dst);

// Compute the single distortion for packed planes of samples.
// 'src' will be compared to 'ref', and the raw distortion stored into
// '*distortion'. The refined metric (log(MSE), log(1 - ssim),...' will be
// stored in '*result'.
// 'x_step' is the horizontal stride (in bytes) between samples.
// 'src/ref_stride' is the byte distance between rows.
// Returns false in case of error (bad parameter, memory allocation error, ...).
WEBP_NODISCARD WEBP_EXTERN int R_WebPPlaneDistortion(
    const uint8_t* src, size_t src_stride, const uint8_t* ref,
    size_t ref_stride, int width, int height, size_t x_step,
    int type,  // 0 = PSNR, 1 = SSIM, 2 = LSIM
    float* distortion, float* result);

// Compute PSNR, SSIM or LSIM distortion metric between two pictures. Results
// are in dB, stored in result[] in the B/G/R/A/All order. The distortion is
// always performed using ARGB samples. Hence if the input is YUV(A), the
// picture will be internally converted to ARGB (just for the measurement).
// Warning: this function is rather CPU-intensive.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureDistortion(
    const WebPPicture* src, const WebPPicture* ref,
    int metric_type,  // 0 = PSNR, 1 = SSIM, 2 = LSIM
    float result[5]);

// self-crops a picture to the rectangle defined by top/left/width/height.
// Returns false in case of memory allocation error, or if the rectangle is
// outside of the source picture.
// The rectangle for the view is defined by the top-left corner pixel
// coordinates (left, top) as well as its width and height. This rectangle
// must be fully be comprised inside the 'src' source picture. If the source
// picture uses the YUV420 colorspace, the top and left coordinates will be
// snapped to even values.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureCrop(WebPPicture* picture, int left,
                                                 int top, int width,
                                                 int height);

// Extracts a view from 'src' picture into 'dst'. The rectangle for the view
// is defined by the top-left corner pixel coordinates (left, top) as well
// as its width and height. This rectangle must be fully be comprised inside
// the 'src' source picture. If the source picture uses the YUV420 colorspace,
// the top and left coordinates will be snapped to even values.
// Picture 'src' must out-live 'dst' picture. Self-extraction of view is allowed
// ('src' equal to 'dst') as a mean of fast-cropping (but note that doing so,
// the original dimension will be lost). Picture 'dst' need not be initialized
// with R_WebPPictureInit() if it is different from 'src', since its content
// will be overwritten. Returns false in case of invalid parameters.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureView(const WebPPicture* src,
                                                 int left, int top, int width,
                                                 int height, WebPPicture* dst);

// Returns true if the 'picture' is actually a view and therefore does
// not own the memory for pixels.
WEBP_EXTERN int R_WebPPictureIsView(const WebPPicture* picture);

// Rescale a picture to new dimension width x height.
// If either 'width' or 'height' (but not both) is 0 the corresponding
// dimension will be calculated preserving the aspect ratio.
// No gamma correction is applied.
// Returns false in case of error (invalid parameter or insufficient memory).
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureRescale(WebPPicture* picture,
                                                    int width, int height);

// Colorspace conversion function to import RGB samples.
// Previous buffer will be free'd, if any.
// *rgb buffer should have a size of at least height * rgb_stride.
// Returns false in case of memory error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureImportRGB(WebPPicture* picture,
                                                      const uint8_t* rgb,
                                                      int rgb_stride);
// Same, but for RGBA buffer.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureImportRGBA(WebPPicture* picture,
                                                       const uint8_t* rgba,
                                                       int rgba_stride);
// Same, but for RGBA buffer. Imports the RGB direct from the 32-bit format
// input buffer ignoring the alpha channel. Avoids needing to copy the data
// to a temporary 24-bit RGB buffer to import the RGB only.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureImportRGBX(WebPPicture* picture,
                                                       const uint8_t* rgbx,
                                                       int rgbx_stride);

// Variants of the above, but taking BGR(A|X) input.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureImportBGR(WebPPicture* picture,
                                                      const uint8_t* bgr,
                                                      int bgr_stride);
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureImportBGRA(WebPPicture* picture,
                                                       const uint8_t* bgra,
                                                       int bgra_stride);
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureImportBGRX(WebPPicture* picture,
                                                       const uint8_t* bgrx,
                                                       int bgrx_stride);

// Converts picture->argb data to the YUV420A format. The 'colorspace'
// parameter is deprecated and should be equal to WEBP_YUV420.
// Upon return, picture->use_argb is set to false. The presence of real
// non-opaque transparent values is detected, and 'colorspace' will be
// adjusted accordingly. Note that this method is lossy.
// Returns false in case of error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureARGBToYUVA(
    WebPPicture* picture, WebPEncCSP /*colorspace = WEBP_YUV420*/);

// Same as R_WebPPictureARGBToYUVA(), but the conversion is done using
// pseudo-random dithering with a strength 'dithering' between
// 0.0 (no dithering) and 1.0 (maximum dithering). This is useful
// for photographic picture.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureARGBToYUVADithered(
    WebPPicture* picture, WebPEncCSP colorspace, float dithering);

// Performs 'sharp' RGBA->YUVA420 downsampling and colorspace conversion
// Downsampling is handled with extra care in case of color clipping. This
// method is roughly 2x slower than R_WebPPictureARGBToYUVA() but produces
// better and sharper YUV representation. Returns false in case of error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureSharpARGBToYUVA(
    WebPPicture* picture);
// kept for backward compatibility:
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureSmartARGBToYUVA(
    WebPPicture* picture);

// Converts picture->yuv to picture->argb and sets picture->use_argb to true.
// The input format must be YUV_420 or YUV_420A. The conversion from YUV420 to
// ARGB incurs a small loss too.
// Note that the use of this colorspace is discouraged if one has access to the
// raw ARGB samples, since using YUV420 is comparatively lossy.
// Returns false in case of error.
WEBP_NODISCARD WEBP_EXTERN int R_WebPPictureYUVAToARGB(WebPPicture* picture);

// Helper function: given a width x height plane of RGBA or YUV(A) samples
// clean-up or smoothen the YUV or RGB samples under fully transparent area,
// to help compressibility (no guarantee, though).
WEBP_EXTERN void R_WebPCleanupTransparentArea(WebPPicture* picture);

// Scan the picture 'picture' for the presence of non fully opaque alpha values.
// Returns true in such case. Otherwise returns false (indicating that the
// alpha plane can be ignored altogether e.g.).
WEBP_EXTERN int R_WebPPictureHasTransparency(const WebPPicture* picture);

// Remove the transparency information (if present) by blending the color with
// the background color 'background_rgb' (specified as 24bit RGB triplet).
// After this call, all alpha values are reset to 0xff.
WEBP_EXTERN void R_WebPBlendAlpha(WebPPicture* picture,
                                  uint32_t background_rgb);

//------------------------------------------------------------------------------
// Main call

// Main encoding call, after config and picture have been initialized.
// 'picture' must be less than 16384x16384 in dimension (cf WEBP_MAX_DIMENSION),
// and the 'config' object must be a valid one.
// Returns false in case of error, true otherwise.
// In case of error, picture->error_code is updated accordingly.
// 'picture' can hold the source samples in both YUV(A) or ARGB input, depending
// on the value of 'picture->use_argb'. It is highly recommended to use
// the former for lossy encoding, and the latter for lossless encoding
// (when config.lossless is true). Automatic conversion from one format to
// another is provided but they both incur some loss.
WEBP_NODISCARD WEBP_EXTERN int R_WebPEncode(const WebPConfig* config,
                                            WebPPicture* picture);

//------------------------------------------------------------------------------

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // WEBP_WEBP_ENCODE_PREFIX_H_
