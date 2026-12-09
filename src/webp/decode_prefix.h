// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//  Same as decode.h but with the R_WebP* prefix instead of WebP*.
//
// Author: Skal (pascal.massimino@gmail.com)

#ifndef WEBP_WEBP_DECODE_PREFIX_H_
#define WEBP_WEBP_DECODE_PREFIX_H_

#include <stddef.h>

// Defines WebPDecBuffer etc. with the same include guard as libwebp. This way
// libwebp may or may not be linked in the same binary as libwebp_rust_rewrite.
#include "./decode.h"        // IWYU pragma: export
#include "./types.h"         // IWYU pragma: export
#include "./types_prefix.h"  // IWYU pragma: export

WEBP_ASSUME_UNSAFE_INDEXABLE_ABI

#ifdef __cplusplus
extern "C" {
#endif

// Return the decoder's version number, packed in hexadecimal using 8bits for
// each of major/minor/revision. E.g: v2.5.7 is 0x020507.
WEBP_EXTERN int R_WebPGetDecoderVersion(void);

// Retrieve basic header information: width, height.
// This function will also validate the header, returning true on success,
// false otherwise. '*width' and '*height' are only valid on successful return.
// Pointers 'width' and 'height' can be passed NULL if deemed irrelevant.
// Note: The following chunk sequences (before the raw VP8/VP8L data) are
// considered valid by this function:
// RIFF + VP8(L)
// RIFF + VP8X + (optional chunks) + VP8(L)
// ALPH + VP8 <-- Not a valid WebP format: only allowed for internal purpose.
// VP8(L)     <-- Not a valid WebP format: only allowed for internal purpose.
WEBP_NODISCARD WEBP_EXTERN int R_WebPGetInfo(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height);

// Decodes WebP images pointed to by 'data' and returns RGBA samples, along
// with the dimensions in *width and *height. The ordering of samples in
// memory is R, G, B, A, R, G, B, A... in scan order (endian-independent).
// The returned pointer should be deleted calling R_WebPFree().
// Returns NULL in case of error.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeRGBA(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height);

// Same as R_WebPDecodeRGBA, but returning A, R, G, B, A, R, G, B... ordered
// data.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeARGB(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height);

// Same as R_WebPDecodeRGBA, but returning B, G, R, A, B, G, R, A... ordered
// data.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeBGRA(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height);

// Same as R_WebPDecodeRGBA, but returning R, G, B, R, G, B... ordered data.
// If the bitstream contains transparency, it is ignored.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeRGB(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height);

// Same as R_WebPDecodeRGB, but returning B, G, R, B, G, R... ordered data.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeBGR(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height);

// Decode WebP images pointed to by 'data' to Y'UV format(*). The pointer
// returned is the Y samples buffer. Upon return, *u and *v will point to
// the U and V chroma data. These U and V buffers need NOT be passed to
// R_WebPFree(), unlike the returned Y luma one. The dimension of the U and V
// planes are both (*width + 1) / 2 and (*height + 1) / 2.
// Upon return, the Y buffer has a stride returned as '*stride', while U and V
// have a common stride returned as '*uv_stride'.
// 'width' and 'height' may be NULL, the other pointers must not be.
// Returns NULL in case of error.
// (*) Also named Y'CbCr. See: https://en.wikipedia.org/wiki/YCbCr
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeYUV(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    int* width, int* height, uint8_t** u, uint8_t** v, int* stride,
    int* uv_stride);

// These five functions are variants of the above ones, that decode the image
// directly into a pre-allocated buffer 'output_buffer'. The maximum storage
// available in this buffer is indicated by 'output_buffer_size'. If this
// storage is not sufficient (or an error occurred), NULL is returned.
// Otherwise, output_buffer is returned, for convenience.
// The parameter 'output_stride' specifies the distance (in bytes)
// between scanlines. Hence, output_buffer_size is expected to be at least
// output_stride x picture-height. A negative stride can be used to flip
// the image vertically. In this case, the 'output_buffer' should point to
// the start of the last row of the allocated buffer, and 'output_buffer_size'
// should be at least abs(output_stride) x picture-height.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeRGBAInto(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    uint8_t* WEBP_COUNTED_BY(output_buffer_size) output_buffer,
    size_t output_buffer_size, int output_stride);
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeARGBInto(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    uint8_t* WEBP_COUNTED_BY(output_buffer_size) output_buffer,
    size_t output_buffer_size, int output_stride);
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeBGRAInto(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    uint8_t* WEBP_COUNTED_BY(output_buffer_size) output_buffer,
    size_t output_buffer_size, int output_stride);

// RGB and BGR variants. Here too the transparency information, if present,
// will be dropped and ignored.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeRGBInto(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    uint8_t* WEBP_COUNTED_BY(output_buffer_size) output_buffer,
    size_t output_buffer_size, int output_stride);
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeBGRInto(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    uint8_t* WEBP_COUNTED_BY(output_buffer_size) output_buffer,
    size_t output_buffer_size, int output_stride);

// R_WebPDecodeYUVInto() is a variant of R_WebPDecodeYUV() that operates
// directly into pre-allocated luma/chroma plane buffers. This function requires
// the strides to be passed: one for the luma plane and one for each of the
// chroma ones. The size of each plane buffer is passed as 'luma_size',
// 'u_size' and 'v_size' respectively.
// Pointer to the luma plane ('*luma') is returned or NULL if an error occurred
// during decoding (or because some buffers were found to be too small).
// Strides can be negative to flip the planes vertically. In this case, the
// pointers ('luma', 'u', 'v') should point to the start of the last row of
// the respective buffers. The sizes should be at least abs(luma_stride) x
// height for the luma plane, and abs(u_stride) x ((height + 1) / 2) and
// abs(v_stride) x ((height + 1) / 2) for the chroma planes.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPDecodeYUVInto(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    uint8_t* WEBP_COUNTED_BY(luma_size) luma, size_t luma_size, int luma_stride,
    uint8_t* WEBP_COUNTED_BY(u_size) u, size_t u_size, int u_stride,
    uint8_t* WEBP_COUNTED_BY(v_size) v, size_t v_size, int v_stride);

//------------------------------------------------------------------------------
// Output colorspaces and buffer

// Some useful macros:
static WEBP_INLINE int R_WebPIsPremultipliedMode(WEBP_CSP_MODE mode) {
  return (mode == MODE_rgbA || mode == MODE_bgrA || mode == MODE_Argb ||
          mode == MODE_rgbA_4444);
}

static WEBP_INLINE int R_WebPIsAlphaMode(WEBP_CSP_MODE mode) {
  return (mode == MODE_RGBA || mode == MODE_BGRA || mode == MODE_ARGB ||
          mode == MODE_RGBA_4444 || mode == MODE_YUVA ||
          R_WebPIsPremultipliedMode(mode));
}

static WEBP_INLINE int R_WebPIsRGBMode(WEBP_CSP_MODE mode) {
  return (mode < MODE_YUV);
}

//------------------------------------------------------------------------------
// WebPDecBuffer: Generic structure for describing the output sample buffer.

// Internal, version-checked, entry point
WEBP_NODISCARD WEBP_EXTERN int R_WebPInitDecBufferInternal(WebPDecBuffer*, int);

// Initialize the structure as empty. Must be called before any other use.
// Returns false in case of version mismatch
WEBP_NODISCARD static WEBP_INLINE int R_WebPInitDecBuffer(
    WebPDecBuffer* buffer) {
  return R_WebPInitDecBufferInternal(buffer, WEBP_DECODER_ABI_VERSION);
}

// Free any memory associated with the buffer. Must always be called last.
// Note: doesn't free the 'buffer' structure itself.
WEBP_EXTERN void R_WebPFreeDecBuffer(WebPDecBuffer* buffer);

//------------------------------------------------------------------------------
// Incremental decoding
//
// This API allows streamlined decoding of partial data.
// Picture can be incrementally decoded as data become available thanks to the
// WebPIDecoder object. This object can be left in a SUSPENDED state if the
// picture is only partially decoded, pending additional input.
// Code example:
/*
     R_WebPInitDecBuffer(&output_buffer);
     output_buffer.colorspace = mode;
     ...
     WebPIDecoder* idec = R_WebPINewDecoder(&output_buffer);
     while (additional_data_is_available) {
       // ... (get additional data in some new_data[] buffer)
       status = R_WebPIAppend(idec, new_data, new_data_size);
       if (status != VP8_STATUS_OK && status != VP8_STATUS_SUSPENDED) {
         break;    // an error occurred.
       }

       // The above call decodes the current available buffer.
       // Part of the image can now be refreshed by calling
       // R_WebPIDecGetRGB()/R_WebPIDecGetYUVA() etc.
     }
     R_WebPIDelete(idec);
*/

// Creates a new incremental decoder with the supplied buffer parameter.
// This output_buffer can be passed NULL, in which case a default output buffer
// is used (with MODE_RGB). Otherwise, an internal reference to 'output_buffer'
// is kept, which means that the lifespan of 'output_buffer' must be larger than
// that of the returned WebPIDecoder object.
// The supplied 'output_buffer' content MUST NOT be changed between calls to
// R_WebPIAppend() or R_WebPIUpdate() unless 'output_buffer.is_external_memory'
// is not set to 0. In such a case, it is allowed to modify the pointers, size
// and stride of output_buffer.u.RGBA or output_buffer.u.YUVA, provided they
// remain within valid bounds. All other fields of WebPDecBuffer MUST remain
// constant between calls. Returns NULL if the allocation failed.
WEBP_NODISCARD WEBP_EXTERN WebPIDecoder* R_WebPINewDecoder(
    WebPDecBuffer* output_buffer);

// This function allocates and initializes an incremental-decoder object, which
// will output the RGB/A samples specified by 'csp' into a preallocated
// buffer 'output_buffer'. The size of this buffer is at least
// 'output_buffer_size' and the stride (distance in bytes between two scanlines)
// is specified by 'output_stride'.
// Additionally, output_buffer can be passed NULL in which case the output
// buffer will be allocated automatically when the decoding starts. The
// colorspace 'csp' is taken into account for allocating this buffer. All other
// parameters are ignored.
// Returns NULL if the allocation failed, or if some parameters are invalid.
WEBP_NODISCARD WEBP_EXTERN WebPIDecoder* R_WebPINewRGB(
    WEBP_CSP_MODE csp,
    uint8_t* WEBP_COUNTED_BY(output_buffer_size) output_buffer,
    size_t output_buffer_size, int output_stride);

// This function allocates and initializes an incremental-decoder object, which
// will output the raw luma/chroma samples into a preallocated planes if
// supplied. The luma plane is specified by its pointer 'luma', its size
// 'luma_size' and its stride 'luma_stride'. Similarly, the chroma-u plane
// is specified by the 'u', 'u_size' and 'u_stride' parameters, and the chroma-v
// plane by 'v' and 'v_size'. And same for the alpha-plane. The 'a' pointer
// can be pass NULL in case one is not interested in the transparency plane.
// Conversely, 'luma' can be passed NULL if no preallocated planes are supplied.
// In this case, the output buffer will be automatically allocated (using
// MODE_YUVA) when decoding starts. All parameters are then ignored.
// Returns NULL if the allocation failed or if a parameter is invalid.
WEBP_NODISCARD WEBP_EXTERN WebPIDecoder* R_WebPINewYUVA(
    uint8_t* WEBP_COUNTED_BY(luma_size) luma, size_t luma_size, int luma_stride,
    uint8_t* WEBP_COUNTED_BY(u_size) u, size_t u_size, int u_stride,
    uint8_t* WEBP_COUNTED_BY(v_size) v, size_t v_size, int v_stride,
    uint8_t* WEBP_COUNTED_BY(a_size) a, size_t a_size, int a_stride);

// Deprecated version of the above, without the alpha plane.
// Kept for backward compatibility.
WEBP_NODISCARD WEBP_EXTERN WebPIDecoder* R_WebPINewYUV(
    uint8_t* WEBP_COUNTED_BY(luma_size) luma, size_t luma_size, int luma_stride,
    uint8_t* WEBP_COUNTED_BY(u_size) u, size_t u_size, int u_stride,
    uint8_t* WEBP_COUNTED_BY(v_size) v, size_t v_size, int v_stride);

// Deletes the WebPIDecoder object and associated memory. Must always be called
// if R_WebPINewDecoder, R_WebPINewRGB or R_WebPINewYUV succeeded.
WEBP_EXTERN void R_WebPIDelete(WebPIDecoder* idec);

// Copies and decodes the next available data. Returns VP8_STATUS_OK when
// the image is successfully decoded. Returns VP8_STATUS_SUSPENDED when more
// data is expected. Returns error in other cases.
WEBP_EXTERN VP8StatusCode R_WebPIAppend(
    WebPIDecoder* idec, const uint8_t* WEBP_COUNTED_BY(data_size) data,
    size_t data_size);

// A variant of the above function to be used when data buffer contains
// partial data from the beginning. In this case data buffer is not copied
// to the internal memory.
// Note that the value of the 'data' pointer can change between calls to
// R_WebPIUpdate, for instance when the data buffer is resized to fit larger
// data.
WEBP_EXTERN VP8StatusCode R_WebPIUpdate(
    WebPIDecoder* idec, const uint8_t* WEBP_COUNTED_BY(data_size) data,
    size_t data_size);

// Returns the RGB/A image decoded so far. Returns NULL if output params
// are not initialized yet. The RGB/A output type corresponds to the colorspace
// specified during call to R_WebPINewDecoder() or R_WebPINewRGB().
// *last_y is the index of last decoded row in raster scan order. Some pointers
// (*last_y, *width etc.) can be NULL if corresponding information is not
// needed. The values in these pointers are only valid on successful (non-NULL)
// return.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPIDecGetRGB(const WebPIDecoder* idec,
                                                     int* last_y, int* width,
                                                     int* height, int* stride);

// Same as above function to get a YUVA image. Returns pointer to the luma
// plane or NULL in case of error. If there is no alpha information
// the alpha pointer '*a' will be returned NULL.
WEBP_NODISCARD WEBP_EXTERN uint8_t* R_WebPIDecGetYUVA(
    const WebPIDecoder* idec, int* last_y, uint8_t** u, uint8_t** v,
    uint8_t** a, int* width, int* height, int* stride, int* uv_stride,
    int* a_stride);

// Deprecated alpha-less version of R_WebPIDecGetYUVA(): it will ignore the
// alpha information (if present). Kept for backward compatibility.
WEBP_NODISCARD static WEBP_INLINE uint8_t* R_WebPIDecGetYUV(
    const WebPIDecoder* idec, int* last_y, uint8_t** u, uint8_t** v, int* width,
    int* height, int* stride, int* uv_stride) {
  return R_WebPIDecGetYUVA(idec, last_y, u, v, NULL, width, height, stride,
                           uv_stride, NULL);
}

// Generic call to retrieve information about the displayable area.
// If non NULL, the left/right/width/height pointers are filled with the visible
// rectangular area so far.
// Returns NULL in case the incremental decoder object is in an invalid state.
// Otherwise returns the pointer to the internal representation. This structure
// is read-only, tied to WebPIDecoder's lifespan and should not be modified.
WEBP_NODISCARD WEBP_EXTERN const WebPDecBuffer* R_WebPIDecodedArea(
    const WebPIDecoder* idec, int* left, int* top, int* width, int* height);

//------------------------------------------------------------------------------
// Advanced decoding parametrization
//
//  Code sample for using the advanced decoding API
/*
     // A) Init a configuration object
     WebPDecoderConfig config;
     CHECK(R_WebPInitDecoderConfig(&config));

     // B) optional: retrieve the bitstream's features.
     CHECK(R_WebPGetFeatures(data, data_size, &config.input) == VP8_STATUS_OK);

     // C) Adjust 'config', if needed
     config.options.no_fancy_upsampling = 1;
     config.output.colorspace = MODE_BGRA;
     // etc.

     // Note that you can also make config.output point to an externally
     // supplied memory buffer, provided it's big enough to store the decoded
     // picture. Otherwise, config.output will just be used to allocate memory
     // and store the decoded picture.

     // D) Decode!
     CHECK(R_WebPDecode(data, data_size, &config) == VP8_STATUS_OK);

     // E) Decoded image is now in config.output (and config.output.u.RGBA)

     // F) Reclaim memory allocated in config's object. It's safe to call
     // this function even if the memory is external and wasn't allocated
     // by R_WebPDecode().
     R_WebPFreeDecBuffer(&config.output);
*/

// Internal, version-checked, entry point
WEBP_EXTERN VP8StatusCode R_WebPGetFeaturesInternal(
    const uint8_t* WEBP_COUNTED_BY(data_size), size_t data_size,
    WebPBitstreamFeatures*, int);

// Retrieve features from the bitstream. The *features structure is filled
// with information gathered from the bitstream.
// Returns VP8_STATUS_OK when the features are successfully retrieved. Returns
// VP8_STATUS_NOT_ENOUGH_DATA when more data is needed to retrieve the
// features from headers. Returns error in other cases.
// Note: The following chunk sequences (before the raw VP8/VP8L data) are
// considered valid by this function:
// RIFF + VP8(L)
// RIFF + VP8X + (optional chunks) + VP8(L)
// ALPH + VP8 <-- Not a valid WebP format: only allowed for internal purpose.
// VP8(L)     <-- Not a valid WebP format: only allowed for internal purpose.
static WEBP_INLINE VP8StatusCode
R_WebPGetFeatures(const uint8_t* WEBP_COUNTED_BY(data_size) data,
                  size_t data_size, WebPBitstreamFeatures* features) {
  return R_WebPGetFeaturesInternal(data, data_size, features,
                                   WEBP_DECODER_ABI_VERSION);
}

// Internal, version-checked, entry point
WEBP_NODISCARD WEBP_EXTERN int R_WebPInitDecoderConfigInternal(
    WebPDecoderConfig*, int);

// Initialize the configuration as empty. This function must always be
// called first, unless R_WebPGetFeatures() is to be called.
// Returns false in case of mismatched version.
WEBP_NODISCARD static WEBP_INLINE int R_WebPInitDecoderConfig(
    WebPDecoderConfig* config) {
  return R_WebPInitDecoderConfigInternal(config, WEBP_DECODER_ABI_VERSION);
}

// Returns true if 'config' is non-NULL and all configuration parameters are
// within their valid ranges.
WEBP_NODISCARD WEBP_EXTERN int R_WebPValidateDecoderConfig(
    const WebPDecoderConfig* config);

// Instantiate a new incremental decoder object with the requested
// configuration. The bitstream can be passed using 'data' and 'data_size'
// parameter, in which case the features will be parsed and stored into
// config->input. Otherwise, 'data' can be NULL and no parsing will occur.
// Note that 'config' can be NULL too, in which case a default configuration
// is used. If 'config' is not NULL, it must outlive the WebPIDecoder object
// as some references to its fields will be used. No internal copy of 'config'
// is made.
// The return WebPIDecoder object must always be deleted calling
// R_WebPIDelete().
// Returns NULL in case of error (and config->status will then reflect
// the error condition, if available).
WEBP_NODISCARD WEBP_EXTERN WebPIDecoder* R_WebPIDecode(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    WebPDecoderConfig* config);

// Non-incremental version. This version decodes the full data at once, taking
// 'config' into account. Returns decoding status (which should be VP8_STATUS_OK
// if the decoding was successful). Note that 'config' cannot be NULL.
WEBP_EXTERN VP8StatusCode R_WebPDecode(
    const uint8_t* WEBP_COUNTED_BY(data_size) data, size_t data_size,
    WebPDecoderConfig* config);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // WEBP_WEBP_DECODE_PREFIX_H_
