// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
// Same as demux.h but with the R_WebP* prefix instead of WebP*.

// Code Example: Demuxing WebP data to extract all the frames, ICC profile
// and EXIF/XMP metadata.
/*
  WebPDemuxer* demux = R_WebPDemux(&webp_data);

  uint32_t width = R_WebPDemuxGetI(demux, WEBP_FF_CANVAS_WIDTH);
  uint32_t height = R_WebPDemuxGetI(demux, WEBP_FF_CANVAS_HEIGHT);
  // ... (Get information about the features present in the WebP file).
  uint32_t flags = R_WebPDemuxGetI(demux, WEBP_FF_FORMAT_FLAGS);

  // ... (Iterate over all frames).
  WebPIterator iter;
  if (R_WebPDemuxGetFrame(demux, 1, &iter)) {
    do {
      // ... (Consume 'iter'; e.g. Decode 'iter.fragment' with R_WebPDecode(),
      // ... and get other frame properties like width, height, offsets etc.
      // ... see 'struct WebPIterator' below for more info).
    } while (R_WebPDemuxNextFrame(&iter));
    R_WebPDemuxReleaseIterator(&iter);
  }

  // ... (Extract metadata).
  WebPChunkIterator chunk_iter;
  if (flags & ICCP_FLAG) R_WebPDemuxGetChunk(demux, "ICCP", 1, &chunk_iter);
  // ... (Consume the ICC profile in 'chunk_iter.chunk').
  R_WebPDemuxReleaseChunkIterator(&chunk_iter);
  if (flags & EXIF_FLAG) R_WebPDemuxGetChunk(demux, "EXIF", 1, &chunk_iter);
  // ... (Consume the EXIF metadata in 'chunk_iter.chunk').
  R_WebPDemuxReleaseChunkIterator(&chunk_iter);
  if (flags & XMP_FLAG) R_WebPDemuxGetChunk(demux, "XMP ", 1, &chunk_iter);
  // ... (Consume the XMP metadata in 'chunk_iter.chunk').
  R_WebPDemuxReleaseChunkIterator(&chunk_iter);
  R_WebPDemuxDelete(demux);
*/

#ifndef WEBP_WEBP_DEMUX_PREFIX_H_
#define WEBP_WEBP_DEMUX_PREFIX_H_

#include <stddef.h>

// Defines WebPDemuxer, WebPIterator etc. with the same include guard as
// libwebp. This way libwebp may or may not be linked in the same binary as
// libwebp_rust_rewrite.
#include "./decode.h"            // IWYU pragma: export
#include "./decode_prefix.h"     // IWYU pragma: export
#include "./demux.h"             // IWYU pragma: export
#include "./mux_types.h"         // IWYU pragma: export
#include "./mux_types_prefix.h"  // IWYU pragma: export
#include "./types.h"             // IWYU pragma: export
#include "./types_prefix.h"      // IWYU pragma: export

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------------------------

// Returns the version number of the demux library, packed in hexadecimal using
// 8bits for each of major/minor/revision. E.g: v2.5.7 is 0x020507.
WEBP_EXTERN int R_WebPGetDemuxVersion(void);

//------------------------------------------------------------------------------
// Life of a Demux object

// Internal, version-checked, entry point
WEBP_NODISCARD WEBP_EXTERN WebPDemuxer* R_WebPDemuxInternal(const WebPData*,
                                                            int,
                                                            WebPDemuxState*,
                                                            int);

// Parses the full WebP file given by 'data'. For single images the WebP file
// header alone or the file header and the chunk header may be absent.
// Returns a WebPDemuxer object on successful parse, NULL otherwise.
WEBP_NODISCARD static WEBP_INLINE WebPDemuxer* R_WebPDemux(
    const WebPData* data) {
  return R_WebPDemuxInternal(data, 0, NULL, WEBP_DEMUX_ABI_VERSION);
}

// Parses the possibly incomplete WebP file given by 'data'.
// If 'state' is non-NULL it will be set to indicate the status of the demuxer.
// Returns NULL in case of error or if there isn't enough data to start parsing;
// and a WebPDemuxer object on successful parse.
// Note that WebPDemuxer keeps internal pointers to 'data' memory segment.
// If this data is volatile, the demuxer object should be deleted (by calling
// R_WebPDemuxDelete()) and R_WebPDemuxPartial() called again on the new data.
// This is usually an inexpensive operation.
WEBP_NODISCARD static WEBP_INLINE WebPDemuxer* R_WebPDemuxPartial(
    const WebPData* data, WebPDemuxState* state) {
  return R_WebPDemuxInternal(data, 1, state, WEBP_DEMUX_ABI_VERSION);
}

// Frees memory associated with 'dmux'.
WEBP_EXTERN void R_WebPDemuxDelete(WebPDemuxer* dmux);

//------------------------------------------------------------------------------
// Data/information extraction.

// Get the 'feature' value from the 'dmux'.
// NOTE: values are only valid if R_WebPDemux() was used or R_WebPDemuxPartial()
// returned a state > WEBP_DEMUX_PARSING_HEADER.
// If 'feature' is WEBP_FF_FORMAT_FLAGS, the returned value is a bit-wise
// combination of WebPFeatureFlags values.
// If 'feature' is WEBP_FF_LOOP_COUNT, WEBP_FF_BACKGROUND_COLOR, the returned
// value is only meaningful if the bitstream is animated.
WEBP_EXTERN uint32_t R_WebPDemuxGetI(const WebPDemuxer* dmux,
                                     WebPFormatFeature feature);

//------------------------------------------------------------------------------
// Frame iteration.

// Retrieves frame 'frame_number' from 'dmux'.
// 'iter->fragment' points to the frame on return from this function.
// Setting 'frame_number' equal to 0 will return the last frame of the image.
// Returns false if 'dmux' is NULL or frame 'frame_number' is not present.
// Call R_WebPDemuxReleaseIterator() when use of the iterator is complete.
// NOTE: 'dmux' must persist for the lifetime of 'iter'.
WEBP_NODISCARD WEBP_EXTERN int R_WebPDemuxGetFrame(const WebPDemuxer* dmux,
                                                   int frame_number,
                                                   WebPIterator* iter);

// Sets 'iter->fragment' to point to the next ('iter->frame_num' + 1) or
// previous ('iter->frame_num' - 1) frame. These functions do not loop.
// Returns true on success, false otherwise.
WEBP_NODISCARD WEBP_EXTERN int R_WebPDemuxNextFrame(WebPIterator* iter);
WEBP_NODISCARD WEBP_EXTERN int R_WebPDemuxPrevFrame(WebPIterator* iter);

// Releases any memory associated with 'iter'.
// Must be called before any subsequent calls to R_WebPDemuxGetChunk() on the
// same iter. Also, must be called before destroying the associated WebPDemuxer
// with R_WebPDemuxDelete().
WEBP_EXTERN void R_WebPDemuxReleaseIterator(WebPIterator* iter);

//------------------------------------------------------------------------------
// Chunk iteration.

// Retrieves the 'chunk_number' instance of the chunk with id 'fourcc' from
// 'dmux'.
// 'fourcc' is a character array containing the fourcc of the chunk to return,
// e.g., "ICCP", "XMP ", "EXIF", etc.
// Setting 'chunk_number' equal to 0 will return the last chunk in a set.
// Returns true if the chunk is found, false otherwise. Image related chunk
// payloads are accessed through R_WebPDemuxGetFrame() and related functions.
// Call R_WebPDemuxReleaseChunkIterator() when use of the iterator is complete.
// NOTE: 'dmux' must persist for the lifetime of the iterator.
WEBP_NODISCARD WEBP_EXTERN int R_WebPDemuxGetChunk(const WebPDemuxer* dmux,
                                                   const char fourcc[4],
                                                   int chunk_number,
                                                   WebPChunkIterator* iter);

// Sets 'iter->chunk' to point to the next ('iter->chunk_num' + 1) or previous
// ('iter->chunk_num' - 1) chunk. These functions do not loop.
// Returns true on success, false otherwise.
WEBP_NODISCARD WEBP_EXTERN int R_WebPDemuxNextChunk(WebPChunkIterator* iter);
WEBP_NODISCARD WEBP_EXTERN int R_WebPDemuxPrevChunk(WebPChunkIterator* iter);

// Releases any memory associated with 'iter'.
// Must be called before destroying the associated WebPDemuxer with
// R_WebPDemuxDelete().
WEBP_EXTERN void R_WebPDemuxReleaseChunkIterator(WebPChunkIterator* iter);

//------------------------------------------------------------------------------
// WebPAnimDecoder API
//
// This API allows decoding (possibly) animated WebP images.
//
// Code Example:
/*
  WebPAnimDecoderOptions dec_options;
  R_WebPAnimDecoderOptionsInit(&dec_options);
  // Tune 'dec_options' as needed.
  WebPAnimDecoder* dec = R_WebPAnimDecoderNew(webp_data, &dec_options);
  WebPAnimInfo anim_info;
  R_WebPAnimDecoderGetInfo(dec, &anim_info);
  for (uint32_t i = 0; i < anim_info.loop_count; ++i) {
    while (R_WebPAnimDecoderHasMoreFrames(dec)) {
      uint8_t* buf;
      int timestamp;
      R_WebPAnimDecoderGetNext(dec, &buf, &timestamp);
      // ... (Render 'buf' based on 'timestamp').
      // ... (Do NOT free 'buf', as it is owned by 'dec').
    }
    R_WebPAnimDecoderReset(dec);
  }
  const WebPDemuxer* demuxer = R_WebPAnimDecoderGetDemuxer(dec);
  // ... (Do something using 'demuxer'; e.g. get EXIF/XMP/ICC data).
  R_WebPAnimDecoderDelete(dec);
*/

// Internal, version-checked, entry point.
WEBP_NODISCARD WEBP_EXTERN int R_WebPAnimDecoderOptionsInitInternal(
    WebPAnimDecoderOptions*, int);

// Should always be called, to initialize a fresh WebPAnimDecoderOptions
// structure before modification. Returns false in case of version mismatch.
// R_WebPAnimDecoderOptionsInit() must have succeeded before using the
// 'dec_options' object.
WEBP_NODISCARD static WEBP_INLINE int R_WebPAnimDecoderOptionsInit(
    WebPAnimDecoderOptions* dec_options) {
  return R_WebPAnimDecoderOptionsInitInternal(dec_options,
                                              WEBP_DEMUX_ABI_VERSION);
}

// Internal, version-checked, entry point.
WEBP_NODISCARD WEBP_EXTERN WebPAnimDecoder* R_WebPAnimDecoderNewInternal(
    const WebPData*, const WebPAnimDecoderOptions*, int);

// Creates and initializes a WebPAnimDecoder object.
// Parameters:
//   webp_data - (in) WebP bitstream. This should remain unchanged during the
//                    lifetime of the output WebPAnimDecoder object.
//   dec_options - (in) decoding options. Can be passed NULL to choose
//                      reasonable defaults (in particular, color mode MODE_RGBA
//                      will be picked).
// Returns:
//   A pointer to the newly created WebPAnimDecoder object, or NULL in case of
//   parsing error, invalid option or memory error.
WEBP_NODISCARD static WEBP_INLINE WebPAnimDecoder* R_WebPAnimDecoderNew(
    const WebPData* webp_data, const WebPAnimDecoderOptions* dec_options) {
  return R_WebPAnimDecoderNewInternal(webp_data, dec_options,
                                      WEBP_DEMUX_ABI_VERSION);
}

// Get global information about the animation.
// Parameters:
//   dec - (in) decoder instance to get information from.
//   info - (out) global information fetched from the animation.
// Returns:
//   True on success.
WEBP_NODISCARD WEBP_EXTERN int R_WebPAnimDecoderGetInfo(
    const WebPAnimDecoder* dec, WebPAnimInfo* info);

// Fetch the next frame from 'dec' based on options supplied to
// R_WebPAnimDecoderNew(). This will be a fully reconstructed canvas of size
// 'canvas_width * 4 * canvas_height', and not just the frame sub-rectangle. The
// returned buffer 'buf' is valid only until the next call to
// R_WebPAnimDecoderGetNext(), R_WebPAnimDecoderReset() or
// R_WebPAnimDecoderDelete().
// Parameters:
//   dec - (in/out) decoder instance from which the next frame is to be fetched.
//   buf - (out) decoded frame.
//   timestamp - (out) timestamp of the frame in milliseconds.
// Returns:
//   False if any of the arguments are NULL, or if there is a parsing or
//   decoding error, or if there are no more frames. Otherwise, returns true.
WEBP_NODISCARD WEBP_EXTERN int R_WebPAnimDecoderGetNext(WebPAnimDecoder* dec,
                                                        uint8_t** buf,
                                                        int* timestamp);

// Check if there are more frames left to decode.
// Parameters:
//   dec - (in) decoder instance to be checked.
// Returns:
//   True if 'dec' is not NULL and some frames are yet to be decoded.
//   Otherwise, returns false.
WEBP_NODISCARD WEBP_EXTERN int R_WebPAnimDecoderHasMoreFrames(
    const WebPAnimDecoder* dec);

// Resets the WebPAnimDecoder object, so that next call to
// R_WebPAnimDecoderGetNext() will restart decoding from 1st frame. This would
// be helpful when all frames need to be decoded multiple times (e.g.
// info.loop_count times) without destroying and recreating the 'dec' object.
// Parameters:
//   dec - (in/out) decoder instance to be reset
WEBP_EXTERN void R_WebPAnimDecoderReset(WebPAnimDecoder* dec);

// Grab the internal demuxer object.
// Getting the demuxer object can be useful if one wants to use operations only
// available through demuxer; e.g. to get XMP/EXIF/ICC metadata. The returned
// demuxer object is owned by 'dec' and is valid only until the next call to
// R_WebPAnimDecoderDelete().
//
// Parameters:
//   dec - (in) decoder instance from which the demuxer object is to be fetched.
WEBP_NODISCARD WEBP_EXTERN const WebPDemuxer* R_WebPAnimDecoderGetDemuxer(
    const WebPAnimDecoder* dec);

// Deletes the WebPAnimDecoder object.
// Parameters:
//   dec - (in/out) decoder instance to be deleted
WEBP_EXTERN void R_WebPAnimDecoderDelete(WebPAnimDecoder* dec);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // WEBP_WEBP_DEMUX_PREFIX_H_
