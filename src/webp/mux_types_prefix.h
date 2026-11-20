// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
// Same as mux_types.h but with the R_WebP* prefix instead of WebP*.
//
// Author: Urvang (urvang@google.com)

#ifndef WEBP_WEBP_MUX_TYPES_PREFIX_H_
#define WEBP_WEBP_MUX_TYPES_PREFIX_H_

#include <stddef.h>
#include <string.h>  // memset()

// Defines WebPData etc. with the same include guard as libwebp. This way
// libwebp may or may not be linked in the same binary as libwebp_rust_rewrite.
#include "./mux_types.h"     // IWYU pragma: export
#include "./types.h"         // IWYU pragma: export
#include "./types_prefix.h"  // IWYU pragma: export

#ifdef __cplusplus
extern "C" {
#endif

// Initializes the contents of the 'webp_data' object with default values.
static WEBP_INLINE void R_WebPDataInit(WebPData* webp_data) {
  if (webp_data != NULL) {
    WEBP_UNSAFE_MEMSET(webp_data, 0, sizeof(*webp_data));
  }
}

// Clears the contents of the 'webp_data' object by calling R_WebPFree().
// Does not deallocate the object itself.
static WEBP_INLINE void R_WebPDataClear(WebPData* webp_data) {
  if (webp_data != NULL) {
    R_WebPFree((void*)webp_data->bytes);
    R_WebPDataInit(webp_data);
  }
}

// Allocates necessary storage for 'dst' and copies the contents of 'src'.
// Returns true on success.
WEBP_NODISCARD static WEBP_INLINE int R_WebPDataCopy(const WebPData* src,
                                                     WebPData* dst) {
  if (src == NULL || dst == NULL) return 0;
  R_WebPDataInit(dst);
  if (src->bytes != NULL && src->size != 0) {
    dst->bytes = (uint8_t*)R_WebPMalloc(src->size);
    if (dst->bytes == NULL) return 0;
    WEBP_UNSAFE_MEMCPY((void*)dst->bytes, src->bytes, src->size);
    dst->size = src->size;
  }
  return 1;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // WEBP_WEBP_MUX_TYPES_PREFIX_H_
