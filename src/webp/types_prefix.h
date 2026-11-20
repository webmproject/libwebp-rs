// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//  Same as types.h but with the R_WebP* prefix instead of WebP*.
//
// Author: Skal (pascal.massimino@gmail.com)

#ifndef WEBP_WEBP_TYPES_PREFIX_H_
#define WEBP_WEBP_TYPES_PREFIX_H_

#include <stddef.h>  // IWYU pragma: export for size_t

// Defines macros and types with the same include guard as libwebp. This way
// libwebp may or may not be linked in the same binary as libwebp_rust_rewrite.
#include "./types.h"  // IWYU pragma: export

// Fallbacks when an older libwebp webp/types.h was included first
// (sharing the WEBP_WEBP_TYPES_H_ include guard).
#ifndef WEBP_NODISCARD
#define WEBP_NODISCARD
#endif
#ifndef WEBP_ASSUME_UNSAFE_INDEXABLE_ABI
#define WEBP_ASSUME_UNSAFE_INDEXABLE_ABI
#endif
#ifndef WEBP_COUNTED_BY
#define WEBP_COUNTED_BY(x)
#endif
#ifndef WEBP_UNSAFE_MEMCPY
#define WEBP_UNSAFE_MEMCPY(dst, src, size) memcpy(dst, src, size)
#endif
#ifndef WEBP_UNSAFE_MEMSET
#define WEBP_UNSAFE_MEMSET(dst, c, size) memset(dst, c, size)
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Allocates 'size' bytes of memory. Returns NULL upon error. Memory
// must be deallocated by calling R_WebPFree(). This function is made available
// by the core 'libwebp' library.
WEBP_NODISCARD WEBP_EXTERN void* R_WebPMalloc(size_t size);

// Releases memory returned by the R_WebPDecode*() functions (from
// decode_prefix.h).
WEBP_EXTERN void R_WebPFree(void* ptr);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // WEBP_WEBP_TYPES_PREFIX_H_
