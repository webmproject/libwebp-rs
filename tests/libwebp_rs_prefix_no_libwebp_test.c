// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include <stdlib.h>

#include "webp_rs/decode_prefix.h"
#include "webp_rs/demux_prefix.h"
#include "webp_rs/encode_prefix.h"
#include "webp_rs/mux_prefix.h"
#include "webp_rs/mux_types_prefix.h"
#include "webp_rs/types_prefix.h"

int main(int argc, const char* argv[]) {
  // The libwebp-rs version should be 1.6.0.
  if (R_WebPGetDecoderVersion() != 0x010600) return 1;
  if (R_WebPGetDemuxVersion() != 0x010600) return 1;
  if (R_WebPGetEncoderVersion() != 0x010600) return 1;
  if (R_WebPGetMuxVersion() != 0x010600) return 1;
  WebPData data;
  R_WebPDataInit(&data);
  R_WebPDataClear(&data);
  void* ptr = R_WebPMalloc(1);
  if (ptr == NULL) return 1;
  R_WebPFree(ptr);
  return 0;
}
