// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "webp/decode.h"
#include "webp/demux.h"
#include "webp/encode.h"
#include "webp/mux.h"
#include "webp/mux_types.h"
#include "webp/types.h"
#include "webp_rs/decode_prefix.h"
#include "webp_rs/demux_prefix.h"
#include "webp_rs/encode_prefix.h"
#include "webp_rs/mux_prefix.h"
#include "webp_rs/mux_types_prefix.h"
#include "webp_rs/types_prefix.h"

int main(int argc, const char* argv[]) {
  // The versions should not be 0 and should not differ between
  // libwebp-rs and libwebp.
  if (WebPGetDecoderVersion() != 0 &&
      WebPGetDecoderVersion() == R_WebPGetDecoderVersion() &&
      R_WebPGetDemuxVersion() == R_WebPGetDecoderVersion() &&
      R_WebPGetEncoderVersion() == R_WebPGetDecoderVersion() &&
      R_WebPGetMuxVersion() == R_WebPGetDecoderVersion()) {
    return 0;
  }
  return 1;
}
