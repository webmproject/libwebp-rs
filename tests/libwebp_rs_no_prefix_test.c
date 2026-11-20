// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "webp_rs/decode.h"

int main(int argc, const char* argv[]) {
  // The libwebp-rs version should be 1.6.0.
  if (WebPGetDecoderVersion() == 0x010600) return 0;
  return 1;
}
