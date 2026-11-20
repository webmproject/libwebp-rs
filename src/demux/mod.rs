// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

mod anim_decode;
pub use anim_decode::{
    WebPAnimDecoder, WebPAnimDecoderDelete, WebPAnimDecoderGetDemuxer, WebPAnimDecoderGetInfo,
    WebPAnimDecoderGetNext, WebPAnimDecoderHasMoreFrames, WebPAnimDecoderNewInternal,
    WebPAnimDecoderOptionsInitInternal, WebPAnimDecoderReset,
};

mod demux;

mod demux_impl;
pub use demux_impl::{
    WebPDemuxDelete, WebPDemuxGetChunk, WebPDemuxGetFrame, WebPDemuxGetI, WebPDemuxInternal,
    WebPDemuxNextChunk, WebPDemuxNextFrame, WebPDemuxPrevChunk, WebPDemuxPrevFrame,
    WebPDemuxReleaseChunkIterator, WebPDemuxReleaseIterator, WebPDemuxer, WebPGetDemuxVersion,
};
