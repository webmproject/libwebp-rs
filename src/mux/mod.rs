// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

mod anim_encode;
pub use anim_encode::{
    webp_anim_encoder_refine_rect, WebPAnimEncoder, WebPAnimEncoderAdd, WebPAnimEncoderAssemble,
    WebPAnimEncoderDelete, WebPAnimEncoderDeleteChunk, WebPAnimEncoderGetChunk,
    WebPAnimEncoderGetError, WebPAnimEncoderNewInternal, WebPAnimEncoderOptionsInitInternal,
    WebPAnimEncoderSetChunk,
};

mod muxedit;
pub use muxedit::{
    WebPMuxAssemble, WebPMuxDelete, WebPMuxDeleteChunk, WebPMuxDeleteFrame, WebPMuxPushFrame,
    WebPMuxSetAnimationParams, WebPMuxSetCanvasSize, WebPMuxSetChunk, WebPMuxSetImage,
    WebPNewInternal,
};

mod muxi;
pub use muxi::WebPMux;
pub(crate) use muxi::*;

mod muxinternal;
pub use muxinternal::WebPGetMuxVersion;
pub(crate) use muxinternal::*;

mod muxread;
pub(crate) use muxread::*;
pub use muxread::{
    WebPMuxCreateInternal, WebPMuxGetAnimationParams, WebPMuxGetCanvasSize, WebPMuxGetChunk,
    WebPMuxGetFeatures, WebPMuxGetFrame, WebPMuxNumChunks,
};
