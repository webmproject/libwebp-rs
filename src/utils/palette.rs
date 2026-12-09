// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utilities for palette analysis.

/// The different ways a palette can be sorted.
#[repr(C)]
#[derive(PartialEq, Copy, Clone, Default)]
pub enum PaletteSorting {
    #[default]
    SortedDefault = 0,
    /// Sorts by minimizing L1 deltas between consecutive colors, giving more
    /// weight to RGB colors.
    MinimizeDelta = 1,
    /// Implements the modified Zeng method from "A Survey on Palette Reordering
    /// Methods for Improving the Compression of Color-Indexed Images" by Armando
    /// J. Pinho and Antonio J. R. Neves.
    ModifiedZeng = 2,
    /// Refines kModifiedZeng, resp. kMinimizeDelta, by local search on the linear
    /// arrangement cost of the co-occurrence graph. Only useful with a spatial
    /// predictor: without one, index entropy does not depend on the order.
    MinLAFromZeng = 3,
    MinLAFromDelta = 4,
    UnusedPalette = 5,
    PaletteSortingNum = 6,
}

impl TryFrom<u8> for PaletteSorting {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::SortedDefault),
            1 => Ok(Self::MinimizeDelta),
            2 => Ok(Self::ModifiedZeng),
            3 => Ok(Self::MinLAFromZeng),
            4 => Ok(Self::MinLAFromDelta),
            5 => Ok(Self::UnusedPalette),
            6 => Ok(Self::PaletteSortingNum),
            _ => Err(&"Invalid value for PaletteSorting"),
        }
    }
}
