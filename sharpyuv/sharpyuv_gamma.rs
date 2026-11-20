// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Gamma correction utilities.

#[cfg(test)]
mod tests {
    use crate::{
        SharpYuvGammaToLinear, SharpYuvInitGammaTables, SharpYuvLinearToGamma,
        SharpYuvTransferFunctionType,
    };
    use googletest::prelude::*;

    #[gtest]
    fn test_init_gamma_tables() {
        // Should be safe to call multiple times
        SharpYuvInitGammaTables();
        SharpYuvInitGammaTables();
    }

    #[gtest]
    fn test_gamma_to_linear_srgb() -> Result<()> {
        SharpYuvInitGammaTables();
        let linear0 =
            SharpYuvGammaToLinear(0, 8, SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb);
        verify_eq!(linear0, 0)?;

        let linear_max = SharpYuvGammaToLinear(
            255,
            8,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        );
        verify_eq!(linear0, 0)?;
        verify_eq!(linear_max, 65020)?;
        Ok(())
    }

    #[gtest]
    fn test_linear_to_gamma_srgb() -> Result<()> {
        SharpYuvInitGammaTables();
        let gamma0 =
            SharpYuvLinearToGamma(0, 8, SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb);
        verify_eq!(gamma0, 0)?;

        let gamma_max = SharpYuvLinearToGamma(
            65535,
            8,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionSrgb,
        );
        verify_eq!(gamma0, 0)?;
        verify_eq!(gamma_max, 256)?;
        Ok(())
    }

    #[gtest]
    fn test_linear_transfer() -> Result<()> {
        SharpYuvInitGammaTables();
        let v = 123;
        let linear = SharpYuvGammaToLinear(
            v,
            8,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionLinear,
        );
        verify_eq!(linear, v as u32)?;

        let gamma = SharpYuvLinearToGamma(
            v as u32,
            8,
            SharpYuvTransferFunctionType::SharpYuvTransferFunctionLinear,
        );
        verify_eq!(gamma, v)?;
        Ok(())
    }
}
