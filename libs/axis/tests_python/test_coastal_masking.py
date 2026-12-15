# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for participation masks and conservative normalization."""

import numpy as np
import xarray as xr
from axis import Regridder


def test_coastal_mask_application():
    source = xr.Dataset(coords={"lat": [-15, -5, 5, 15], "lon": [-15, -5, 5, 15]})
    source_mask = np.ones((4, 4), dtype=np.int32)
    source_mask[:2, :2] = 0
    values = np.ones((4, 4))
    values[source_mask == 0] = 1e12

    dst_mask = np.ones_like(source_mask)
    dst_mask[-1, -1] = 0
    regridder = Regridder(
        source,
        source,
        method="conservative",
        norm_type="dstarea",
        extrap_method="none",
        src_mask=source_mask,
        dst_mask=dst_mask,
    )
    result = regridder(values)

    active = (source_mask != 0) & (dst_mask != 0)
    np.testing.assert_array_equal(result[~active], 0.0)
    np.testing.assert_allclose(result[active], 1.0, rtol=1e-12, atol=1e-12)
