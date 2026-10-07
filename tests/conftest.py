# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 CryoCloud

import numpy as np
import pytest


@pytest.fixture
def dummy_volume():
    data = np.random.rand(6, 6, 6).astype(np.float32)
    return data, 1.0, np.zeros(3, dtype=np.float32)


@pytest.fixture
def zero_volume():
    return np.zeros((6, 6, 6), dtype=np.float32), 1.0, np.zeros(3, dtype=np.float32)
