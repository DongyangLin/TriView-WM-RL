# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Outer numerical-validity envelope, deliberately far beyond G1 task ranges.

These bounds reject diverged simulation data; they do not clip or redefine any
reward. They exceed normal joint, velocity and terrain ranges by orders of
magnitude and prevent finite overflow from poisoning normalization statistics.
"""
STATE_ABS_LIMIT = 1e4
ACCELERATION_ABS_LIMIT = 1e6

DATA_ABS_LIMIT = 1e12
