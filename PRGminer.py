#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Naveen Duhan <naveen.duhan@usu.edu>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Repository-root launcher script for direct CLI invocations."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PRGminer.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
