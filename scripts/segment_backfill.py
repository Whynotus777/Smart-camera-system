"""Command-line entry for scs.site.backfill (copy the standby segments into the primary store)."""

from __future__ import annotations

import sys

from scs.site.backfill import main

if __name__ == "__main__":
    sys.exit(main())
