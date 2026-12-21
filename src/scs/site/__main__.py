"""Entry point for `python -m scs.site`, so containers and systemd units run the same command."""

import sys

from scs.site.cli import main

sys.exit(main())
