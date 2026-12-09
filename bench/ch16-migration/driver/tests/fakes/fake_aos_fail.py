#!/usr/bin/env python3
"""A fake aos that fails before any run, as systemd-run did in ch16-smoke-1: exit 1 at once, state/ left empty."""

import sys

print("Failed to connect to bus: No medium found", file=sys.stderr)
sys.exit(1)
