"""Thin wrapper forwarding to `p_accept.autopipeline.cli:main`."""

from __future__ import annotations

from p_accept.autopipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
