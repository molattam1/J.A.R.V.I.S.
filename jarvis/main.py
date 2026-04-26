"""
J.A.R.V.I.S. — entry point.
Transport: CLI (v1) → Telegram (v2) → Voice (v3)
"""

import asyncio
import sys
from .transport.cli import main as cli_main


def main() -> None:
    """Main entry point - starts CLI transport."""
    try:
        asyncio.run(cli_main())
    except KeyboardInterrupt:
        print("\nJARVIS shutdown.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
