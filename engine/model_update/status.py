"""The app's status command."""

import sys

from .app import main as app_main


def main(argv=None, **kwargs):
    return app_main("status", argv, **kwargs)


if __name__ == "__main__":
    sys.exit(main())
