"""The app's prepare command."""

import sys

from .app import main as app_main


def main(argv=None, **kwargs):
    return app_main("prepare", argv, **kwargs)


if __name__ == "__main__":
    sys.exit(main())
