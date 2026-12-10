"""Single source of the studio version stamp.

studio.py reports it via /api/health, the launcher compares it with the
version of the process that already owns port 8088, so a stale studio
from an old install can never silently serve requests with outdated code.
"""

STUDIO_VERSION = "2.1.0-dev.28.10"
