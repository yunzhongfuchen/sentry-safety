#!/bin/bash
# The host service is now managed by systemd (boot autostart + crash restart).
# Keep this script only as a convenient restart entry point.
set -e
sudo systemctl restart sentry-host
sleep 15
sudo systemctl status sentry-host --no-pager | head -12