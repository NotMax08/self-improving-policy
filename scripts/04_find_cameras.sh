#!/usr/bin/env bash
# Lists cameras and saves a test frame from each to outputs/captured_images,
# so you can see which index is the top camera and which are the wrists.
set -euo pipefail
lerobot-find-cameras
