#!/usr/bin/env bash
# ONLY for brand-new arms whose motors have never been given IDs.
# Skip this if your arms were already assembled and set up.
#
#   ./scripts/01_setup_motors.sh follower
#   ./scripts/01_setup_motors.sh leader
#
# It walks you through connecting one motor at a time, left arm then right arm.
source "$(dirname "$0")/_common.sh"

case "${1:-}" in
  follower) run lerobot-setup-motors "${ROBOT_ARGS[@]}" ;;
  leader)
    # setup-motors takes the device under --teleop.* for leader arms
    run lerobot-setup-motors "${TELEOP_ARGS[@]}"
    ;;
  *) echo "Usage: $0 follower|leader" >&2; exit 1 ;;
esac
