#!/usr/bin/env bash
# Finds the serial port of ONE arm. Run it four times, once per arm.
# It asks you to unplug that arm's USB cable and press Enter, then prints the port.
set -euo pipefail

echo "Run this once for each of your 4 arms and note which port belongs to which arm."
echo "Then put the ports into config.env."
echo
lerobot-find-port

if [[ -d /dev/serial/by-id ]]; then
  echo
  echo "Stable Linux names (recommended for config.env):"
  ls -l /dev/serial/by-id/
fi
