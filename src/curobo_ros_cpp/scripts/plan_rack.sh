#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/humble/setup.bash
source "$here/../../../../perception_fp/install/local_setup.bash"
source "$here/../../../install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-98}"
exec /usr/bin/python3 "$here/plan_rack.py" "$@"
