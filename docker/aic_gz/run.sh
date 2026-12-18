#!/bin/bash
# Host side: run a command in a fresh aic_gz container (GPU, its own network namespace, so its Zenoh router and
# Gazebo transport can't meet any other ROS / Gazebo process on the machine).
#   docker/aic_gz/run.sh [-v host:container[:ro]]... <command...>
# AIC_GZ_IMAGE picks the image (default aic_gz:latest). The container runs as the calling user and is removed on exit.
set -euo pipefail
IMAGE=${AIC_GZ_IMAGE:-aic_gz:latest}
VOLS=()
while [[ ${1:-} == -v ]]; do VOLS+=(-v "$2"); shift 2; done
exec docker run --rm --init --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --shm-size 2g \
  --user "$(id -u):$(id -g)" "${VOLS[@]}" "$IMAGE" "$@"
