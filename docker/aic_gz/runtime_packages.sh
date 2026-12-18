#!/bin/bash
# List the apt packages an installed colcon workspace needs at run time (ROS packages pinned to the installed
# versions): the packages that own the shared libraries its binaries link against, plus the rosdep exec
# dependencies of the aic packages and of the workspace packages they depend on (not of every third-party
# package in the workspace: their demos, GUIs and rqt plugins would pull in Qt and more for nothing).
# -dev / -dbg packages are dropped (headers are build-time only).
#   runtime_packages.sh <workspace> [rosdep --skip-keys value]
set -euo pipefail
ws=$1; skip=${2:-}
# ldd resolves /opt/ros and workspace libraries through LD_LIBRARY_PATH, which the setup files set.
set +u; source "/opt/ros/${ROS_DISTRO:-kilted}/setup.bash"; source "$ws/install/setup.bash"; set -u

libs() {
  find "$ws/install" -type f \( -name '*.so*' -o -perm -u+x \) -print0 \
    | xargs -0 -r sh -c 'ldd "$@" 2>/dev/null; true' ldd | awk '$2 == "=>" && $3 ~ /^\// {print $3}' | sort -u \
    | while read -r f; do realpath "$f"; done | sort -u \
    | while read -r f; do
        # usrmerge: dpkg may have recorded /lib/... for a file that resolves under /usr/lib/...
        dpkg -S "$f" 2>/dev/null || dpkg -S "${f#/usr}" 2>/dev/null || true
      done | cut -d: -f1 | tr ',' '\n'
}

execdeps() {
  # Roots: aic's packages, minus the training utilities in aic_utils. Their workspace dependency closure is
  # scanned, so a dependency on a workspace package counts as source, not as an apt package.
  # Plus the workspace packages aic loads at run time without declaring them (controllers named in its controller
  # config, Gazebo system plugins in its xacro/SDF, nodes in its launch files): any workspace package whose name appears
  # as a word in aic's config, launch, urdf and world files.
  local roots plugins paths
  roots=$(cd "$ws" && colcon list --names-only --base-paths src/aic | grep -vxF -f <(colcon list --names-only --base-paths src/aic/aic_utils))
  plugins=$(cd "$ws" && grep -rhowF -f <(colcon list --names-only --base-paths src) \
              --include='*.yaml' --include='*.py' --include='*.xacro' --include='*.sdf' --include='*.urdf' \
              src/aic/aic_bringup src/aic/aic_description src/aic/aic_engine/config 2>/dev/null | sort -u)
  echo "runtime_packages: run-time loaded workspace packages: $(echo $plugins)" >&2
  roots="$roots $plugins"
  paths=$(cd "$ws" && colcon list --paths-only --base-paths src --packages-up-to $roots | sed "s#^#$ws/#")
  # Without the ROS environment: with AMENT_PREFIX_PATH set, --ignore-src also skips every installed ROS package.
  env -u AMENT_PREFIX_PATH -u ROS_PACKAGE_PATH -u CMAKE_PREFIX_PATH -u PYTHONPATH \
  rosdep install --simulate --reinstall --from-paths $paths --ignore-src --rosdistro "${ROS_DISTRO:-kilted}" \
    -r -t exec ${skip:+--skip-keys "$skip"} 2>/dev/null \
    | sed -n 's/^ *\(sudo -H \)\?apt-get install \(-y \)\?//p' | tr ' ' '\n' || true
}

# ROS packages are pinned to the versions built against (a newer ROS build can change a library's ABI: the runtime stage
# then fails loudly instead of loading it); Ubuntu's own packages are not (updates within a release keep the ABI, and
# pinning them breaks the build at every security update). A listed package that isn't installed can't have been built
# against: report it, skip it.
{ libs; execdeps; } | sed 's/^ *//; s/ *$//; /^$/d; /-dev$/d; /-dbg$/d' | sort -u \
  | while read -r p; do
      dpkg-query -W -f='${db:Status-Status} ${Package}=${Version}\n' "$p" 2>/dev/null | awk '$1 == "installed" {print $2}' \
        | sed '/^ros-/!s/=.*//' | grep . || echo "runtime_packages: $p is not installed, skipped" >&2
    done
