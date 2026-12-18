# syntax=docker/dockerfile:1
#
# Headless Gazebo evaluation image, built from this checkout of aic.
#
#   docker build -f docker/aic_gz/Dockerfile -t aic_gz .        (from the aic root)
#
# Same Gazebo as docker/aic_eval (aic.repos, GZ_BUILD_FROM_SOURCE=1), split so a change to aic only
# rebuilds aic, and the shipped image carries no compilers, headers or -dev packages:
#   deps     ros-base + the third-party sources from aic.repos and their build dependencies
#   gz       builds the third-party workspace (Gazebo, ros_gz, ros2_control, ...); depends only on
#            aic.repos, so it stays cached across aic changes
#   aic      installs aic's own rosdep dependencies, builds the aic packages on top, then lists the
#            apt packages the result needs at run time (shared-library closure + rosdep exec
#            dependencies), pinned to the built versions
#   runtime  ros-base + that list + the installed workspace + a Python venv for learned policies
#
# Build parallelism is capped (COLCON_WORKERS x MAKE_JOBS compiler processes) so the C++ build
# fits in ~10 GB of RAM; raise both on a bigger machine.

# Pinned by digest: reproducible, and BuildKit reuses the cached base without asking Docker Hub (rate-limited).
ARG ROS_IMAGE=ros:kilted-ros-base@sha256:a92a7e36a48b6df1c0c6efdc1bd3d32387a86e18192200840f5c0e60a912b5b1

FROM ${ROS_IMAGE} AS deps
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
      > /etc/apt/sources.list.d/gazebo-stable.list
# Third-party sources only: aic's own package.xml files are not copied here, so adding or changing an aic
# package never invalidates the Gazebo build below.
RUN mkdir -p /ws_aic/src/aic
COPY --chmod=644 aic.repos /ws_aic/src/aic/
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get upgrade -y \
 && apt-get install -y python3-numpy python3-toml \
 && cd /ws_aic/src && vcs import . < aic/aic.repos --recursive \
 && apt-get install -y $(sort -u $(find . -iname "packages-$(lsb_release -cs).apt" -o -iname 'packages.apt' | grep -v '/\.git/') | sed '/gz\|sdf/d') \
 && cd /ws_aic && rosdep install --from-paths src --ignore-src --rosdistro kilted -yr \
      --skip-keys "gz-cmake3 DART libogre-dev libogre-next-2.3-dev"

FROM deps AS gz
ARG COLCON_WORKERS=2
ARG MAKE_JOBS=4
RUN --mount=type=cache,target=/ws_aic/build,id=aic_gz-build,sharing=locked \
    cd /ws_aic && . /opt/ros/kilted/setup.bash \
 && export GZ_BUILD_FROM_SOURCE=1 MAKEFLAGS="-j${MAKE_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${MAKE_JOBS}" \
 && colcon build --merge-install --parallel-workers "${COLCON_WORKERS}" \
      --base-paths $(ls -d src/*/ | grep -v '^src/aic/$') \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
 && rm -rf /ws_aic/log

FROM gz AS aic
ARG COLCON_WORKERS=2
ARG MAKE_JOBS=4
COPY --chmod=u=rwX,go=rX --exclude=docker --exclude=.git . /ws_aic/src/aic
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && cd /ws_aic && rosdep install --from-paths src --ignore-src --rosdistro kilted -yr \
      --skip-keys "gz-cmake3 DART libogre-dev libogre-next-2.3-dev"
RUN --mount=type=cache,target=/ws_aic/build,id=aic_gz-build,sharing=locked \
    cd /ws_aic && . /opt/ros/kilted/setup.bash && . install/setup.bash \
 && export MAKEFLAGS="-j${MAKE_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${MAKE_JOBS}" \
 && colcon build --merge-install --parallel-workers "${COLCON_WORKERS}" --base-paths src/aic \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
 && rm -rf /ws_aic/log \
 && rm -rf install/include install/test && find install -name '*.a' -delete
# Run-time apt packages (shared-library owners + rosdep exec deps, no -dev), ROS ones pinned to the versions
# built against, so the runtime stage fails loudly rather than load an ABI-incompatible library.
COPY --chmod=755 docker/aic_gz/runtime_packages.sh /usr/local/bin/
RUN runtime_packages.sh /ws_aic "gz-cmake3 DART libogre-dev libogre-next-2.3-dev" > /runtime-packages.txt \
 && wc -l /runtime-packages.txt

FROM ${ROS_IMAGE} AS runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=deps /etc/apt/sources.list.d/gazebo-stable.list /etc/apt/sources.list.d/
COPY --from=deps /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg /usr/share/keyrings/

# Learned policies run in a venv on top of the system Python, so rclpy and the aic messages come from
# /opt/ros + /ws_aic and torch / lerobot from the venv. Same stack as the Isaac standalone inference
# (Isaac Sim 5.1's torch 2.7.0+cu128, lerobot 0.4.4, numpy 1.x): the numbers a policy sees match, and
# numpy 1.x keeps the ROS message extensions (built against Ubuntu's numpy 1.26) loadable.
# Kept above the workspace layers so an aic rebuild doesn't redownload ~4 GB of wheels. lerobot's training and
# visualisation extras (rerun, wandb, cmake, imageio-ffmpeg, triton: ~1.1 GB) are removed; inference never imports
# them. torch's CUDA libraries (~6 GB) are most of the image.
COPY --chmod=644 docker/aic_gz/policy-constraints.txt /tmp/policy-constraints.txt
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv --system-site-packages /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --retries 10 --timeout 300 \
      --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0 torchvision==0.22.0 \
 && /opt/venv/bin/pip install --no-cache-dir --retries 10 --timeout 300 -c /tmp/policy-constraints.txt \
      "lerobot==0.4.4" diffusers safetensors huggingface_hub opencv-python-headless \
 && /opt/venv/bin/pip install --no-cache-dir "numpy==1.26.4" \
 && /opt/venv/bin/pip uninstall -y rerun-sdk wandb cmake imageio-ffmpeg triton \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} + \
 && /opt/venv/bin/python -c "import torch, numpy, lerobot; from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy; \
assert torch.__version__.startswith('2.7.0'), torch.__version__; assert numpy.__version__ == '1.26.4', numpy.__version__; \
print('[build] torch', torch.__version__, 'lerobot', lerobot.__version__, 'numpy', numpy.__version__)"

COPY --from=aic /runtime-packages.txt /tmp/runtime-packages.txt
RUN apt-get update \
 && xargs -a /tmp/runtime-packages.txt apt-get install -y --no-install-recommends --allow-downgrades \
 && apt-get clean && rm -rf /var/lib/apt/lists/*
COPY --from=aic /ws_aic/install /ws_aic/install
COPY --chmod=644 docker/aic_eval/aic_zenoh_config.json5 /aic_zenoh_config.json5

# Any uid can run it (ROS logs, ~/.gz, HF cache need a writable HOME). gz-transport's default partition is
# hostname:username, which a uid without a passwd entry doesn't resolve consistently (Gazebo's own services then
# go unanswered), so the partition is fixed; the container's network namespace keeps it private anyway.
# Headless ogre2 renders through EGL on the NVIDIA driver the container toolkit mounts
# (NVIDIA_DRIVER_CAPABILITIES must include graphics).
RUN mkdir -p /home/aic && chmod 1777 /home/aic \
 && echo 'source /ws_aic/install/setup.bash' >> /etc/bash.bashrc
ENV HOME=/home/aic \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    RMW_IMPLEMENTATION=rmw_zenoh_cpp \
    GZ_PARTITION=aic_gz \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
# The aic commit the image was built from (docker build --build-arg AIC_COMMIT=$(git rev-parse HEAD)), for run logs.
ARG AIC_COMMIT=unknown
RUN echo "$AIC_COMMIT" > /ws_aic/AIC_COMMIT
CMD ["sleep", "infinity"]
