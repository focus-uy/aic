# aic_gz: headless Gazebo evaluation image

Gazebo, aic_controller, aic_engine and the aic packages, all built from this checkout (same `aic.repos` and
`GZ_BUILD_FROM_SOURCE=1` as `docker/aic_eval`), plus a Python venv for learned policies (torch 2.7.0+cu128,
lerobot 0.4.4, numpy 1.26: the Isaac standalone inference stack, see `policy-constraints.txt`).

```bash
# from the aic root; build from a clean tree (BuildKit reads the context while it builds)
docker build -f docker/aic_gz/Dockerfile --build-arg AIC_COMMIT=$(git rev-parse HEAD) -t aic_gz .
docker/aic_gz/run.sh <command...>     # GPU, own network namespace, runs as you, removed on exit
```

Stages: `deps` (third-party sources + build deps) -> `gz` (third-party build; depends only on `aic.repos`, so it
stays cached when aic changes) -> `aic` (aic packages; computes the run-time apt packages with
`runtime_packages.sh`) -> `runtime` (no compilers, headers or -dev packages). The C++ build runs
`COLCON_WORKERS` x `MAKE_JOBS` compilers (2 x 4 by default, ~10 GB RAM); raise them with `--build-arg`.

Rendering is headless ogre2 over EGL on the NVIDIA driver, so the host needs the NVIDIA container toolkit.
