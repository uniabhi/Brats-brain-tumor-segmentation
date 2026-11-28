# Docker releases

Push a Git tag such as `v1.0.0` on the commit to release. The
[release workflow](../.github/workflows/release.yml) runs the existing CI
workflow on the tagged commit. Once CI passes, it builds both Linux
`amd64` images and pushes them by digest to GitHub Container Registry.
It pulls and tests both images from the registry before adding version tags.
The workflow summary records the digests for exact pulls.

| Runtime | Image tag example |
| --- | --- |
| PyTorch | `ghcr.io/uniabhi/brats-brain-tumor-segmentation:v1.0.0-pytorch` |
| ONNX Runtime | `ghcr.io/uniabhi/brats-brain-tumor-segmentation:v1.0.0-onnx` |

GHCR creates new packages with private visibility. Pulls require package read
access. Authenticate with `docker login ghcr.io` using your GitHub username
and a classic token with `read:packages`. Inside the release workflow,
GitHub issues a repository token with package write access for publishing.
See the [GHCR authentication and visibility guide](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).

After pulling a tagged image, use its full name in place of `neuroseg` or
`neuroseg-onnx` in the [Docker guide](DOCKER.md). Mount the required model
files read-only at runtime. The same mounts work with digest references.
The release smoke tests verify that the registry images serve the app and
report zero available model files before mounts are supplied.
