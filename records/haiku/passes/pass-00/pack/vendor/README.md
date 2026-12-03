# vendor/task-python

`packaging` 26.3 (Apache-2.0 or BSD-2-Clause, licenses beside it), copied unchanged from this pod's own
`/usr/local/lib/python3.11/dist-packages`. Nothing here is task code.

Why it is here: the task's tool imports `safetensors.torch`, which imports `packaging.version`, and on this
pod the task's interpreter (`/opt/conda/bin/python`, a uv environment rebuilt from the task's Dockerfile) was
built without `packaging`, so every run of the tool died at import (smoke 1, exp 001). The world script puts
this directory on the tool's module path, after the task's runtime, only when the task's interpreter cannot
import `packaging` by itself. Once the pod's interpreter has the module, this copy is never on any path.
