#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDS="${CANDS:-c1,c1r,c2,c2a,c3}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"

if [[ "$INSTALL_DEPS" == "1" ]]; then
  python3 - <<'PY' || pip install -q -U "transformers>=5.21.0" accelerate sentencepiece protobuf onnx onnxruntime rapidocr-onnxruntime
import importlib
from packaging import version
import transformers
assert version.parse(transformers.__version__) >= version.parse("5.21.0")
for m in ("accelerate", "onnx", "onnxruntime", "rapidocr_onnxruntime"):
    importlib.import_module(m)
PY
fi

exec python3 "$SCRIPT_DIR/sift_train.py" --stage all --cands "$CANDS" "$@"
