"""Build a Kaggle script-kernel folder from sift_train.py.

Kaggle script kernels run with no CLI args, so the entry point uses DEFAULT_ARGS when sys.argv is empty
and the real argv otherwise (needed: describe shard workers re-launch this file with --describe-shard).

Usage: python make_kernel.py smoke|full
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = {
    "smoke": (["--smoke", "--stage", "all", "--describe-limit", "24"], "sift-omnideberta-smoke"),
    "full": (["--stage", "all"], "sift-omnideberta-finetune"),
    # round 2 on dataset v3 (ships real OCR for every image): only the two candidates that won the pilot
    "v3prep": (["--stage", "prep", "--seed-work", "/kaggle/input"], "sift-omnideberta-v3prep"),  # descriptions + targets, no OCR needed
    "v3": (["--stage", "all", "--cands", "c1,c2", "--seed-work", "/kaggle/input"], "sift-omnideberta-v3"),
    # description stage only, same kernel slug as smoke: quick check of a new VLM on Kaggle
    "smokedesc": (["--smoke", "--stage", "describe", "--describe-limit", "24"], "sift-omnideberta-smoke"),
}
mode = sys.argv[1]
default_args, slug = MODES[mode]
src = (HERE / "sift_train.py").read_text()
tail = 'if __name__ == "__main__":\n    raise SystemExit(main())'
assert src.rstrip().endswith(tail), "unexpected entry point"
entry = (
    'if __name__ == "__main__":\n'
    f'    DEFAULT_ARGS = {default_args!r}  # Kaggle script kernels get no CLI args\n'
    '    raise SystemExit(main(sys.argv[1:] or DEFAULT_ARGS))\n'
)
out = HERE / f"push_{mode}"
out.mkdir(exist_ok=True)
(out / "sift_train_kernel.py").write_text(src.rstrip()[: -len(tail)] + entry)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"debojeetghosh/{slug}", "title": slug, "code_file": "sift_train_kernel.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": (["debojeetghosh/sift-screenshot-dataset-v3", "debojeetghosh/sift-v3-work"] if mode.startswith("v3") else ["debojeetghosh/sift-screenshot-dataset"]),
    "competition_sources": [], "kernel_sources": ["debojeetghosh/sift-omnideberta-v3prep"] if mode == "v3" else [], "model_sources": [],
}, indent=2))
print(f"wrote {out}")
