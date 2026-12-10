# Simulation Policy Training & Serving (OpenVTLA / π₀.₅)

This directory contains the self-contained OpenPI-derived training and serving
runtime (`openpi_runtime`) for vision-only **π₀.₅** and visuo-tactile
**OpenVTLA** (π₀.₅ + shared AnyTouch2 temporal tactile encoder).

## Environment

Use Linux x86-64, NVIDIA GPUs, CUDA 12.8, Python 3.11, and `uv`:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --project examples/training/openpi_runtime --frozen
cp -r examples/training/openpi_runtime/src/openpi/models_pytorch/transformers_replace/* \
  examples/training/openpi_runtime/.venv/lib/python3.11/site-packages/transformers/
```

OpenPI uses the PaliGemma tokenizer (`~/.cache/openpi/big_vision/paligemma_tokenizer.model`).

## Directory Layout

Paths are relative to the repository root:

```text
data/training/hdf5/<task>/*.h5               # collected episodes (HDF5 v2 or legacy .hdf5)
data/training/lerobot/<task>/                # converted LeRobot dataset
data/training/stats/<model>/<task>/          # normalization statistics
weights/pi05_base_pytorch/model.safetensors  # required for both models
weights/anytouch2/checkpoint-4frames.pth     # required for OpenVTLA
outputs/training/<model>/<task>/<run>/       # model and optimizer checkpoints
```

Task IDs: `wc`, `hc`, `rc`, `rr`, `ecs`, `gc`, `ga`, `pd`, `in_usb`, `in_b_v1`, `in_b_v2`. The following full names are also accepted:

`empty_can_selection`, `gear_assembly`, `grasp_chip`, `hardness_classification`, `insert_block_v1`, `insert_block_v2`, `insert_USB`, `pull_drawer`, `roughness_classification`, `roughness_guided_regrasp`, `weight_classification`. The `insert_block` alias selects v1. The two block variants have separate dataset, statistics, and checkpoint paths. All tasks use 10,000 steps except `in_b_v2`, which uses 20,000; global batch size is 64. Dataset and checkpoint paths use the short IDs shown above.

Inspect defaults without installing the runtime:

```bash
python3 examples/training/run.py show --task insert_USB --model openvtla
```

## Convert & Compute Statistics

```bash
uv run --project examples/training/openpi_runtime python examples/training/run.py convert \
  --task insert_USB --hdf5-dir output/insert_USB_...
uv run --project examples/training/openpi_runtime python examples/training/run.py stats \
  --task insert_USB --model openvtla
```

The converter supports both HDF5 v2 (`*.h5` with `image_encoding="jpeg_rgb"`,
`embodiment/state` `(T, 8)`, `tactile/{left,right}/marker_rgb` or Neote streams)
and legacy `public/main` `*.hdf5` files.

## Train

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --project examples/training/openpi_runtime torchrun \
  --standalone --nnodes=1 --nproc-per-node=4 examples/training/run.py train \
  --task insert_USB --model openvtla --exp-name run1
```

## Serve & Evaluate in OpenViTac

1. Launch the OpenPI / OpenVTLA WebSocket server:

```bash
uv run --project examples/training/openpi_runtime python examples/training/run.py serve \
  --task insert_USB --model openvtla --checkpoint outputs/training/openvtla/in_usb/run1/10000 \
  --host 0.0.0.0 --port 8000
```

2. Run closed-loop evaluation from the OpenViTac environment (`run.py serve` outputs absolute joint targets via `AbsoluteActions`):

```bash
# OpenVTLA (4-frame AnyTouch2 tactile clip, 60 Hz cadence):
uv run openvitac eval insert_USB --policy ws://127.0.0.1:8000 \
  --control-mode abs_joint --open-loop-horizon 8 --action-repeat 2 \
  --tactile-history-frames 4 --tactile-history-stride 2 --episodes 10

# Vision-only pi0.5:
uv run openvitac eval insert_USB --policy ws://127.0.0.1:8000 \
  --control-mode abs_joint --no-send-tactile --episodes 10
```
