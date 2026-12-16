<h1 align="center">OpenViTac</h1>
<h3 align="center">Learning and Benchmarking Visuo-Tactile Policies<br>in a Unified Sim-and-Real Framework</h3>

<p align="center">
  <strong>A unified benchmark for robots that see and feel.</strong>
</p>

<p align="center">
  <a href="https://fvl-repo.github.io/OpenViTac/"><img src="https://img.shields.io/badge/Project-Website-2458b3?style=for-the-badge" alt="Project website"></a>
  <a href="https://github.com/FVL-Repo/OpenViTac"><img src="https://img.shields.io/badge/GitHub-Code-202a3b?style=for-the-badge&logo=github" alt="GitHub code"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Get-Started-2458b3?style=for-the-badge" alt="Get started"></a>
</p>
<p align="center">
  <a href="https://arxiv.org/pdf/2610.10384v1"><img src="https://img.shields.io/badge/Paper-PDF-2458b3?style=flat-square" alt="Paper PDF"></a>
  <a href="https://huggingface.co/datasets/FVL-Lab/OpenViTac"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-2458b3?style=flat-square&logo=huggingface" alt="Hugging Face dataset"></a>
  <a href="https://www.modelscope.cn/datasets/FVLRepo/OpenViTac"><img src="https://img.shields.io/badge/ModelScope-Dataset-2458b3?style=flat-square" alt="ModelScope dataset"></a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;|&nbsp;
  <a href="#benchmark">Benchmark</a> &nbsp;|&nbsp;
  <a href="#openvtla">OpenVTLA</a> &nbsp;|&nbsp;
  <a href="#results">Results</a> &nbsp;|&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;|&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="docs/media/teaser.png"><img src="docs/media/teaser.png" width="100%" alt="OpenViTac overview: paired simulation and real-world tasks, four tactile capabilities, three sensor types, and comparative policy evaluation."></a>
  <br>
  <sub>One benchmark. Paired simulation and reality. Four dimensions of touch.</sub>
</p>

**OpenViTac** is a visuo-tactile manipulation benchmark for evaluating robot policies across UIPC-backed soft-body simulation and the real world. It brings physical-property perception, fragile objects, sustained contact, and precision insertion into a shared evaluation framework for **VLA**, **WAM**, and **VTLA** policies.

Building on the benchmark, **OpenVTLA** adapts a pretrained vision-language-action model to touch through a temporally aware tactile encoder and token-level integration.

<details>
<summary><strong>Authors and affiliations</strong></summary>

Yifan Wu<sup>1,*</sup>, Qin Li<sup>3,*</sup>, Nan Min<sup>1,*</sup>, Guojin Zhong<sup>1,†</sup>, Haoyu Zhao<sup>1,†</sup>, Zhiyuan Li<sup>1</sup>, Houze Xu<sup>1</sup>, Shengqi Xu<sup>1</sup>, Xingyao Lin<sup>1</sup>, Zijie Diao<sup>1,2</sup>, Zhaoxiang Liu<sup>6</sup>, Shiguo Lian<sup>6</sup>, Shunlin Lu<sup>5</sup>, Shihao Zhao<sup>5</sup>, Ziyi Ye<sup>1,‡</sup>, Zuxuan Wu<sup>1,2,5,‡</sup>, Yu-Gang Jiang<sup>1</sup>

<sup>1</sup> Fudan University · <sup>2</sup> Shanghai Innovation Institute · <sup>3</sup> Hefei University of Technology · <sup>5</sup> Neote AI · <sup>6</sup> China Unicom

<sup>*</sup> Equal contribution. <sup>†</sup> Project leaders. <sup>‡</sup> Corresponding authors.

</details>

## Highlights

| Simulation tasks (UIPC) | Tactile capabilities | Embodied setups | Tactile sensor types | Runtime architecture |
| :---: | :---: | :---: | :---: | :---: |
| **10** | **4** | **4** | **3** | **Isaac Sim 6.1 / Lab 3.0 + UIPC** |

- **Process-isolated UIPC tactile physics:** `openvitac_tactile` runs soft-body contact and fragile-object fracture physics (`pyuipc`) in an isolated worker alongside Isaac Lab / PhysX, driving **GsMini**, **XenseWS**, and **Neote** sensors across **Franka Panda** and **Robotiq 2F-85** grippers.
- **Unified task & policy interface:** Deterministic seeding, domain randomization, scripted experts, compact RGB-JPEG HDF5 v2 recording, custom Python policies, and built-in **OpenPI / OpenVTLA WebSocket** evaluation share one CLI (`openvitac`).
- **End-to-end training & serving:** [`examples/training/`](examples/training/) provides dataset conversion, OpenVTLA / π₀.₅ fine-tuning, and WebSocket serving; [`examples/policies/`](examples/policies/) provides ready-to-run adapters and mock servers.

## Benchmark

<details>
<summary><strong>View the capability taxonomy</strong></summary>

<p align="center">
  <img src="docs/media/capability_taxonomy.png" width="760" alt="Taxonomy of the four tactile capabilities and their benchmark tasks.">
</p>

</details>

Ten UIPC-ported manipulation tasks across four complementary tactile capabilities are registered in [`openvitac_tasks`](packages/tasks/src/openvitac_tasks/):

| Capability | What it tests | Tasks |
| :--- | :--- | :--- |
| **Property perception** | Infer physical properties that are visually ambiguous | `weight_classification`, `hardness_classification`, `roughness_classification`, `roughness_guided_regrasp`, `empty_can_selection` |
| **Fragility-aware** | Regulate contact without damaging delicate objects | `grasp_chip` |
| **Contact-rich** | Maintain effective contact during manipulation | `gear_assembly`, `pull_drawer` |
| **Precision manipulation** | Align and insert under tight geometric tolerances | `insert_USB`, `insert_block` |

### Four Embodiment × Sensor Combinations

Any task can be run across four hardware/sensor combinations via `--embodiment` and `--sensor`:

| Embodiment | Sensor | Recorded tactile streams |
| :--- | :--- | :--- |
| `franka_panda_gsmini` | `gsmini` (default) | `rgb`, `marker_rgb`, `depth` (320×240, 7×9 markers) |
| `franka_panda_gsmini` | `neote` | `rgb`, `gel_particle`, `force_field`, `force_field_img`, `depth` |
| `franka_panda_xense` | `xense_ws` | `rgb`, `marker_rgb`, `depth` (400×700, 20×11 markers) |
| `franka_robotiq_xense` | `xense_ws` | `rgb`, `marker_rgb`, `depth` (400×700, 20×11 markers) |

<p align="center">
  <a href="docs/media/real_sim_alignment.png"><img src="docs/media/real_sim_alignment.png" width="100%" alt="Agent-assisted real-to-sim alignment."></a>
</p>

## OpenVTLA

<p align="center">
  <a href="docs/media/tactile_design.png"><img src="docs/media/tactile_design.png" width="100%" alt="Tactile adaptation design space for pretrained VLAs."></a>
</p>

OpenVTLA prepends AnyTouch2 temporal tactile tokens (`[-6, -4, -2, 0]` frames at 60 Hz) to **π₀.₅** without altering the action expert. See [`examples/training/README.md`](examples/training/README.md) for training and serving details.

## Results

Paper benchmark results across original 11 simulation / 8 real-world tasks:

| Policy | Family | Simulation success (%) | Real-world success (%) |
| :--- | :---: | ---: | ---: |
| **OpenVTLA (ours)** | VTLA | **68.7** | **54.6** |
| FTP-1 | VTLA | 61.2 | 51.9 |
| N0-VTLA | VTLA | 51.1 | 49.6 |
| N0-TWAM | WAM | 53.3 | 48.5 |
| π₀.₅ | VLA | 48.6 | 41.0 |

## Quick start

### 1. Environment Setup

Requires Linux x86-64, NVIDIA GPU, Python 3.12, and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/FVL-Repo/OpenViTac.git
cd OpenViTac
uv sync
```

List registered tasks and presets:

```bash
uv run openvitac tasks
```

### 2. Collect Scripted Demonstrations

```bash
# Single episode on default Franka Panda + GsMini
uv run openvitac collect insert_USB --seed 0 --out output

# Multi-seed batch with Robotiq 2F-85 + XenseWS
uv run openvitac collect gear_assembly --seeds 0..9 \
  --embodiment franka_robotiq_xense --sensor xense_ws --out output

# Fragility-aware potato-chip handling with Panda + XenseWS
uv run openvitac collect grasp_chip --seed 0 \
  --embodiment franka_panda_xense --sensor xense_ws --out output

# Neote particle + dense force-field streams
uv run openvitac collect weight_classification --episodes 5 \
  --embodiment franka_panda_gsmini --sensor neote --out output
```

Each episode writes a self-contained HDF5 v2 trajectory (`episode.h5`), preview video (`video.mp4`), run log, and `summary.json`.

<details>
<summary><strong>HDF5 v2 schema overview</strong></summary>

```text
root attrs: schema_version=2, episode_id, task_id, sim_dt, seed, instruction, outcome, image_encoding="jpeg_rgb"
├── step                             (T,) int64
├── timestamp_us                     (T,) int64
├── embodiment/
│   ├── joint                        (T, J) float32
│   ├── joint_vel                    (T, J) float32
│   ├── action                       (T, A) float32
│   ├── state                        (T, 8) float32    [7 arm joints, 1 scalar gripper]
│   └── ee                           (T, 7) float32    [x, y, z, qw, qx, qy, qz]
├── observation/<role>/rgb           (T,) vlen uint8   RGB-JPEG bytes
├── tactile/<side>/
│   ├── rgb | marker_rgb | gel_particle | force_field_img   (T,) vlen uint8 RGB-JPEG
│   ├── depth                        (T, H, W) float32
│   ├── force_field                  (T, Hf, Wf, 3) float32
│   └── pose                         (T, 7) float32
├── actor/<name>                     (T, 7) float32    [x, y, z, qw, qx, qy, qz]
└── meta/                            joint_names, action, cameras, tactile, randomization
```

</details>

### 3. Train & Evaluate Policies

```bash
# Evaluate a custom Python policy
PYTHONPATH=. uv run openvitac eval insert_USB \
  --policy examples.policies.custom_policy:HoldPosePolicy --episodes 3

# Evaluate an OpenVTLA WebSocket policy server (`run.py serve` returns abs joint targets)
uv run openvitac eval insert_USB --policy ws://127.0.0.1:8000 \
  --control-mode abs_joint --open-loop-horizon 8 --action-repeat 2 \
  --tactile-history-frames 4 --tactile-history-stride 2 --episodes 10
```

See [`examples/README.md`](examples/README.md) for the complete policy integration and OpenVTLA training guide.

## Repository Map

```text
OpenViTac/
├── packages/
│   ├── spec/        # Pure-data embodiment, sensor, tool, and scene specs
│   ├── tactile/     # Process-isolated UIPC soft-body tactile worker & client
│   ├── sim/         # Isaac Sim / Lab scene builder, Env wrapper, optical renderers
│   ├── tasks/       # Ten benchmark tasks, motion primitives, and scripted experts
│   ├── data/        # HDF5 v2 reader/writer with RGB-JPEG image encoding
│   └── cli/         # `openvitac` CLI (tasks, collect, eval, sample-seeds) & OpenPI client
├── examples/
│   ├── policies/    # Custom Python policy, OpenPI mock server, HDF5 reader examples
│   └── training/    # Self-contained OpenVTLA / pi0.5 LeRobot conversion, training, serving
├── docs/            # Paper figures and media assets
├── typings/         # Type stubs for h5py and pxr
└── assets/          # Robot, tactile gelpad, and object USD/tet meshes
```

## Documentation

| Topic | Where to look |
| :--- | :--- |
| Connect custom Python policies & OpenPI WebSocket servers | [Policy & training guide](examples/README.md) |
| Convert HDF5 to LeRobot, train & serve OpenVTLA / π₀.₅ | [Training guide](examples/training/README.md) |
| CLI reference | `uv run openvitac --help` |

## Citation

```bibtex
@misc{wu2026openvitac,
  title={OpenViTac: Learning and Benchmarking Visuo-Tactile
         Policies in a Unified Sim-and-Real Framework},
  author={Wu, Yifan and Li, Qin and Min, Nan and Zhong, Guojin
          and Zhao, Haoyu and Li, Zhiyuan and Xu, Houze
          and Xu, Shengqi and Lin, Xingyao and Diao, Zijie
          and Liu, Zhaoxiang and Lian, Shiguo and Lu, Shunlin
          and Zhao, Shihao and Ye, Ziyi and Wu, Zuxuan
          and Jiang, Yu-Gang},
  year={2026}
}
```
