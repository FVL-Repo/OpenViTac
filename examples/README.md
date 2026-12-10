# Examples: Policy Evaluation & Training

Everything needed to train a policy on OpenViTac demonstrations and connect it
to simulation evaluation lives under `examples/`:

- [`policies/`](policies/) — Connect custom Python policies, inspect HDF5 v2
  episodes, or test the OpenPI WebSocket wire contract locally.
- [`training/`](training/) — Self-contained OpenPI-derived runtime for converting
  episodes, training vision-only **π₀.₅** and visuo-tactile **OpenVTLA**, and
  serving checkpoints over WebSocket.

---

## 1. Custom Python Policy

Implement `reset(task, obs, *, world=...)`, `act(obs)`, and `close()` — see
[`policies/custom_policy.py`](policies/custom_policy.py):

```bash
PYTHONPATH=. uv run openvitac eval insert_USB \
  --policy examples.policies.custom_policy:HoldPosePolicy \
  --seed 0 --steps 20
```

`EnvObservation` provides:
- `obs.images`: `{"head": (H, W, 3), "wrist": (H, W, 3)}` `uint8` RGB
- `obs.state`: `(8,)` `float32` `[7 arm joints, 1 scalar gripper qpos]`
- `obs.ee_pos`, `obs.ee_quat`: `(3,)` and `(4,)` `XYZW`
- `obs.tactile`: `tactile_rgb`, `tactile_marker_rgb`, `tactile_depth`,
  `tactile_gel_particle`, `tactile_force_field`, `tactile_force_field_img`
- `obs.instruction`: task prompt string

Actions returned from `act(obs)` can be an `(8,)` joint target `[7 arm, 1 gripper]`
or a Cartesian `Action` (`ee_pos`, `ee_quat`, `gripper_qpos`) matching `env.step(...)`.

---

## 2. OpenPI / OpenVTLA WebSocket Server

[`openvitac eval`](../packages/cli/src/openvitac_cli/commands/eval.py) includes
a built-in WebSocket client speaking the OpenPI `msgpack_numpy` protocol.

### Wire Payload

On connect, the server sends a packed metadata dict (`msgpack_numpy.packb({...})`).
Each inference request receives a packed observation dict:

| Key | Shape / Type | When sent |
| :--- | :--- | :--- |
| `"observation/image"` | `(S, S, 3)` `uint8` RGB | Always (`--image-size S`, default `224`) |
| `"observation/wrist_image"` | `(S, S, 3)` `uint8` RGB | When wrist camera exists |
| `"observation/state"` | `(8,)` `float32` `[arm7, gripper1]` | Always |
| `"prompt"` | `str` | Always |
| `"observation/left_tactile_image"`, `"observation/right_tactile_image"` | `(S, S, 3)` `uint8` | `--send-tactile` (default) & `--tactile-history-frames 1` |
| `"observation/left_tactile_clip"`, `"observation/right_tactile_clip"` | `(F, S, S, 3)` `uint8` | `--send-tactile` & `--tactile-history-frames F` (`> 1`, e.g. `4` for OpenVTLA) |

The server responds with `{"actions": np.ndarray}` of shape `(H, 8)` `float32`.
Use `--control-mode relative_joint` when the server predicts `[target_arm7 - state_arm7, target_gripper1]`,
or `--control-mode abs_joint` for absolute joint targets. Use `--action-repeat 2`
when evaluating policies trained on 60 Hz (`--record-every 2`) trajectories inside
120 Hz physics.

### Verify the Wire Contract Locally (Mock Server)

```bash
# Terminal 1:
uv run python examples/policies/openpi_mock_server.py --port 8000

# Terminal 2:
uv run openvitac eval insert_USB --policy ws://127.0.0.1:8000 \
  --tactile-history-frames 4 --tactile-history-stride 2 --action-repeat 2 \
  --steps 20 --no-video
```

### Real OpenVTLA / π₀.₅ Training & Serving

See [`training/README.md`](training/README.md) for the full `convert` → `stats` →
`train` → `serve` workflow using `examples/training/run.py`.

---

## 3. Reading Recorded HDF5 v2 Episodes

```bash
uv run python examples/policies/read_hdf5.py path/to/episode.h5
```
