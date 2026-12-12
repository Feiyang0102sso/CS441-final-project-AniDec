# AniDet local demo

Validated on 2026-11-28 with Windows, Python 3.12.10, an RTX 5070 Laptop GPU (8 GB),
PyTorch 2.9.1 + CUDA 12.8, timm 1.0.22, and Gradio 5.49.1.

## Start

Double-click [`script/start_demo.cmd`](../script/start_demo.cmd). It reuses this demo's running server or starts a hidden
local server, then opens the browser. The actual address is recorded in
`.local_demo/server_info.json`; normally it is http://127.0.0.1:7860/.
Initial Python/CUDA startup can take about a minute. Click a test-set example, then Detect.
The pixel threshold redraws the heatmap without rerunning the model. Click the heatmap
to inspect a pixel. The server listens on the local computer only.

The original entry point also works from the project root:

```powershell
.venv\Scripts\python.exe app.py
```

## Files and scope

- Checkpoint: `ckpts/best/anidet_best.pth`, 243,675,523 bytes.
- SHA256: `4a5a374220cfe902e00c59e39172005deeec3f73d7cefd09a87983da58aebdf4`.
- It loads strictly with the current model: epoch 0, MaskRefiner enabled.
- Six original test images and three ground-truth masks were extracted with HTTP ranges
  from the supplied split ZIP; each extracted file passed its ZIP size and CRC32 checks.
- `data512/` now contains complete train/validation/test image and mask data, including
  the six demo examples. Image-info caption text files are not required by the detector
  dataset loader and were not extracted.
- Full train/validation/test manifests are retained in `.local_demo/manifests/`
  and copied into `data512/` after the corresponding images pass integrity checks.
- Local validation outputs: `.local_demo/outputs/smoke_results.json` and heatmap PNGs.
- Server logs: `.local_demo/server.stdout.log` and `server.stderr.log`.

## Functional validation

The real `app.detect` callback was run on all six images. Model outputs were finite;
overlays had the correct dimensions. Threshold redraw and pixel-query callbacks passed.
Image-level decisions matched the saved reference predictions on these samples.
After the initial CUDA warm-up, the measured callback time was roughly 0.11–0.13 seconds
per 512x512 image on this computer, excluding browser transfer and queueing.

Three inpainting samples were also compared with their ground-truth masks:

| Sample | Local pixel F1 | Saved reference F1 |
|---|---:|---:|
| SDXL, white bandages | 0.98735 | 0.98735 |
| SD, background | 0.98361 | 0.98362 |
| FLUX, bow | 0.41673 | 0.41602 |

The small differences are consistent with different runtime/GPU numerics. This is a
six-image functional check, not a reproduction of full-test metrics. The bow example
still illustrates weak localization. The Pixiv example is detected as AI, but its
part/whole label is incorrect: the UI derives that label from predicted mask area.
Its displayed generator is a closed-set prediction; the true Pixiv generator is unknown.

## Recreate the environment

Install `uv`, use Python 3.12, then run from the project root:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements-demo.lock.txt
```

`requirements-demo.txt` contains the direct demo dependencies; the lock file records
the complete tested environment. These files support the demo, not the full training
or image-generation pipelines. Download the checkpoint separately and put it at the
path above. Six sample files were selected from the project's existing example list;
all train/validation/test images and masks have subsequently been extracted locally.

## Stop

Stop only the process recorded for this local demo:

```powershell
$demoInfo = Get-Content -Raw .local_demo\server_info.json | ConvertFrom-Json
$demoProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $($demoInfo.pid)"
if ($demoProcess.CommandLine -like '*script*serve_demo.py*') {
    Stop-Process -Id $demoInfo.pid
}
```
