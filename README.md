# Firer Profiler — Bullet Hit Counting System (BHC)

A computer-vision application that automatically counts bullet hits on targets at a **25 m Small-Arms Range**.  
The system processes live RTSP camera feeds, applies perspective correction, detects hit marks with a fine-tuned ResNet-50 classifier, and presents the results through a PySimpleGUI desktop interface.

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Model](#model)
- [Archive](#archive)
- [License](#license)

---

## Features

| Feature | Description |
|---------|-------------|
| **Firer Registration** | Enter the name and category (Sldr / NCO / JCO / Offr) for up to 4 firers before a shoot. |
| **Live Video Display** | Streams from two RTSP cameras (TGT 1 & TGT 3) are displayed side-by-side in the GUI. |
| **Perspective Correction** | A pre-calibrated homography matrix maps each camera frame to a bird's-eye view of the target. |
| **Background Removal** | Optional Canny-edge-based foreground isolation cleans the target image before analysis. |
| **Hit Detection** | Frame differencing + ResNet-50 CNN classifier identifies and counts bullet holes. |
| **ROI Selection** | Interactive ROI and perspective-point selection helpers in `bhcutils.py`. |

---

## Project Structure

```
Firer-Profiler/
├── psg_bhc_gui.py      # Main application entry point (GUI + event loops)
├── bhcutils.py         # Core utility functions (ROI, perspective, hit detection)
├── assets/             # UI image assets (banner, placeholder)
│   ├── BHC_Banner.png  # (optional) header banner – falls back to black bar if absent
│   └── placeholder.jpg # (optional) initial camera image – falls back to black frame
├── model/              # Trained model directory (not tracked in git)
│   └── bhc_res50.model # ResNet-50 Keras model for bullet-hole classification
├── archive/            # Development & experimental scripts (not part of the application)
│   ├── _main.py        # CLI prototype for single-camera processing
│   ├── Data_Aug.py     # Dataset augmentation script used during model training
│   ├── bk_gr_est_try1.py   # Background estimation experiment
│   ├── cam_persp_corrn.py  # Standalone perspective-correction test
│   ├── frame_dif.py    # Frame-differencing experiment with SSIM
│   ├── gui_sg2.py      # Earlier single-camera GUI prototype
│   ├── ipc_config.py   # IP camera streaming test
│   └── opt_flow_working.py # Optical-flow variance experiment
├── requirements.txt    # Python dependencies
├── .gitignore
└── LICENSE
```

---

## Requirements

- Python 3.7 or newer
- A display server (X11 / Wayland on Linux, or Windows / macOS GUI)
- Two IP cameras accessible via RTSP (or substitute local video files for testing)
- Pre-trained `bhc_res50.model` Keras model placed in the `model/` directory

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/ShawezK/Firer-Profiler.git
cd Firer-Profiler

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
python psg_bhc_gui.py
```

**Workflow:**

1. **Window 1 – Firer Registration**  
   Enter the category and name for each firer, then click **Continue**.

2. **Window 2 – Live Target Display**  
   - Click **Start** to begin streaming from the cameras and collecting frames.  
   - Click **End** to stop the stream; the system runs hit detection and overlays the result on the target image.

3. The annotated result frame (with bullet circles and count labels) is displayed in the target panel.

---

## Configuration

### Camera streams

Edit the RTSP URLs in `psg_bhc_gui.py → main()`:

```python
cam_port1 = "rtsp://admin:password@<camera_ip>:554/..."
cam_port3 = "rtsp://admin:password@<camera_ip>:554/..."
```

### ROI & Perspective matrices

The default ROI rectangles (`r1`, `r3`) and perspective transform matrices (`t1`, `t3`) are calibrated for the reference range setup.  
To recalibrate interactively, use the helpers in `bhcutils.py`:

```python
import bhcutils, cv2
frame = cv2.imread("path/to/reference_frame.jpg")
roi_frame, roi = bhcutils.ROI_sel(frame, sel=True)
transform = bhcutils.Get_Tfm(roi_frame)
print("ROI:", roi)
print("Transform matrix:\n", transform)
```

### Model path

Pass a custom model path to `hit_detector` if the model lives outside the default `model/` directory:

```python
bhcutils.hit_detector(frames, model_path="path/to/your/model.h5")
```

### UI assets

Place optional UI images in the `assets/` directory:

| File | Purpose |
|------|---------|
| `assets/BHC_Banner.png` | Header banner (1300 × 50 px recommended). Falls back to a black bar. |
| `assets/placeholder.jpg` | Initial camera panel image (300 × 610 px recommended). Falls back to a black frame. |

---

## Model

The hit detector relies on a **ResNet-50** model fine-tuned to classify 32 × 32 px image patches as *bullet hole* or *background*.

- Place the trained model at `model/bhc_res50.model` (Keras SavedModel format).
- The model is **not included** in the repository due to its size. Contact the maintainer or retrain using `archive/Data_Aug.py` together with your own labelled dataset.

---

## Archive

The `archive/` directory preserves development and experimental scripts that are **not** part of the production application.  
These files contain hardcoded paths and are provided for reference only.

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
