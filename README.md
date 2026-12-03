# RoadSense AI — Edge-Aware Road Scene Understanding

A computer vision dashboard built with Streamlit to analyze road-scene images and sampled video frames using object detection, instance segmentation, semantic scene parsing, and edge extraction.

## Project Overview

RoadSense AI combines multiple computer vision techniques to provide a detailed understanding of road environments. It identifies common road objects, labels different regions of the scene, and highlights visual boundaries.

The project is an academic prototype for road-scene perception and can serve as a foundation for future intelligent transportation and autonomous-driving research.

## Modules

- **YOLOv8n-seg:** Detects common road users and provides object-level instance masks.
- **SegFormer-B0 (Cityscapes):** Performs semantic scene parsing for classes such as road, sidewalk, buildings, vegetation, sky, and vehicles.
- **OpenCV Canny:** Extracts edges and generates edge maps and overlays.
- **Streamlit Dashboard:** Supports image and video input, adjustable confidence and edge controls, object tables, class counts, road-pixel estimates, processing time, and downloadable image/CSV outputs.

## Technologies Used

- Python
- Streamlit
- Ultralytics YOLOv8
- SegFormer-B0
- PyTorch
- OpenCV
- Pillow
- NumPy
- Pandas
- BDD100K dataset

## Run on Windows

### 1. Requirements

- Python 3.10 or 3.11
- Internet connection for downloading pretrained model weights on first use
- CPU or CUDA-compatible GPU

A GPU is recommended because semantic parsing can be slow on CPU.

### 2. Clone the repository

```powershell
git clone https://github.com/shreyrey-16/RoadSense-AI.git
cd RoadSense-AI
```

### 3. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

Install PyTorch using the appropriate CPU or CUDA command from the official PyTorch website:

https://pytorch.org/get-started/locally/

Then install the project dependencies:

```powershell
pip install -r requirements.txt
```

### 5. Launch the dashboard

```powershell
streamlit run app.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

## Dataset Download and Batch Analysis

The dashboard includes a **BDD100K Dataset** mode for downloading and analyzing road-scene images.

The project can download and extract an images archive from the public Hugging Face mirror:

[Xing1210/bdd100k](https://huggingface.co/datasets/Xing1210/bdd100k)

The archive is approximately 5.7 GB. The downloader saves the archive under `data/downloads/` and extracts images under `data/bdd100k/`.

You can also download the dataset from the terminal:

```powershell
python download_dataset.py
```

The downloaded image archive is intended for inference and batch exploration. It does not include the official BDD100K detection or drivable-area annotation packages, nor the full video dataset.

For a manageable demonstration, select the `val` split and begin with a small batch of images. Processing time depends on the hardware and enabled models.

## Dataset and Evaluation

For ground-truth evaluation, use the corresponding BDD100K annotations and match them to the analyzed image files.

The evaluation module compares predicted object detections with ground-truth bounding boxes and calculates detection metrics such as precision, recall, and mAP at an IoU threshold.

For formal evaluation, use the dataset according to its original licence and terms.

- [BDD100K Official Website](https://bdd-data.berkeley.edu/)
- [BDD100K Download Documentation](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)
- [Cityscapes Dataset](https://www.cityscapes-dataset.com/)
- [BDD100K Image Archive Mirror](https://huggingface.co/datasets/Xing1210/bdd100k)

This project uses pretrained models for inference and does not train or fine-tune them on a custom dataset. Quantitative results should be reported using a suitable annotated evaluation set; a few demonstration images are not sufficient to establish model accuracy.

## Project Structure

```text
RoadSense-AI/
├── app.py
├── vision_pipeline.py
├── download_dataset.py
├── evaluate_bdd100k.py
├── requirements.txt
├── README.md
├── .gitignore
└── assets/
```

- `app.py` — Streamlit dashboard and user interface
- `vision_pipeline.py` — YOLO, SegFormer, and Canny processing pipeline
- `download_dataset.py` — BDD100K image download and extraction
- `evaluate_bdd100k.py` — Ground-truth object detection evaluation
- `requirements.txt` — Python dependencies
- `.gitignore` — Excludes virtual environments, datasets, caches, and generated files

## Limitations

- Small, distant, or occluded objects may be missed.
- Night scenes, unusual weather, and domain differences can reduce model performance.
- Video mode analyzes sampled frames and exports results to CSV; it does not generate a fully annotated output video.
- The project does not perform vehicle control, path planning, or autonomous navigation.
- The system has not been deployed or benchmarked on dedicated edge hardware.
- This is an academic computer vision prototype, not a safety-critical autonomous-driving system.

## Future Scope

- Fine-tuning and evaluating models on road-scene datasets
- Improving detection of small and distant objects
- Optimizing inference for edge devices
- Adding tracking and annotated video export
- Exploring real-time road-scene perception applications

## Author

Developed as an academic project in Robotics and Artificial Intelligence.