# RoadSense AI — Edge-Aware Road Scene Understanding

A Streamlit computer-vision dashboard that analyzes road-scene images and sampled video frames using object detection, instance segmentation, semantic scene parsing and edge extraction.

## Modules
- **YOLOv8n-seg:** detects common road users and provides instance masks.
- **SegFormer-B0 (Cityscapes):** semantic road-scene parsing for labels such as road, sidewalk, buildings, vegetation and vehicles.
- **OpenCV Canny:** edge map and edge overlay.
- **Dashboard:** image/video input, confidence and edge controls, object table, class counts, road-pixel estimate, processing time and downloadable image/CSV.

## Run on Windows
1. Use Python 3.10 or 3.11.
2. In this folder run:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\activate
   ```
3. Install PyTorch using the correct CPU/CUDA command from https://pytorch.org/get-started/locally/
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. Launch:
   ```powershell
   streamlit run app.py
   ```

First run downloads pretrained weights; internet is required. CPU is supported but semantic parsing may be slow. CUDA GPU is recommended.

## Dataset download and batch analysis

The dashboard includes a **BDD100K Dataset** mode. It can download and extract the BDD100K 100K-image archive from the public Hugging Face mirror `Xing1210/bdd100k` (archive about 5.7 GB), then analyze a selected split in batches. The download is images-only; it does not include BDD100K's official detection/drivable-area annotation packages or the 1.8 TB video set.

You can also download from the terminal:

```powershell
python download_dataset.py
```

The downloader saves the archive under `data/downloads/` and extracts images under `data/bdd100k/`. The dashboard's dataset path should point to the extracted image split or its parent folder. Select `val` for a manageable demo; use a small batch first because model inference can be slow on CPU.

## Dataset and evaluation
For a formal evaluation, use BDD100K or Cityscapes, follow the original licence/terms and cite the official source. The included downloader obtains an image archive mirror for inference/batch exploration; for ground-truth metrics, separately obtain the official BDD100K annotations from the official portal and align them to the image split.
- https://www.cityscapes-dataset.com/
- https://bdd-data.berkeley.edu/\n- BDD100K official download documentation: https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst\n- Image archive mirror: https://huggingface.co/datasets/Xing1210/bdd100k

This project currently uses pretrained models for inference; it does not train/fine-tune on your own dataset. Keep a held-out annotated test subset and report detection precision/recall/mAP and segmentation mean IoU if you conduct quantitative evaluation. Do not claim accuracy from a few demo images.

## Structure
- `app.py` — Streamlit dashboard
- `vision_pipeline.py` — YOLO, SegFormer and Canny pipeline
- `requirements.txt` — dependencies
- `.gitignore` — ignores environments, model weights and videos

## Limitations
Small/distant objects, unusual weather/night scenes and domain differences can reduce performance. Video mode analyzes sampled frames and exports a CSV, not a rendered annotated video. This is an academic prototype, not a safety-critical autonomous-driving system.
