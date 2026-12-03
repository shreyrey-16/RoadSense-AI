import io
import os
import time
import tempfile
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from vision_pipeline import RoadSensePipeline, Config


st.set_page_config(page_title="RoadSense AI", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1020;color:#eaf0fa}
[data-testid="stSidebar"]{background:#111a2e}
.hero{padding:1.2rem;border:1px solid #263651;border-radius:16px;background:linear-gradient(120deg,#111a2e,#1b2a45)}
.hero h1{margin:0;color:#f4f8ff}.hero p{color:#a8bbd7;margin:.35rem 0 0}
</style>
<div class="hero"><h1>🚦 RoadSense AI</h1>
<p>Edge-Aware Road Scene Understanding · Detection · Segmentation · Canny edges</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    return RoadSensePipeline()


def confidence_summary(objects, threshold=0.75):
    """Return detection statistics. These are not ground-truth accuracy metrics."""
    scores = [float(obj.get("confidence", 0.0)) for obj in objects]
    class_counts = Counter(str(obj.get("class", "unknown")) for obj in objects)
    return {
        "total_objects": len(objects),
        "avg_confidence": float(np.mean(scores)) if scores else 0.0,
        "high_confidence_count": sum(score >= threshold for score in scores),
        "class_counts": class_counts,
    }


def show_confidence_metrics(objects, threshold=0.75, heading="Prediction statistics"):
    stats = confidence_summary(objects, threshold)
    st.subheader(heading)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total detections", stats["total_objects"])
    c2.metric("Average confidence", f'{stats["avg_confidence"] * 100:.1f}%')
    c3.metric(f'Confidence ≥ {threshold:.2f}', stats["high_confidence_count"])
    c4.metric("Detected classes", len(stats["class_counts"]))
    st.caption(
        "Confidence describes the model's score for its detections; it is not "
        "prediction accuracy. Accuracy/precision/recall/mAP require ground-truth labels."
    )
    if stats["class_counts"]:
        class_df = pd.DataFrame(
            [{"class": name, "detections": count}
             for name, count in stats["class_counts"].most_common()]
        ).set_index("class")
        st.bar_chart(class_df)
    return stats


with st.sidebar:
    st.header("Analysis controls")
    conf = st.slider("Detection confidence", .10, .90, .35, .05)
    alpha = st.slider("Mask opacity", .10, .90, .45, .05)
    low = st.slider("Canny lower threshold", 0, 250, 70, 5)
    high = st.slider("Canny upper threshold", 5, 300, 160, 5)
    semantic = st.toggle("Cityscapes scene parsing", True)
    high_conf_threshold = st.slider(
        "High-confidence cutoff", 0.50, 0.99, 0.75, 0.05,
        help="Used only to count detections above this confidence score. It is not an accuracy threshold."
    )

mode = st.radio("Input", ["Image", "Video", "BDD100K Dataset"], horizontal=True)

if mode == "BDD100K Dataset":
    st.subheader("BDD100K dataset")
    st.write("Analyze images from an extracted BDD100K folder.")
    st.info(
        "Dataset analysis shows prediction statistics. After it finishes, use the "
        "ground-truth evaluation section below to calculate precision, recall and mAP "
        "on the exact same successfully analyzed images."
    )
    download_col, path_col = st.columns([1, 2])
    with download_col:
        if st.button("Download BDD100K images (~5.7 GB)", type="primary"):
            with st.spinner("Downloading and extracting BDD100K. Check the terminal for progress..."):
                try:
                    from download_dataset import download_bdd100k
                    dataset_root = download_bdd100k()
                    st.success(f"Dataset downloaded to: {dataset_root}")
                except Exception as e:
                    st.error("Dataset download failed. You can use the manually downloaded and extracted folder path.")
                    st.exception(e)
    with path_col:
        default_dataset = Path(__file__).parent / "data" / "bdd100k" / "bdd100k" / "images" / "100k" / "val"
        dataset_path = st.text_input("Dataset image folder", value=str(default_dataset))

    split = st.selectbox("Split", ["val", "train", "test"], index=0)
    max_images = st.slider(
        "Maximum images to analyze", min_value=5, max_value=100000,
        value=100, step=50
    )
    run_dataset = st.button("Run dataset batch analysis")

    if run_dataset:
        base = Path(dataset_path).expanduser()
        selected_split = split.lower()

        # Resolve the selected split even when BDD100K is nested as
        # images/100k/{train,val,test} under the chosen dataset root.
        if base.name.lower() in {"train", "val", "test"}:
            if base.name.lower() != selected_split:
                base = base.parent / selected_split
            search_root = base
            split_is_root = True
        elif (base / selected_split).is_dir():
            search_root = base / selected_split
            split_is_root = True
        else:
            search_root = base
            split_is_root = False

        if not search_root.exists():
            st.error(f"Folder not found: {search_root}. Select the extracted image folder.")
            st.stop()

        image_candidates = (
            p for p in search_root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if split_is_root:
            image_paths = sorted(image_candidates, key=lambda p: str(p).lower())
        else:
            # Root may contain images/100k/train, images/100k/val, etc.
            # Keep only files whose path actually includes the selected split.
            image_paths = sorted(
                (p for p in image_candidates
                 if selected_split in {part.lower() for part in p.parts}),
                key=lambda p: str(p).lower()
            )
        image_paths = image_paths[:max_images]
        if not image_paths:
            st.error("No images found in this folder.")
            st.stop()

        st.write(f"Analyzing {len(image_paths)} images from split `{selected_split}` in `{search_root}`")
        try:
            pipe = get_pipeline()
        except Exception as e:
            st.error("Could not initialize the models. Check internet access for pretrained weights.")
            st.exception(e)
            st.stop()

        cfg = Config(
            confidence=conf, alpha=alpha, canny_low=low, canny_high=high,
            semantic=semantic, high_confidence_threshold=high_conf_threshold
        )
        progress = st.progress(0)
        rows, samples, all_objects = [], [], []
        successful_image_paths = []
        successful_images = 0
        for i, image_path in enumerate(image_paths):
            try:
                rgb = np.array(Image.open(image_path).convert("RGB"))
                result = pipe.process(rgb, cfg)
                objects = result["objects"]
                all_objects.extend(objects)
                stats = confidence_summary(objects, high_conf_threshold)
                rows.append({
                    "image": image_path.name,
                    "objects": stats["total_objects"],
                    "avg_confidence_pct": round(stats["avg_confidence"] * 100, 2),
                    "high_confidence_detections": stats["high_confidence_count"],
                    "classes": ", ".join(stats["class_counts"].keys()),
                    "road_share_pct": result["road_share"],
                })
                successful_images += 1
                successful_image_paths.append(str(image_path.resolve()))
                if len(samples) < 6:
                    samples.append((image_path.name, result["detected"]))
            except Exception as e:
                rows.append({"image": image_path.name, "error": str(e)})
            progress.progress((i + 1) / len(image_paths))

        # Persist the exact successful image paths so the separate evaluation button
        # can score precisely this analyzed subset on the next Streamlit rerun.
        st.session_state["roadsense_analyzed_image_paths"] = successful_image_paths
        st.session_state["roadsense_analyzed_image_count"] = len(successful_image_paths)
        df = pd.DataFrame(rows)
        all_stats = confidence_summary(all_objects, high_conf_threshold)
        successful_rows = df[df["objects"].notna()] if "objects" in df else pd.DataFrame()
        class_df_saved = None
        if all_stats["class_counts"]:
            class_df_saved = pd.DataFrame(
                [{"class": name, "detections": count}
                 for name, count in all_stats["class_counts"].most_common()]
            ).set_index("class")
        st.session_state["roadsense_analysis_display"] = {
            "df": df, "stats": all_stats, "successful_images": successful_images,
            "successful_rows": successful_rows, "class_df": class_df_saved,
            "samples": samples, "high_conf_threshold": high_conf_threshold,
        }
        st.subheader("Dataset summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Images successfully processed", successful_images)
        m2.metric("Total detections", all_stats["total_objects"])
        m3.metric("Average confidence", f'{all_stats["avg_confidence"] * 100:.1f}%')
        m4.metric(f'Confidence ≥ {high_conf_threshold:.2f}', all_stats["high_confidence_count"])
        st.caption(
            "These are prediction statistics, not correctness scores. To calculate "
            "precision, recall or mAP, add the matching BDD100K detection annotations."
        )
        if successful_images:
            successful_rows = df[df["objects"].notna()] if "objects" in df else pd.DataFrame()
            if not successful_rows.empty:
                st.metric("Mean detected objects / image", f'{successful_rows["objects"].mean():.2f}')
                st.bar_chart(successful_rows.set_index("image")["objects"])
        if all_stats["class_counts"]:
            class_df = pd.DataFrame(
                [{"class": name, "detections": count}
                 for name, count in all_stats["class_counts"].most_common()]
            ).set_index("class")
            st.subheader("Detected class distribution")
            st.bar_chart(class_df)
        st.dataframe(df, use_container_width=True, hide_index=True)
        cols = st.columns(3)
        for i, (name, image) in enumerate(samples):
            cols[i % 3].image(image, caption=name, use_container_width=True)
        st.download_button(
            "Download dataset analysis CSV", df.to_csv(index=False).encode(),
            "roadsense_bdd100k_analysis.csv", "text/csv"
        )

    # Streamlit reruns when evaluation is clicked; re-display stored analysis.
    if not run_dataset and st.session_state.get("roadsense_analysis_display"):
        saved = st.session_state["roadsense_analysis_display"]
        saved_df, saved_stats = saved["df"], saved["stats"]
        saved_rows = saved["successful_rows"]
        st.subheader("Dataset summary")
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Images successfully processed", saved["successful_images"])
        sm2.metric("Total detections", saved_stats["total_objects"])
        sm3.metric("Average confidence", f'{saved_stats["avg_confidence"] * 100:.1f}%')
        sm4.metric(f'Confidence ≥ {saved["high_conf_threshold"]:.2f}', saved_stats["high_confidence_count"])
        st.caption("These are prediction statistics, not correctness scores.")
        if not saved_rows.empty:
            st.metric("Mean detected objects / image", f'{saved_rows["objects"].mean():.2f}')
            st.bar_chart(saved_rows.set_index("image")["objects"])
        if saved["class_df"] is not None:
            st.subheader("Detected class distribution")
            st.bar_chart(saved["class_df"])
        st.dataframe(saved_df, use_container_width=True, hide_index=True)
        saved_cols = st.columns(3)
        for j, (sample_name, sample_image) in enumerate(saved["samples"]):
            saved_cols[j % 3].image(sample_image, caption=sample_name, use_container_width=True)
        st.download_button(
            "Download dataset analysis CSV", saved_df.to_csv(index=False).encode(),
            "roadsense_bdd100k_analysis.csv", "text/csv", key="download_saved_dataset_csv"
        )
    st.divider()
    st.subheader("Ground-truth evaluation for the SAME analyzed images")
    st.write(
        "This evaluates the exact successful image files from your most recent BDD100K dataset analysis, "
        "using their matching ground-truth annotations. Run dataset batch analysis first."
    )
    labels_default = str(Path.home() / "Downloads" / "bdd100k_labels.zip")
    labels_zip = st.text_input(
        "BDD100K labels ZIP", value=labels_default, key="bdd_eval_labels_zip"
    )
    image_list_path = Path(__file__).parent / "roadsense_last_analyzed_images.txt"
    analyzed_paths = st.session_state.get("roadsense_analyzed_image_paths", [])
    # Recover the exact image list from disk after a Streamlit/server restart.
    if not analyzed_paths and image_list_path.is_file():
        recovered = [
            line.strip() for line in image_list_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if recovered:
            analyzed_paths = recovered
            st.session_state["roadsense_analyzed_image_paths"] = recovered
            st.session_state["roadsense_analyzed_image_count"] = len(recovered)
    analyzed_count = len(analyzed_paths)
    if analyzed_count:
        st.info(f"Last analysis: {analyzed_count:,} successfully processed images. Evaluation will use these same files.")
    else:
        st.warning("No successful dataset analysis is stored yet. Run 'Run dataset batch analysis' first.")
    eval_output = Path(__file__).parent / "roadsense_bdd100k_same_images_metrics.csv"
    evaluator_path = Path(__file__).parent / "evaluate_bdd100k.py"
    if st.button("Calculate Precision, Recall and mAP on SAME images", type="primary", key="run_bdd_eval_same"):
        st.session_state["bdd_eval_stdout"] = ""
        st.session_state["bdd_eval_stderr"] = ""
        st.session_state["bdd_eval_returncode"] = None
        if not analyzed_paths:
            st.error("Run dataset batch analysis first so the exact image list is saved.")
        elif not evaluator_path.exists():
            st.error(f"Evaluator file not found: {evaluator_path}. Put evaluate_bdd100k.py beside app.py.")
        elif not Path(labels_zip).expanduser().is_file():
            st.error(f"Labels ZIP not found: {labels_zip}")
        else:
            image_list_path.write_text("\n".join(analyzed_paths) + "\n", encoding="utf-8")
            command = [
                sys.executable, str(evaluator_path),
                "--images", str(Path(dataset_path).expanduser()),
                "--labels", str(Path(labels_zip).expanduser()),
                "--image-list", str(image_list_path),
                "--report-conf", str(conf),
                "--output", str(eval_output),
            ]
            with st.spinner(
                f"Evaluating the same {analyzed_count:,} images. Keep the dashboard open while it runs."
            ):
                try:
                    completed = subprocess.run(
                        command, cwd=str(Path(__file__).parent), capture_output=True,
                        text=True, encoding="utf-8", errors="replace",
                    )
                    st.session_state["bdd_eval_stdout"] = completed.stdout
                    st.session_state["bdd_eval_stderr"] = completed.stderr
                    st.session_state["bdd_eval_returncode"] = completed.returncode
                    st.session_state["bdd_eval_images_requested"] = analyzed_count
                    if completed.returncode != 0:
                        st.error("Evaluation failed. Check the log below.")
                    else:
                        st.success("Evaluation completed on the exact same analyzed image files.")
                except Exception as exc:
                    st.error(f"Could not launch evaluator: {exc}")

    if st.session_state.get("bdd_eval_stdout"):
        with st.expander("Evaluation log", expanded=False):
            st.text(st.session_state["bdd_eval_stdout"])
            if st.session_state.get("bdd_eval_stderr"):
                st.text(st.session_state["bdd_eval_stderr"])
        if st.session_state.get("bdd_eval_returncode") == 0 and eval_output.exists():
            eval_df = pd.read_csv(eval_output)
            gt_df = eval_df[eval_df["ground_truth"] > 0].copy()
            tp_total = int(eval_df["TP"].sum())
            fp_total = int(eval_df["FP"].sum())
            fn_total = int(eval_df["FN"].sum())
            micro_precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
            micro_recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
            map50 = float(gt_df["AP50"].mean()) if not gt_df.empty else 0.0
            st.caption(
                f"Same images evaluated: {st.session_state.get('bdd_eval_images_requested', 'unknown'):,} · "
                f"Confidence cutoff for precision/recall: {conf:.2f} · IoU threshold: 0.50"
            )
            e1, e2, e3 = st.columns(3)
            e1.metric("Micro precision", f"{micro_precision * 100:.2f}%")
            e2.metric("Micro recall", f"{micro_recall * 100:.2f}%")
            e3.metric("mAP@0.50", f"{map50 * 100:.2f}%")
            st.caption(
                "Metrics compare mapped pretrained COCO classes with BDD100K boxes. "
                "This is a project-level evaluation, not official BDD100K benchmark scoring."
            )
            st.subheader("Per-class evaluation")
            st.dataframe(
                eval_df[["class", "ground_truth", "predictions_at_conf", "TP", "FP", "FN",
                         "precision_at_conf", "recall_at_conf", "AP50"]],
                use_container_width=True, hide_index=True,
            )
            st.download_button(
                "Download ground-truth metrics CSV",
                eval_df.to_csv(index=False).encode("utf-8"),
                "roadsense_bdd100k_metrics.csv", "text/csv",
                key="download_bdd_gt_metrics",
            )

    st.stop()

file = st.file_uploader(
    "Upload road scene",
    type=["jpg", "jpeg", "png", "webp"] if mode == "Image" else ["mp4", "mov", "avi", "mkv"]
)

if file:
    try:
        pipe = get_pipeline()
    except Exception as e:
        st.error("Model setup failed. Check internet for first-time model downloads and verify requirements.")
        st.exception(e)
        st.stop()

    cfg = Config(
        confidence=conf, alpha=alpha, canny_low=low, canny_high=high,
        semantic=semantic, high_confidence_threshold=high_conf_threshold
    )

    if mode == "Image":
        rgb = np.array(Image.open(file).convert("RGB"))
        with st.spinner("Running road-scene models..."):
            start_time = time.time()
            result = pipe.process(rgb, cfg)
            elapsed = time.time() - start_time
        a, b, c, d = st.columns(4)
        a.metric("Detected objects", len(result["objects"]))
        b.metric("Object classes", len(set(obj["class"] for obj in result["objects"])))
        c.metric("Road pixel share", f'{result["road_share"]:.1f}%' if result["road_share"] is not None else "N/A")
        d.metric("Processing time", f"{elapsed:.2f}s")
        show_confidence_metrics(result["objects"], high_conf_threshold)

        t1, t2, t3, t4 = st.tabs(["Detection + masks", "Semantic scene", "Edges", "Object data"])
        with t1:
            x, y = st.columns(2)
            x.image(rgb, caption="Original", use_container_width=True)
            y.image(result["detected"], caption="YOLO detections and instance masks", use_container_width=True)
        with t2:
            if result["semantic"] is not None:
                st.image(result["semantic"], caption="SegFormer Cityscapes semantic overlay", use_container_width=True)
            else:
                st.info("Semantic parsing disabled.")
        with t3:
            x, y = st.columns(2)
            x.image(result["edges"], caption="Canny edge map", use_container_width=True)
            y.image(result["edge_overlay"], caption="Edges on scene", use_container_width=True)
        with t4:
            if result["objects"]:
                object_df = pd.DataFrame(result["objects"])
                st.dataframe(object_df, use_container_width=True, hide_index=True)
                st.bar_chart(object_df["class"].value_counts())
            else:
                st.info("No objects above the selected confidence.")

        buffer = io.BytesIO()
        Image.fromarray(result["detected"]).save(buffer, format="PNG")
        st.download_button("Download detection result", buffer.getvalue(), "roadsense_result.png", "image/png")
        st.caption("Academic prototype only; not a safety-critical driving system.")

    else:
        temp_path = None
        cap = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix or ".mp4") as temp_file:
                temp_file.write(file.getbuffer())
                temp_path = temp_file.name
            cap = cv2.VideoCapture(temp_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = total_frames / fps if fps else 0
            st.write(f"Duration: {duration:.1f}s · {total_frames} frames · {fps:.1f} FPS")

            sample_step = st.slider("Sample every N frames", 1, 30, 8)
            sample_limit = st.slider("Maximum sampled frames", 5, 100, 25, 5)
            if st.button("Analyze video samples", type="primary"):
                rows, thumbnails, all_objects = [], [], []
                frame_index = 0
                done = 0
                progress = st.progress(0)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                while done < sample_limit:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_index % sample_step == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        result = pipe.process(rgb, cfg)
                        objects = result["objects"]
                        all_objects.extend(objects)
                        stats = confidence_summary(objects, high_conf_threshold)
                        rows.append({
                            "frame": frame_index,
                            "time_sec": round(frame_index / fps, 2),
                            "objects": stats["total_objects"],
                            "avg_confidence_pct": round(stats["avg_confidence"] * 100, 2),
                            "high_confidence_detections": stats["high_confidence_count"],
                            "classes": ", ".join(stats["class_counts"].keys()),
                        })
                        if len(thumbnails) < 6:
                            thumbnails.append(result["detected"])
                        done += 1
                        progress.progress(min(done / sample_limit, 1.0))
                    frame_index += 1

                if rows:
                    video_df = pd.DataFrame(rows)
                    stats = confidence_summary(all_objects, high_conf_threshold)
                    v1, v2, v3, v4 = st.columns(4)
                    v1.metric("Frames analyzed", len(video_df))
                    v2.metric("Total detections", stats["total_objects"])
                    v3.metric("Average confidence", f'{stats["avg_confidence"] * 100:.1f}%')
                    v4.metric(f'Confidence ≥ {high_conf_threshold:.2f}', stats["high_confidence_count"])
                    st.caption("Confidence is not accuracy; correctness requires labelled ground truth.")
                    st.line_chart(video_df.set_index("time_sec")["objects"])
                    st.dataframe(video_df, use_container_width=True, hide_index=True)
                    if stats["class_counts"]:
                        class_df = pd.DataFrame(
                            [{"class": name, "detections": count}
                             for name, count in stats["class_counts"].most_common()]
                        ).set_index("class")
                        st.subheader("Detected class distribution")
                        st.bar_chart(class_df)
                    cols = st.columns(3)
                    for i, image in enumerate(thumbnails):
                        cols[i % 3].image(image, use_container_width=True)
                    st.download_button(
                        "Download CSV", video_df.to_csv(index=False).encode(),
                        "roadsense_video.csv", "text/csv"
                    )
        finally:
            if cap is not None:
                cap.release()
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
else:
    st.info("Upload a road image or video to start.")
    st.write("Pipeline: YOLO instance segmentation → SegFormer semantic road-scene parsing → OpenCV Canny edges → dashboard metrics.")
