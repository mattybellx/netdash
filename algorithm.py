# algorithm.py: Implements pollen detection using YOLO and Circle Hough Transform.
import os
import cv2
import numpy as np
import logging
import pickle
import shutil
from pathlib import Path
from ultralytics import YOLO
import yaml
from PIL import Image
import torch
import sys
from io import StringIO
from datetime import datetime

# Configure logging to capture all messages.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()
log_stream = StringIO()
stream_handler = logging.StreamHandler(log_stream)
logger.addHandler(stream_handler)

# Define base directories for dataset and visualizations.
BASE_DIR = Path(__file__).parent
YOLO_DATASET_DIR = BASE_DIR / "yolo_dataset"
VISUALIZATION_DIR = BASE_DIR / "visualizations"
VISUALIZATION_DIR.mkdir(exist_ok=True)

def apply_hough_circles(image_path, log_callback=None):
    """Apply Circle Hough Transform to detect pollen grains."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        if log_callback:
            log_callback(f"Failed to load image {image_path}")
        return [], 0
    img = cv2.medianBlur(img, 5)
    circles = cv2.HoughCircles(
        img,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=20,
        param1=50,
        param2=30,
        minRadius=5,
        maxRadius=50
    )
    if circles is not None:
        circles = np.uint16(np.around(circles))
        if log_callback:
            log_callback(f"Detected {len(circles[0])} circles in {image_path}")
        return circles[0], len(circles[0])
    else:
        if log_callback:
            log_callback(f"No circles detected in {image_path}")
        return [], 0

def setup_dataset(folder_path, dataset_name, log_callback=None):
    """Set up the YOLO dataset with user-defined train/val splits."""
    if log_callback:
        log_callback("Starting dataset setup")

    folder_path = Path(folder_path)
    images_dir = folder_path
    labels_dir = YOLO_DATASET_DIR / "labels" / dataset_name
    train_dir = YOLO_DATASET_DIR / "images" / f"train_{dataset_name}"
    val_dir = YOLO_DATASET_DIR / "images" / f"val_{dataset_name}"

    labels_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    image_files = [f for f in images_dir.glob("*.png") if f.is_file()]
    if len(image_files) < 4:
        logging.error(f"Expected at least 4 images, found {len(image_files)} in {images_dir}")
        if log_callback:
            log_callback(f"Expected at least 4 images, found {len(image_files)} in {images_dir}")
        return None

    annotations_file = BASE_DIR / f"{dataset_name}_annotations.pkl"
    user_annotations = {}
    if annotations_file.exists():
        with open(annotations_file, 'rb') as f:
            user_annotations = pickle.load(f)
    else:
        logging.error(f"No annotations file found for {dataset_name}")
        if log_callback:
            log_callback(f"No annotations file found for {dataset_name}")
        return None

    train_files = []
    val_files = []
    annotated_train = 0
    annotated_val = 0
    train_pollen = 0
    train_no_pollen = 0
    val_pollen = 0
    val_no_pollen = 0

    for img_file in image_files:
        img_path = str(img_file)
        if img_path in user_annotations:
            split = user_annotations[img_path].get('split', 'train')
            labels = user_annotations[img_path].get('yolo_labels', [])
            has_pollen = any(label.startswith('0') for label in labels)
            has_no_pollen = any(label.startswith('1') for label in labels)
            if split == 'train':
                train_files.append(img_file)
                if labels:
                    annotated_train += 1
                    if has_pollen:
                        train_pollen += 1
                    if has_no_pollen:
                        train_no_pollen += 1
            else:
                val_files.append(img_file)
                if labels:
                    annotated_val += 1
                    if has_pollen:
                        val_pollen += 1
                    if has_no_pollen:
                        val_no_pollen += 1
        else:
            train_files.append(img_file)

    if annotated_train < 2 or annotated_val < 2:
        msg = f"Insufficient annotations: {annotated_train} train, {annotated_val} val. Need at least 2 each."
        logging.error(msg)
        if log_callback:
            log_callback(msg)
        return None
    if train_pollen < 2 or train_no_pollen < 2 or val_pollen < 2 or val_no_pollen < 2:
        msg = f"Insufficient class annotations: Train (pollen: {train_pollen}, no_pollen: {train_no_pollen}), Val (pollen: {val_pollen}, no_pollen: {val_no_pollen}). Need at least 2 each."
        logging.error(msg)
        if log_callback:
            log_callback(msg)
        return None

    for img_file in train_files + val_files:
        dest_dir = train_dir if img_file in train_files else val_dir
        try:
            shutil.copy(img_file, dest_dir)
        except Exception as e:
            logging.warning(f"Failed to copy {img_file}: {e}")
            if log_callback:
                log_callback(f"Failed to copy {img_file}: {str(e)}")
            continue
        label_file = labels_dir / f"{img_file.stem}.txt"
        img_path = str(img_file)
        if img_path in user_annotations and user_annotations[img_path].get('yolo_labels'):
            labels = user_annotations[img_path]['yolo_labels']
            valid_labels = []
            for label in labels:
                try:
                    parts = label.split()
                    if len(parts) != 5 or int(parts[0]) not in [0, 1]:
                        logging.warning(f"Invalid label format in {img_file}: {label}")
                        continue
                    valid_labels.append(label)
                except Exception as e:
                    logging.warning(f"Invalid label in {img_file}: {label}, error: {e}")
                    continue
            with open(label_file, 'w') as f:
                f.write('\n'.join(valid_labels))
        else:
            circles, cht_count = apply_hough_circles(img_file, log_callback)
            if cht_count > 0:
                img = cv2.imread(str(img_file))
                img_height, img_width = img.shape[:2]
                labels = []
                for circle in circles:
                    x, y, r = circle
                    x_center = x / img_width
                    y_center = y / img_height
                    width = (2 * r) / img_width
                    height = (2 * r) / img_height
                    labels.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                with open(label_file, 'w') as f:
                    f.write('\n'.join(labels))
            else:
                with open(label_file, 'w') as f:
                    f.write('')

    yaml_data = {
        'train': str(train_dir),
        'val': str(val_dir),
        'nc': 2,
        'names': ['pollen', 'no_pollen']
    }
    yaml_file = YOLO_DATASET_DIR / f"{dataset_name}.yaml"
    with open(yaml_file, 'w') as f:
        yaml.dump(yaml_data, f)

    logging.info(f"Copied {len(train_files)} train and {len(val_files)} val images for {dataset_name}")
    logging.info(f"Annotated: {annotated_train} train (pollen: {train_pollen}, no_pollen: {train_no_pollen}), {annotated_val} val (pollen: {val_pollen}, no_pollen: {val_no_pollen})")
    if log_callback:
        log_callback(f"Copied {len(train_files)} train and {len(val_files)} val images for {dataset_name}")
        log_callback(f"Annotated: {annotated_train} train (pollen: {train_pollen}, no_pollen: {train_no_pollen}), {annotated_val} val (pollen: {val_pollen}, no_pollen: {val_no_pollen})")
    return yaml_file

def load_model(dataset_name):
    """Load or initialize a YOLO model for the dataset."""
    model_path = BASE_DIR / f"{dataset_name}_model.pt"
    if model_path.exists():
        logging.info(f"Loading existing model for {dataset_name}")
        model = YOLO(model_path)
    else:
        logging.info(f"Initializing new YOLOv8 large model for {dataset_name}")
        model = YOLO('yolov8l.pt')
    return model

def detect_pollen(image_paths, dataset_name, epochs=5, log_callback=None, progress_callback=None):
    """Detect pollen in images using YOLO and user annotations."""
    if log_callback:
        log_callback("Starting image processing")

    yaml_file = setup_dataset(image_paths[0].parent, dataset_name, log_callback)
    if not yaml_file:
        if log_callback:
            log_callback("Dataset setup failed. Ensure 2 train and 2 val images are annotated with both pollen and no_pollen.")
        return [], []

    model = load_model(dataset_name)
    annotations_file = BASE_DIR / f"{dataset_name}_annotations.pkl"
    user_annotations = {}
    if annotations_file.exists():
        with open(annotations_file, 'rb') as f:
            user_annotations = pickle.load(f)

    if log_callback and epochs > 0:
        log_callback(f"Starting training for {epochs} epochs...")

    old_stdout = sys.stdout
    sys.stdout = log_stream
    try:
        if epochs > 0:
            lr0 = 0.001 if len(image_paths) < 100 else 0.0005
            batch = 16 if len(image_paths) >= 100 else 8
            results = model.train(
                data=str(yaml_file),
                epochs=epochs,
                imgsz=192,
                lr0=lr0,
                batch=batch,
                verbose=True,
                cos_lr=True,
                iou=0.9,
                hsv_h=0.03,
                hsv_s=0.8,
                hsv_v=0.5,
                degrees=15.0,
                translate=0.2,
                scale=0.7,
                shear=5.0,
                flipud=0.5,
                fliplr=0.5,
                mosaic=0.5
            )

            log_stream.seek(0)
            training_logs = log_stream.read()
            if training_logs and log_callback:
                for line in training_logs.splitlines():
                    if line.strip():
                        log_callback(line.strip())
            log_stream.truncate(0)
            log_stream.seek(0)

    except Exception as e:
        if log_callback:
            log_callback(f"Training failed: {str(e)}")
        raise
    finally:
        sys.stdout = old_stdout

    if log_callback and epochs > 0:
        log_callback("Model training completed")

    model.save(BASE_DIR / f"{dataset_name}_model.pt")

    accuracy_log_file = BASE_DIR / f"{dataset_name}_accuracy_log.pkl"
    prev_accuracy = 0
    accuracy_log = {}
    if accuracy_log_file.exists():
        with open(accuracy_log_file, 'rb') as f:
            accuracy_log = pickle.load(f)
            prev_accuracy = np.mean([entry['accuracy'] for entry in accuracy_log.get(dataset_name, [])])

    val_map50 = results.results_dict.get('metrics/mAP50(B)', 0) if epochs > 0 else 0.1
    conf_threshold = max(0.005, 0.1 - val_map50)

    results_list = []
    failed_images = []
    total_images = len(image_paths)
    for idx, img_path in enumerate(image_paths):
        img_path = str(img_path)
        try:
            sys.stdout = log_stream
            try:
                result = model.predict(img_path, imgsz=192, conf=conf_threshold)
                result = result[0]
            finally:
                sys.stdout = old_stdout

            log_stream.seek(0)
            inference_logs = log_stream.read()
            if inference_logs and log_callback:
                for line in inference_logs.splitlines():
                    if line.strip():
                        log_callback(line.strip())
            log_stream.truncate(0)
            log_stream.seek(0)

            yolo_count = len(result.boxes)
            yolo_class_ids = result.boxes.cls.cpu().numpy() if result.boxes else np.array([])
            pollen_count = np.sum(yolo_class_ids == 0)
            no_pollen_count = np.sum(yolo_class_ids == 1)

            circles, cht_count = apply_hough_circles(img_path, log_callback)
            annotations = user_annotations.get(img_path, {'yolo_labels': []})
            ground_truth_count = len(annotations['yolo_labels'])

            if yolo_count == 0 and cht_count > 0:
                logging.warning(f"YOLO detected 0, using CHT count {cht_count} for {img_path}")
                if log_callback:
                    log_callback(f"YOLO detected 0, using CHT count {cht_count} for {img_path}")
                pollen_count = cht_count
                boxes = []
                img = cv2.imread(img_path)
                img_height, img_width = img.shape[:2]
                for circle in circles:
                    x, y, r = circle
                    x_center = x / img_width
                    y_center = y / img_height
                    width = (2 * r) / img_width
                    height = (2 * r) / img_height
                    f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            else:
                boxes = []
                for box in result.boxes.xywhn:
                    x, y, w, h = box.tolist()
                    cls_id = int(result.boxes.cls[result.boxes.xywhn.tolist().index(box.tolist())])
                    boxes.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

            img = cv2.imread(img_path)
            img_height, img_width = img.shape[:2]
            for box in boxes:
                cls_id, x, y, w, h = map(float, box.split())
                x1 = int((x - w/2) * img_width)
                y1 = int((y - h/2) * img_height)
                x2 = int((x + w/2) * img_width)
                y2 = int((y + h/2) * img_height)
                color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            if circles is not None:
                for x, y, r in circles:
                    cv2.circle(img, (x, y), r, (255, 0, 0), 2)
            vis_path = VISUALIZATION_DIR / f"{Path(img_path).stem}_detected.png"
            cv2.imwrite(str(vis_path), img)

            if img_path in user_annotations and user_annotations[img_path].get('yolo_labels'):
                label_file = YOLO_DATASET_DIR / "labels" / dataset_name / f"{Path(img_path).stem}.txt"
                with open(label_file, 'w') as f:
                    f.write('\n'.join(boxes))

            precision = results.results_dict.get('metrics/precision(B)', 0) if epochs > 0 else 0
            recall = results.results_dict.get('metrics/recall(B)', 0) if epochs > 0 else 0
            accuracy = results.results_dict.get('metrics/mAP50(B)', 0) * 100 if epochs > 0 else 50.0
            if accuracy < 85:
                logging.warning(f"Accuracy below target (85%): {accuracy:.2f}% for {img_path}")
                if log_callback:
                    log_callback(f"Accuracy below target (85%): {accuracy:.2f}% for {img_path}")
            metrics = {
                'file': img_path,
                'pollen_count': pollen_count,
                'no_pollen_count': no_pollen_count,
                'accuracy': accuracy,
                'accuracy_improvement': accuracy - prev_accuracy,
                'precision': precision * 100,
                'recall': recall * 100,
                'mAP50': accuracy
            }
            results_list.append({
                'image_path': str(vis_path),
                'metrics': metrics,
                'original_path': img_path
            })

            logging.info(f"Detected {pollen_count} pollen, {no_pollen_count} no_pollen in {img_path}")
            if log_callback:
                log_callback(f"Detected {pollen_count} pollen, {no_pollen_count} no_pollen in {img_path}")
            if progress_callback:
                progress_callback((idx + 1) / total_images * 100)
        except Exception as e:
            logging.error(f"Failed to process {img_path}: {e}")
            if log_callback:
                log_callback(f"Failed to process {img_path}: {e}")
            failed_images.append(img_path)

    accuracy_log[dataset_name] = [{
        'pollen_count': r['metrics']['pollen_count'],
        'accuracy': r['metrics']['accuracy'],
        'precision': r['metrics']['precision'],
        'recall': r['metrics']['recall'],
        'mAP50': r['metrics']['mAP50'],
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    } for r in results_list]
    with open(accuracy_log_file, 'wb') as f:
        pickle.dump(accuracy_log, f)

    if log_callback:
        log_callback(f"Image processing completed: {len(results_list)} images processed")
    torch.cuda.empty_cache()
    return results_list, failed_images

def detect_single_image(image_path, dataset_name, log_callback=None):
    """Detect pollen in a single uploaded image."""
    model = load_model(dataset_name)
    image_path = Path(image_path)
    try:
        img = Image.open(image_path).convert('RGB')
        img.save(image_path)  # Ensure image is in RGB format
    except Exception as e:
        if log_callback:
            log_callback(f"Failed to process single image {image_path}: {str(e)}")
        return None
    results, failed = detect_pollen([image_path], dataset_name, epochs=0, log_callback=log_callback)
    if results:
        return results[0]
    return None

def recent_predictions():
    """Placeholder function for recent predictions."""
    logging.warning("Placeholder function for recent predictions.")
    return [
        {"image_path": "placeholder.png", "pollen_count": 5, "timestamp": "2025-04-27 10:00:00"},
        {"image_path": "placeholder2.png", "pollen_count": 3, "timestamp": "2025-04-27 10:05:00"}
    ]