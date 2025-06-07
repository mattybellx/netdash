# About.py: Displays information about the HoneyNet Dashboard project.
import tkinter as tk
from tkinter import Frame, Label
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

class AboutPage:
    # Initialize the About page with a parent container and menu toggle callback.
    def __init__(self, parent, toggle_menu_callback):
        logging.info("Initializing AboutPage")
        self.parent = parent
        self.toggle_menu_callback = toggle_menu_callback
        # Main frame with dark gray background, no padding.
        self.about_frame = Frame(self.parent, bg="#333333")
        self.about_frame.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)
        # Title label with orange accent.
        Label(self.about_frame, text="About HoneyNet Dashboard", font=("Inter", 24, "bold"),
              fg="#FFB300", bg="#333333").pack(pady=(0, 10))
        # Content frame for sections.
        content_frame = Frame(self.about_frame, bg="#333333")
        content_frame.pack(fill=tk.BOTH, padx=20, pady=10)
        # Application overview section.
        Label(content_frame, text="Application Overview", font=("Inter", 18, "bold"),
              fg="#FFB300", bg="#333333").pack(anchor="w", pady=(10, 5))
        overview_text = (
            "The HoneyNet Dashboard is an AI-powered GUI application for analyzing pollen grains in images. "
            "Users can annotate pollen grains, assign images to training or validation sets, and process images "
            "using a combination of traditional and deep learning techniques to detect and count pollen grains."
        )
        Label(content_frame, text=overview_text, font=("Inter", 12), fg="#FFFFFF", bg="#333333",
              wraplength=600, justify="left").pack(anchor="w", pady=(0, 10))
        # Annotation process section.
        Label(content_frame, text="Annotation Process", font=("Inter", 18, "bold"),
              fg="#FFB300", bg="#333333").pack(anchor="w", pady=(10, 5))
        annotation_text = (
            "Users select a dataset folder containing PNG images and annotate pollen grains by drawing polygons. "
            "Each image is assigned to either the 'train' or 'validation' set using a dropdown menu and confirmed. "
            "Annotations are saved in YOLO format, and splits are stored for model training."
        )
        Label(content_frame, text=annotation_text, font=("Inter", 12), fg="#FFFFFF", bg="#333333",
              wraplength=600, justify="left").pack(anchor="w", pady=(0, 10))
        # Detection pipeline section.
        Label(content_frame, text="Detection Pipeline", font=("Inter", 18, "bold"),
              fg="#FFB300", bg="#333333").pack(anchor="w", pady=(10, 5))
        detection_text = (
            "The detection process combines traditional and AI methods:\n"
            "1. Preprocessing: Resizes images to 224x224, applies CLAHE for contrast, Gaussian blur for noise reduction, "
            "and extracts the green channel.\n"
            "2. Hough Circle Transform: Detects circular pollen grains with parameters (minRadius=5, maxRadius=15).\n"
            "3. YOLOv8: Detects pollen grains using a fine-tuned model.\n"
            "4. Merging: Combines Hough and YOLO results, prioritizing circles and validating uncertain detections via ROI analysis."
        )
        Label(content_frame, text=detection_text, font=("Inter", 12), fg="#FFFFFF", bg="#333333",
              wraplength=600, justify="left").pack(anchor="w", pady=(0, 10))
        # Model training section.
        Label(content_frame, text="Model Training", font=("Inter", 18, "bold"),
              fg="#FFB300", bg="#333333").pack(anchor="w", pady=(10, 5))
        training_text = (
            "The YOLOv8 model is fine-tuned on a custom pollen dataset:\n"
            "- Starts with yolov8n.pt, trains for 3 epochs with batch size 64.\n"
            "- Uses data augmentation (rotation, scaling).\n"
            "- Validates with a 0.1 confidence threshold.\n"
            "- Saves the model and caches results for efficiency."
        )
        Label(content_frame, text=training_text, font=("Inter", 12), fg="#FFFFFF", bg="#333333",
              wraplength=600, justify="left").pack(anchor="w", pady=(0, 10))
        # Python libraries section.
        Label(content_frame, text="Python Libraries Used", font=("Inter", 18, "bold"),
              fg="#FFB300", bg="#333333").pack(anchor="w", pady=(10, 5))
        libraries_text = (
            "The application leverages:\n"
            "- tkinter: GUI framework for windows and controls.\n"
            "- Pillow (PIL): Image processing and display.\n"
            "- OpenCV (cv2): Hough Circle detection and preprocessing.\n"
            "- numpy: Numerical operations.\n"
            "- torch & ultralytics: YOLOv8 model training and inference.\n"
            "- pandas: Data storage and metrics.\n"
            "- matplotlib & seaborn: Visualizations.\n"
            "- pathlib: File path handling.\n"
            "- logging: Debugging and monitoring.\n"
            "- pickle: Annotation caching.\n"
            "- yaml: YOLO dataset configuration.\n"
            "- shutil: File operations."
        )
        Label(content_frame, text=libraries_text, font=("Inter", 12), fg="#FFFFFF", bg="#333333",
              wraplength=600, justify="left").pack(anchor="w", pady=(0, 10))
        logging.info("AboutPage initialization complete")

    # Clean up the page when switching.
    def destroy(self):
        self.about_frame.destroy()