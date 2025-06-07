# AI.py: Handles image annotation and pollen detection using YOLO and CHT.
import tkinter as tk
from tkinter import Frame, Label, Button, filedialog, messagebox, ttk, Text, Scrollbar
from PIL import Image, ImageTk
import os
import logging
from algorithm import detect_pollen, detect_single_image
from dataset_manager import dataset_manager
from pathlib import Path
import pickle
import sys
import numpy as np

# Configure logging for debugging.
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Get the base directory
BASE_DIR = Path(__file__).parent

# Get the correct path for resources
def resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

class AIPage:
    def __init__(self, parent, toggle_menu_callback, image_results, set_image_results_callback):
        logging.info("Initializing AIPage")
        self.parent = parent
        self.toggle_menu_callback = toggle_menu_callback
        self.image_results = image_results
        self.set_image_results_callback = set_image_results_callback
        self.frame = Frame(parent, bg="#333333")
        self.frame.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        # Status label for user guidance
        self.status_label = Label(self.frame, text="Step 1: Select a dataset folder with PNG images (more images improve results).",
                                  font=("Inter", 14, "bold"), fg="#FFB300", bg="#333333")
        self.status_label.pack(pady=(10, 5))

        # Control frame
        self.control_frame = Frame(self.frame, bg="#333333")
        self.control_frame.pack(fill=tk.X, padx=20, pady=0)

        self.select_btn = Button(self.control_frame, text="Select Dataset", font=("Inter", 12, "bold"),
                                 bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                 command=self.select_data_folders)
        self.select_btn.pack(side=tk.LEFT, padx=10, pady=10)
        self.select_btn.bind("<Enter>", lambda e: self.select_btn.config(bg="#FFC107"))
        self.select_btn.bind("<Leave>", lambda e: self.select_btn.config(bg="#FFB300"))

        self.upload_btn = Button(self.control_frame, text="Upload Single Image", font=("Inter", 12, "bold"),
                                 bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                 command=self.upload_single_image, state=tk.DISABLED)
        self.upload_btn.pack(side=tk.LEFT, padx=10, pady=10)
        self.upload_btn.bind("<Enter>", lambda e: self.upload_btn.config(bg="#FFC107"))
        self.upload_btn.bind("<Leave>", lambda e: self.upload_btn.config(bg="#FFB300"))

        self.process_btn = Button(self.control_frame, text="Process Images", font=("Inter", 12, "bold"),
                                  bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                  command=self.process_images, state=tk.DISABLED)
        self.process_btn.pack(side=tk.LEFT, padx=10, pady=10)
        self.process_btn.bind("<Enter>", lambda e: self.process_btn.config(bg="#FFC107"))
        self.process_btn.bind("<Leave>", lambda e: self.process_btn.config(bg="#FFB300"))

        self.detect_btn = Button(self.control_frame, text="Detect Pollen", font=("Inter", 12, "bold"),
                                 bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                 command=self.detect_pollen, state=tk.DISABLED)
        self.detect_btn.pack(side=tk.LEFT, padx=10, pady=10)
        self.detect_btn.bind("<Enter>", lambda e: self.detect_btn.config(bg="#FFC107"))
        self.detect_btn.bind("<Leave>", lambda e: self.detect_btn.config(bg="#FFB300"))

        self.retrain_btn = Button(self.control_frame, text="Retrain Model", font=("Inter", 12, "bold"),
                                  bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                  command=self.retrain_model, state=tk.DISABLED)
        self.retrain_btn.pack(side=tk.LEFT, padx=10, pady=10)
        self.retrain_btn.bind("<Enter>", lambda e: self.retrain_btn.config(bg="#FFC107"))
        self.retrain_btn.bind("<Leave>", lambda e: self.retrain_btn.config(bg="#FFB300"))

        # Content frame
        self.content_frame = Frame(self.frame, bg="#333333")
        self.content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Left panel
        self.left_panel = Frame(self.content_frame, bg="#333333")
        self.left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.instruction_label = Label(self.left_panel, text="Draw one pollen region (circle) and one background region (rectangle).",
                                       font=("Inter", 12), fg="#FFB300", bg="#333333")
        self.instruction_label.pack(pady=(0, 5))

        # Checklist for drawn shapes
        self.checklist_frame = Frame(self.left_panel, bg="#333333")
        self.checklist_frame.pack(pady=5)
        self.checklist_label = Label(self.checklist_frame, text="Drawn: Pollen: 0, Background: 0",
                                     font=("Inter", 12), fg="#FFFFFF", bg="#333333")
        self.checklist_label.pack()

        self.canvas_frame = Frame(self.left_panel, bg="#FF8C00", bd=1, relief="solid")
        self.canvas_frame.pack(pady=5)
        self.canvas = tk.Canvas(self.canvas_frame, width=600, height=600,
                                bg="#FF8C00", highlightthickness=0)
        self.canvas.pack(pady=10)
        self.canvas.bind("<Button-1>", self.start_shape)
        self.canvas.bind("<B1-Motion>", self.draw_shape)
        self.canvas.bind("<ButtonRelease-1>", self.end_shape)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-4>", self.zoom)
        self.canvas.bind("<Button-5>", self.zoom)

        self.controls_frame = Frame(self.left_panel, bg="#333333")
        self.controls_frame.pack(fill=tk.X, pady=5)

        # Class selection
        self.class_frame = Frame(self.controls_frame, bg="#333333")
        self.class_frame.pack(side=tk.LEFT)
        Label(self.class_frame, text="Annotate as:", font=("Inter", 12),
              fg="#FFB300", bg="#333333").pack(side=tk.LEFT, padx=(0, 5))
        self.class_var = tk.StringVar(value="pollen")
        self.class_dropdown = ttk.Combobox(self.class_frame, textvariable=self.class_var, values=["pollen", "no_pollen"],
                                           state="readonly", width=10, font=("Inter", 12))
        self.class_dropdown.pack(side=tk.LEFT)
        self.class_dropdown.bind("<<ComboboxSelected>>", self.on_class_change)

        # Split selection
        self.split_frame = Frame(self.controls_frame, bg="#333333")
        self.split_frame.pack(side=tk.RIGHT)
        Label(self.split_frame, text="Assign to:", font=("Inter", 12),
              fg="#FFB300", bg="#333333").pack(side=tk.LEFT, padx=(0, 5))
        self.split_var = tk.StringVar(value="train")
        self.split_dropdown = ttk.Combobox(self.split_frame, textvariable=self.split_var, values=["train", "val"],
                                           state="readonly", width=10, font=("Inter", 12))
        self.split_dropdown.pack(side=tk.LEFT)
        self.split_dropdown.bind("<<ComboboxSelected>>", self.on_split_change)

        self.annotation_buttons = Frame(self.controls_frame, bg="#333333")
        self.back_button = Button(self.annotation_buttons, text="Back", font=("Inter", 12, "bold"),
                                  bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                  command=self.previous_image)
        self.back_button.pack(side=tk.LEFT, padx=10)
        self.back_button.bind("<Enter>", lambda e: self.back_button.config(bg="#FFC107"))
        self.back_button.bind("<Leave>", lambda e: self.back_button.config(bg="#FFB300"))
        self.undo_button = Button(self.annotation_buttons, text="Undo", font=("Inter", 12, "bold"),
                                  bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                  command=self.undo)
        self.undo_button.pack(side=tk.LEFT, padx=10)
        self.undo_button.bind("<Enter>", lambda e: self.undo_button.config(bg="#FFC107"))
        self.undo_button.bind("<Leave>", lambda e: self.undo_button.config(bg="#FFB300"))
        self.confirm_button = Button(self.annotation_buttons, text="Confirm", font=("Inter", 12, "bold"),
                                     bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                     command=self.confirm)
        self.confirm_button.pack(side=tk.LEFT, padx=10)
        self.confirm_button.bind("<Enter>", lambda e: self.confirm_button.config(bg="#FFC107"))
        self.confirm_button.bind("<Leave>", lambda e: self.confirm_button.config(bg="#FFB300"))
        self.next_button = Button(self.annotation_buttons, text="Next", font=("Inter", 12, "bold"),
                                  bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                  command=self.next_image)
        self.next_button.pack(side=tk.LEFT, padx=10)
        self.next_button.bind("<Enter>", lambda e: self.next_button.config(bg="#FFC107"))
        self.next_button.bind("<Leave>", lambda e: self.next_button.config(bg="#FFB300"))
        self.annotation_buttons.pack(side=tk.LEFT, padx=(0, 50))

        self.processed_buttons = Frame(self.controls_frame, bg="#333333")
        self.processed_back_button = Button(self.processed_buttons, text="Back", font=("Inter", 12, "bold"),
                                            bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                            command=self.show_previous_result)
        self.processed_back_button.pack(side=tk.LEFT, padx=10)
        self.processed_back_button.bind("<Enter>", lambda e: self.processed_back_button.config(bg="#FFC107"))
        self.processed_back_button.bind("<Leave>", lambda e: self.processed_back_button.config(bg="#FFB300"))
        self.processed_forward_button = Button(self.processed_buttons, text="Next", font=("Inter", 12, "bold"),
                                               bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                                               command=self.show_next_result)
        self.processed_forward_button.pack(side=tk.LEFT, padx=10)
        self.processed_forward_button.bind("<Enter>", lambda e: self.processed_forward_button.config(bg="#FFC107"))
        self.processed_forward_button.bind("<Leave>", lambda e: self.processed_forward_button.config(bg="#FFB300"))
        Button(self.processed_buttons, text="Redraw Annotations", font=("Inter", 12, "bold"),
               bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
               command=self.switch_to_annotation_mode).pack(side=tk.LEFT, padx=10)

        # Right panel
        self.right_panel = Frame(self.content_frame, bg="#333333", width=300)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        self.right_panel.pack_propagate(False)

        self.metrics_frame = Frame(self.right_panel, bg="#FF8C00", bd=1, relief="solid")
        self.metrics_frame.pack(fill=tk.X, padx=5, pady=(0, 10))
        Label(self.metrics_frame, text="Metrics", font=("Inter", 14, "bold"),
              fg="#FFB300", bg="#FF8C00").pack(anchor="w", padx=10, pady=5)
        self.metrics_label = Label(self.metrics_frame, font=("Inter", 12),
                                   fg="#FFFFFF", bg="#FF8C00", justify=tk.LEFT)
        self.metrics_label.pack(anchor="w", padx=10, pady=5)

        self.log_frame = Frame(self.right_panel, bg="#FF8C00", bd=1, relief="solid")
        self.log_frame.pack(fill=tk.BOTH, expand=True, padx=5)
        Label(self.log_frame, text="Logs", font=("Inter", 14, "bold"),
              fg="#FFB300", bg="#FF8C00").pack(anchor="w", padx=10, pady=5)
        self.log_text = Text(self.log_frame, height=10, bg="#333333", fg="#FFFFFF",
                             font=("Inter", 10), wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.log_scrollbar = Scrollbar(self.log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=self.log_scrollbar.set)

        # Initialize state variables
        self.data_folders = []
        self.current_result_index = 0
        self.image_paths = []
        self.train_images = []
        self.val_images = []
        self.current_image_index = 0
        self.user_annotations = {}
        self.shapes = []
        self.current_points = []
        self.drawing = False
        self.zoom_level = 1.0
        self.original_image = None
        self.canvas_width = 600
        self.canvas_height = 600
        self.is_processed_mode = False
        self.dataset_name = None
        self.train_annotated = 0
        self.val_annotated = 0
        self.annotation_phase = None  # 'train', 'val', or None
        logging.info("AIPage initialization complete")

    def update_checklist(self):
        """Update the checklist showing the number of drawn pollen and background shapes."""
        pollen_count = len([s for s in self.shapes if s[2] == 0])
        no_pollen_count = len([s for s in self.shapes if s[2] == 1])
        self.checklist_label.config(text=f"Drawn: Pollen: {pollen_count}, Background: {no_pollen_count}")
        # Highlight dropdown if a class is missing
        if pollen_count == 0:
            self.class_dropdown.config(foreground="red")
            self.class_var.set("pollen")
        elif no_pollen_count == 0:
            self.class_dropdown.config(foreground="red")
            self.class_var.set("no_pollen")
        else:
            self.class_dropdown.config(foreground="black")

    def on_class_change(self, event):
        """Handle changes in the class dropdown and provide feedback."""
        logging.info(f"Class changed to {self.class_var.get()}")
        self.update_checklist()
        self.update_log(f"Selected class: {self.class_var.get()}")

    def select_data_folders(self):
        """Select a folder containing PNG images to process."""
        logging.info("Selecting dataset folder")
        folder_path = filedialog.askdirectory(title="Select Dataset Folder")
        if not folder_path:
            logging.info("No folder selected")
            return
        folder = Path(folder_path)
        image_files = list(folder.glob("*.png"))
        valid_images = []
        invalid_count = 0
        invalid_reasons = []
        for img_path in image_files:
            try:
                img = Image.open(img_path)
                mode = img.mode
                size = img.size
                # Convert non-RGB modes
                if mode in ['L', 'LA', 'P', '1', 'RGBA', 'CMYK']:
                    img = img.convert('RGB')
                elif mode != 'RGB':
                    raise ValueError(f"Unsupported image mode: {mode}")
                img.verify()  # Check for corruption
                img.close()
                # Reopen and check pixel data integrity
                img = Image.open(img_path)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Access pixel data to ensure 3 channels
                pixel_data = np.array(img)
                if pixel_data.shape[-1] != 3:
                    raise ValueError(f"Pixel data has {pixel_data.shape[-1]} channels, expected 3")
                img.close()
                valid_images.append(img_path)
                logging.info(f"Valid image {img_path.name}: mode={mode}, size={size}")
            except Exception as e:
                logging.warning(f"Invalid image {img_path}: mode={mode}, error={str(e)}")
                invalid_reasons.append(f"{img_path.name} (mode={mode}): {str(e)}")
                invalid_count += 1
        if not valid_images:
            messagebox.showerror("Error", "No valid PNG images found in the folder. All images failed validation.")
            logging.error(f"No valid images in dataset. Invalid reasons: {invalid_reasons}")
            self.update_log(f"No valid images. Errors: {'; '.join(invalid_reasons[:5])}")
            return
        if len(valid_images) < 4:
            messagebox.showerror("Error", f"At least 4 valid PNG images are required (2 for training, 2 for validation). Found {len(valid_images)} valid images.")
            logging.error(f"Only {len(valid_images)} valid images, need at least 4")
            self.update_log(f"Only {len(valid_images)} valid images. Invalid reasons: {'; '.join(invalid_reasons[:5])}")
            return
        if invalid_count > 0:
            messagebox.showwarning("Warning", f"{invalid_count} invalid images skipped. {len(valid_images)} valid images loaded. More images improve training results.")
            logging.info(f"Skipped {invalid_count} invalid images, loaded {len(valid_images)} valid images")
            self.update_log(f"Skipped {invalid_count} invalid images: {'; '.join(invalid_reasons[:5])}")
        self.data_folders = [folder_path]
        dataset_manager.set_folders(self.data_folders)
        self.dataset_name = folder.name
        self.image_paths = valid_images
        self.current_image_index = 0
        self.is_processed_mode = False
        self.train_annotated = 0
        self.val_annotated = 0
        annotations_file = BASE_DIR / f"{self.dataset_name}_annotations.pkl"
        if annotations_file.exists():
            with open(annotations_file, 'rb') as f:
                self.user_annotations = pickle.load(f)
        else:
            self.user_annotations = {}
        self.train_images = []
        self.val_images = []
        # Ensure at least 2 validation images
        val_count = 0
        for img_path in self.image_paths:
            img_path_str = str(img_path)
            split = self.user_annotations.get(img_path_str, {}).get("split", "train")
            if split == "val" and val_count < 2:
                self.val_images.append(img_path)
                val_count += 1
            elif val_count < 2 and not self.user_annotations.get(img_path_str):
                self.val_images.append(img_path)
                self.user_annotations[img_path_str] = {"split": "val"}
                val_count += 1
            else:
                self.train_images.append(img_path)
                self.user_annotations[img_path_str] = self.user_annotations.get(img_path_str, {"split": "train"})
        if len(self.val_images) < 2:
            while len(self.val_images) < 2 and self.train_images:
                img_path = self.train_images.pop(0)
                self.val_images.append(img_path)
                self.user_annotations[str(img_path)] = {"split": "val"}
        if len(self.val_images) < 2 or len(self.train_images) < 2:
            messagebox.showerror("Error", "Could not assign at least 2 training and 2 validation images.")
            logging.error(f"Insufficient images: {len(self.train_images)} train, {len(self.val_images)} val")
            self.image_paths = []
            self.train_images = []
            self.val_images = []
            return
        logging.info(f"Loaded {len(self.train_images)} train and {len(self.val_images)} val images.")
        self.update_log(f"Loaded {len(self.train_images)} train and {len(self.val_images)} val images.")
        try:
            with open(annotations_file, 'wb') as f:
                pickle.dump(self.user_annotations, f)
        except Exception as e:
            logging.error(f"Failed to save annotations: {str(e)}")
            self.update_log(f"Failed to save annotations: {str(e)}")
        self.process_btn.config(state=tk.NORMAL)
        self.status_label.config(text="Step 2: Click 'Process Images' to start annotating.")
        messagebox.showinfo("Next Step", "Click 'Process Images' to annotate pollen and background regions in training and validation images.")
        self.switch_to_annotation_mode()

    def process_images(self):
        """Start the annotation process for two train and two val images."""
        logging.info("Starting image processing for annotation")
        if not self.data_folders or not self.image_paths:
            messagebox.showerror("Error", "Please select a dataset folder with valid images.")
            logging.error("No dataset or images loaded")
            return
        if len(self.image_paths) < 4 or len(self.train_images) < 2 or len(self.val_images) < 2:
            messagebox.showerror("Error", "At least 4 images are required (2 for training, 2 for validation).")
            logging.error(f"Insufficient images: {len(self.image_paths)} total, {len(self.train_images)} train, {len(self.val_images)} val")
            return
        self.annotation_phase = 'train'
        self.train_annotated = 0
        self.val_annotated = 0
        self.current_image_index = 0
        self.status_label.config(text="Step 3: Annotate two training images with one pollen region (circle) and one background region (rectangle).")
        self.instruction_label.config(text="1. Select 'pollen' and draw a circle around a pollen grain.\n2. Select 'no_pollen' and draw a rectangle around a background area.\n3. Click 'Confirm' to save.")
        self.split_var.set("train")
        self.split_dropdown.config(state="disabled")
        self.process_btn.config(state=tk.DISABLED)
        self.detect_btn.config(state=tk.DISABLED)
        self.back_button.config(state=tk.NORMAL)
        self.next_button.config(state=tk.NORMAL)
        self.confirm_button.config(state=tk.NORMAL)
        self.load_image()

    def detect_pollen(self):
        """Run the pollen detection algorithm."""
        logging.info("Initiating pollen detection")
        if self.train_annotated < 2 or self.val_annotated < 2:
            messagebox.showerror("Error", "You must annotate two training and two validation images with both pollen and background regions.")
            logging.error(f"Insufficient annotations: {self.train_annotated} train, {self.val_annotated} val")
            return
        # Verify that label files exist
        train_label_dir = Path(f"M:/NETDASH6/yolo_dataset/labels/train_{self.dataset_name}")
        val_label_dir = Path(f"M:/NETDASH6/yolo_dataset/labels/val_{self.dataset_name}")
        train_labels = list(train_label_dir.glob("*.txt"))
        val_labels = list(val_label_dir.glob("*.txt"))
        if len(train_labels) < 2 or len(val_labels) < 2:
            messagebox.showerror("Error", f"Insufficient label files found. Expected at least 2 train and 2 val labels, found {len(train_labels)} train and {len(val_labels)} val.")
            logging.error(f"Insufficient labels: {len(train_labels)} train, {len(val_labels)} val")
            self.update_log(f"Error: Found only {len(train_labels)} train and {len(val_labels)} val label files.")
            return
        try:
            self.update_log("Starting pollen detection...")
            self.status_label.config(text="Step 5: Detecting pollen in all images...")
            results, failed_images = detect_pollen(self.image_paths, self.dataset_name, log_callback=self.update_log)
            if not results:
                self.update_log("No results returned from detection.")
                messagebox.showwarning("Warning", "Detection completed, but no results were generated.")
                logging.warning("No detection results generated")
                return
            self.set_image_results_callback(results)
            self.image_results = results
            self.current_result_index = 0
            self.update_log(f"Processed {len(results)} images successfully.")
            if failed_images:
                self.update_log(f"Failed to process {len(failed_images)} images: {', '.join(failed_images)}")
            self.switch_to_processed_mode()
            self.status_label.config(text="Step 6: View results or retrain the model.")
            messagebox.showinfo("Detection Complete", "Detection complete. View results using 'Back'/'Next' buttons or retrain the model.")
        except Exception as e:
            self.update_log(f"Error during detection: {str(e)}")
            messagebox.showerror("Error", f"Failed to detect pollen: {str(e)}")
            logging.error(f"Detection error: {str(e)}")

    def retrain_model(self):
        """Retrain the model with the current dataset."""
        logging.info("Initiating model retraining")
        if not self.data_folders or not self.image_paths:
            messagebox.showerror("Error", "Please select a dataset folder with valid images.")
            logging.error("No dataset or images for retraining")
            return
        # Verify label files
        train_label_dir = Path(f"M:/NETDASH6/yolo_dataset/labels/train_{self.dataset_name}")
        val_label_dir = Path(f"M:/NETDASH6/yolo_dataset/labels/val_{self.dataset_name}")
        train_labels = list(train_label_dir.glob("*.txt"))
        val_labels = list(val_label_dir.glob("*.txt"))
        if len(train_labels) < 2 or len(val_labels) < 2:
            messagebox.showerror("Error", f"Insufficient label files found. Expected at least 2 train and 2 val labels, found {len(train_labels)} train and {len(val_labels)} val.")
            logging.error(f"Insufficient labels: {len(train_labels)} train, {len(val_labels)} val")
            self.update_log(f"Error: Found only {len(train_labels)} train and {len(val_labels)} val label files.")
            return
        try:
            self.update_log("Starting model retraining...")
            self.status_label.config(text="Retraining model...")
            results, failed_images = detect_pollen(self.image_paths, self.dataset_name, epochs=5, log_callback=self.update_log)
            if not results:
                messagebox.showwarning("Warning", "No results generated.")
                logging.warning("No results from retraining")
                return
            self.set_image_results_callback(results)
            self.image_results = results
            self.current_result_index = 0
            self.update_log(f"Retrained model with {len(results)} images.")
            if failed_images:
                self.update_log(f"Failed to process {len(failed_images)} images.")
            self.switch_to_processed_mode()
            self.status_label.config(text="Step 6: View retrained results or retrain again.")
            messagebox.showinfo("Retrain Complete", "Retraining complete. View results or retrain again.")
        except Exception as e:
            self.update_log(f"Error during retraining: {str(e)}")
            messagebox.showerror("Error", f"Failed to retrain model: {str(e)}")
            logging.error(f"Retraining error: {str(e)}")

    def upload_single_image(self):
        """Upload and process a single image."""
        logging.info("Uploading single image")
        if not self.dataset_name:
            messagebox.showerror("Error", "Please select a dataset and complete detection first.")
            logging.error("No dataset for single image upload")
            return
        file_path = filedialog.askopenfilename(filetypes=[("PNG files", "*.png")])
        if not file_path:
            logging.info("No file selected for upload")
            return
        self.update_log(f"Processing single image: {file_path}")
        try:
            img = Image.open(file_path)
            mode = img.mode
            if mode in ['L', 'LA', 'P', '1', 'RGBA', 'CMYK']:
                img = img.convert('RGB')
            elif mode != 'RGB':
                raise ValueError(f"Unsupported image mode: {mode}")
            # Verify pixel data
            pixel_data = np.array(img)
            if pixel_data.shape[-1] != 3:
                raise ValueError(f"Pixel data has {pixel_data.shape[-1]} channels, expected 3")
            img.save(file_path)  # Save as RGB
            img.close()
            result = detect_single_image(file_path, self.dataset_name, log_callback=self.update_log)
            if result:
                self.image_results = [result]
                self.current_result_index = 0
                self.switch_to_processed_mode()
                self.status_label.config(text="Viewing single image result.")
                messagebox.showinfo("Single Image", "Single image processed. View the result.")
            else:
                messagebox.showerror("Error", "Failed to process the image.")
                logging.error("Failed to process single image")
        except Exception as e:
            self.update_log(f"Error processing single image: {str(e)}")
            messagebox.showerror("Error", f"Failed to process image: {str(e)}")
            logging.error(f"Single image processing error: {str(e)}")

    def on_split_change(self, event):
        """Handle changes in the train/val split dropdown."""
        logging.info("Split dropdown changed")
        if not self.image_paths or self.current_image_index >= len(self.image_paths):
            logging.warning("No images or invalid index for split change")
            return
        current_split = self.split_var.get()
        img_path = str(self.image_paths[self.current_image_index])
        if img_path not in self.user_annotations:
            self.user_annotations[img_path] = {"split": current_split}
        else:
            self.user_annotations[img_path]["split"] = current_split
        self.update_train_val_lists()
        logging.info(f"Changed split for {img_path} to {current_split}. Train: {len(self.train_images)}, Val: {len(self.val_images)}")
        annotations_file = BASE_DIR / f"{self.dataset_name}_annotations.pkl"
        with open(annotations_file, 'wb') as f:
            pickle.dump(self.user_annotations, f)

    def update_train_val_lists(self):
        """Update train and val image lists based on user_annotations."""
        logging.info("Updating train/val image lists")
        self.train_images = []
        self.val_images = []
        for img_path in self.image_paths:
            img_path_str = str(img_path)
            split = self.user_annotations.get(img_path_str, {}).get("split", "train")
            if split == "train":
                self.train_images.append(img_path)
            else:
                self.val_images.append(img_path)

    def switch_to_annotation_mode(self):
        """Switch to annotation mode for drawing on images."""
        logging.info("Switching to annotation mode")
        self.is_processed_mode = False
        self.instruction_label.config(text="1. Select 'pollen' and draw a circle around a pollen grain.\n2. Select 'no_pollen' and draw a rectangle around a background area.\n3. Click 'Confirm' to save.")
        self.annotation_buttons.pack(side=tk.LEFT, padx=(0, 50))
        self.processed_buttons.pack_forget()
        self.canvas.bind("<Button-1>", self.start_shape)
        self.canvas.bind("<B1-Motion>", self.draw_shape)
        self.canvas.bind("<ButtonRelease-1>", self.end_shape)
        if self.image_results and self.current_result_index < len(self.image_results):
            result = self.image_results[self.current_result_index]
            original_path = result['original_path']
            if Path(original_path) in self.image_paths:
                self.current_image_index = self.image_paths.index(Path(original_path))
        self.load_image()

    def switch_to_processed_mode(self):
        """Switch to processed mode to view detection results."""
        logging.info("Switching to processed mode")
        self.is_processed_mode = True
        self.instruction_label.config(text="View detected pollen grains.")
        self.annotation_buttons.pack_forget()
        self.processed_buttons.pack(side=tk.LEFT, padx=(0, 50))
        self.canvas.unbind("<Button-1>")
        self.canvas.unbind("<B1-Motion>")
        self.canvas.unbind("<ButtonRelease-1>")
        self.display_result()

    def load_image(self):
        """Load the current image."""
        logging.info(f"Loading image at index {self.current_image_index}")
        if not self.image_paths:
            self.canvas.delete("all")
            self.metrics_label.config(text="No valid images loaded.")
            self.back_button.config(state=tk.DISABLED)
            self.next_button.config(state=tk.DISABLED)
            self.confirm_button.config(state=tk.DISABLED)
            logging.warning("No images available to load")
            messagebox.showerror("Error", "No valid images available. Please select a dataset with valid PNG images.")
            return
        if self.current_image_index >= len(self.image_paths):
            self.current_image_index = len(self.image_paths) - 1
            messagebox.showinfo("Info", "Reached the last image.")
            logging.info("Reached last image")
            self.next_button.config(state=tk.DISABLED)
        elif self.current_image_index < 0:
            self.current_image_index = 0
            messagebox.showinfo("Info", "This is the first image.")
            logging.info("Reached first image")
            self.back_button.config(state=tk.DISABLED)
        else:
            self.back_button.config(state=tk.NORMAL if self.current_image_index > 0 else tk.DISABLED)
            self.next_button.config(state=tk.NORMAL if self.current_image_index < len(self.image_paths) - 1 else tk.DISABLED)
        img_path = self.image_paths[self.current_image_index]
        try_count = 0
        max_tries = 10  # Limit retries to avoid excessive looping
        while try_count < max_tries:
            try:
                img = Image.open(img_path)
                mode = img.mode
                if mode in ['L', 'LA', 'P', '1', 'RGBA', 'CMYK']:
                    img = img.convert('RGB')
                elif mode != 'RGB':
                    raise ValueError(f"Unsupported image mode: {mode}")
                img.verify()  # Check for corruption
                img.close()
                img = Image.open(img_path)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Verify pixel data
                pixel_data = np.array(img)
                if pixel_data.shape[-1] != 3:
                    raise ValueError(f"Pixel data has {pixel_data.shape[-1]} channels, expected 3")
                self.original_image = img
                self.zoom_level = 1.0
                self.update_image()
                self.shapes = self.user_annotations.get(str(img_path), {}).get("shapes", [])
                self.current_points = []
                self.canvas.delete("shape")
                for shape_type, points, class_id in self.shapes:
                    scaled_points = [(px * self.zoom_level, py * self.zoom_level) for px, py in points]
                    color = "#FF8C00" if class_id == 0 else "#FF0000"  # Orange for pollen, red for no_pollen
                    if shape_type == "polygon":
                        self.canvas.create_polygon(scaled_points, outline=color, fill="", width=2, tags="shape")
                split = self.user_annotations.get(str(img_path), {}).get("split", "train")
                self.split_var.set(split)
                self.update_checklist()
                logging.info(f"Loaded image {img_path} with split {split}, mode={mode}")
                return
            except Exception as e:
                logging.error(f"Failed to load image {img_path}: mode={mode}, error={e}")
                self.update_log(f"Failed to load image {img_path.name}: {str(e)}")
                messagebox.showwarning("Warning", f"Skipping invalid image {img_path.name}: {str(e)}")
                self.image_paths.pop(self.current_image_index)
                try_count += 1
                if not self.image_paths:
                    messagebox.showerror("Error", "No valid images remain after skipping invalid ones.")
                    self.canvas.delete("all")
                    self.metrics_label.config(text="No valid images loaded.")
                    self.back_button.config(state=tk.DISABLED)
                    self.next_button.config(state=tk.DISABLED)
                    self.confirm_button.config(state=tk.DISABLED)
                    self.train_images = []
                    self.val_images = []
                    return
                if self.current_image_index >= len(self.image_paths):
                    self.current_image_index = len(self.image_paths) - 1
                img_path = self.image_paths[self.current_image_index]
                self.update_train_val_lists()
        # If max_tries reached, try loading the next image
        if self.image_paths:
            self.current_image_index = min(self.current_image_index + 1, len(self.image_paths) - 1)
            self.load_image()
        else:
            messagebox.showerror("Error", "Too many invalid images. Unable to load a valid image.")
            self.image_paths = []
            self.train_images = []
            self.val_images = []
            self.canvas.delete("all")
            self.metrics_label.config(text="No valid images loaded.")
            self.back_button.config(state=tk.DISABLED)
            self.next_button.config(state=tk.DISABLED)
            self.confirm_button.config(state=tk.DISABLED)

    def update_image(self):
        """Update the displayed image with current zoom level."""
        if not self.original_image:
            logging.warning("No original image to update")
            return
        img_width, img_height = self.original_image.size
        scale = self.zoom_level * min(self.canvas_width / img_width, self.canvas_height / img_height)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        resized_image = self.original_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized_image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        for shape_type, points, class_id in self.shapes:
            scaled_points = [(x * scale, y * scale) for x, y in points]
            color = "#FF8C00" if class_id == 0 else "#FF0000"
            if shape_type == "polygon":
                self.canvas.create_polygon(scaled_points, outline=color, fill="", width=2, tags="shape")
        self.update_checklist()

    def zoom(self, event):
        """Handle zooming in and out on the canvas."""
        logging.info(f"Zooming with delta {event.delta}")
        if event.delta > 0 or event.num == 4:
            self.zoom_level *= 1.1  # Zoom in
        elif event.delta < 0 or event.num == 5:
            self.zoom_level /= 1.1  # Zoom out
        self.zoom_level = max(0.5, min(self.zoom_level, 3.0))
        if self.is_processed_mode:
            self.display_result()
        else:
            self.update_image()

    def start_shape(self, event):
        """Start drawing a shape on the canvas."""
        if self.is_processed_mode:
            logging.info("Cannot draw in processed mode")
            return
        self.drawing = True
        img_width, img_height = self.original_image.size
        scale = self.zoom_level * min(self.canvas_width / img_width, self.canvas_height / img_height)
        x = (event.x / scale)
        y = (event.y / scale)
        self.current_points.append((x, y))
        logging.info(f"Started drawing shape at ({x}, {y})")

    def draw_shape(self, event):
        """Draw a shape while the mouse is dragged."""
        if self.is_processed_mode or not self.drawing:
            logging.info("Drawing skipped: processed mode or not drawing")
            return
        img_width, img_height = self.original_image.size
        scale = self.zoom_level * min(self.canvas_width / img_width, self.canvas_height / img_height)
        x = (event.x / scale)
        y = (event.y / scale)
        self.current_points.append((x, y))
        self.canvas.delete("temp_shape")
        if len(self.current_points) >= 2:
            scaled_points = [(px * scale, py * scale) for px, py in self.current_points]
            color = "#FF8C00" if self.class_var.get() == "pollen" else "#FF0000"
            self.canvas.create_line(scaled_points, fill=color, width=2, tags="temp_shape")
        logging.info(f"Drawing shape to ({x}, {y})")

    def end_shape(self, event):
        """Finish drawing a shape on the canvas."""
        if self.is_processed_mode or not self.drawing:
            logging.info("End shape skipped: processed mode or not drawing")
            return
        self.drawing = False
        if len(self.current_points) >= 3:
            class_id = 0 if self.class_var.get() == "pollen" else 1
            self.shapes.append(("polygon", self.current_points, class_id))
            self.canvas.delete("temp_shape")
            img_width, img_height = self.original_image.size
            scale = self.zoom_level * min(self.canvas_width / img_width, self.canvas_height / img_height)
            scaled_points = [(px * scale, py * scale) for px, py in self.current_points]
            color = "#FF8C00" if class_id == 0 else "#FF0000"
            self.canvas.create_polygon(scaled_points, outline=color, fill="", width=2, tags="shape")
            logging.info(f"Finished drawing shape with class_id {class_id}")
            self.update_checklist()
        self.current_points = []

    def undo(self):
        """Undo the last drawn shape."""
        if self.is_processed_mode:
            logging.info("Undo skipped: in processed mode")
            return
        if self.shapes:
            self.shapes.pop()
            self.canvas.delete("shape")
            for shape_type, points, class_id in self.shapes:
                img_width, img_height = self.original_image.size
                scale = self.zoom_level * min(self.canvas_width / img_width, self.canvas_height / img_height)
                scaled_points = [(px * scale, py * scale) for px, py in points]
                color = "#FF8C00" if class_id == 0 else "#FF0000"
                if shape_type == "polygon":
                    self.canvas.create_polygon(scaled_points, outline=color, fill="", width=2, tags="shape")
            logging.info("Undid last shape")
            self.update_checklist()

    def confirm(self):
        """Confirm annotations and save them to both .pkl and YOLO .txt files."""
        logging.info("Confirming annotations")
        if self.is_processed_mode:
            logging.info("Confirm skipped: in processed mode")
            return
        if self.annotation_phase in ['train', 'val']:
            pollen_shapes = [s for s in self.shapes if s[2] == 0]
            no_pollen_shapes = [s for s in self.shapes if s[2] == 1]
            if not pollen_shapes or not no_pollen_shapes:
                error_msg = ""
                if not pollen_shapes:
                    error_msg += "No pollen region drawn. Select 'pollen' and draw a circle around a pollen grain."
                if not no_pollen_shapes:
                    error_msg += " No background region drawn. Select 'no_pollen' and draw a rectangle around a background area."
                messagebox.showwarning("Warning", error_msg.strip())
                logging.warning(f"Insufficient annotations: Pollen: {len(pollen_shapes)}, No_pollen: {len(no_pollen_shapes)}")
                return

        img_path = str(self.image_paths[self.current_image_index])
        yolo_labels = []
        img_width, img_height = self.original_image.size
        for shape_type, points, class_id in self.shapes:
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            x_center = (x_min + x_max) / 2 / img_width
            y_center = (y_min + y_max) / 2 / img_height
            width = (x_max - x_min) / img_width
            height = (y_max - y_min) / img_height
            yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        current_split = self.split_var.get()
        self.user_annotations[img_path] = {
            "shapes": self.shapes,
            "yolo_labels": yolo_labels,
            "img_shape": (img_width, img_height),
            "split": current_split
        }

        # Save to .pkl file
        annotations_file = BASE_DIR / f"{self.dataset_name}_annotations.pkl"
        try:
            with open(annotations_file, 'wb') as f:
                pickle.dump(self.user_annotations, f)
            logging.info(f"Saved annotations to {annotations_file}")
        except Exception as e:
            logging.error(f"Failed to save annotations to {annotations_file}: {str(e)}")
            messagebox.showerror("Error", f"Failed to save annotations: {str(e)}")
            return

        # Save to YOLO .txt file
        label_dir = Path(f"M:/NETDASH6/yolo_dataset/labels/{current_split}_{self.dataset_name}")
        label_dir.mkdir(parents=True, exist_ok=True)
        label_file = label_dir / f"{Path(img_path).stem}.txt"
        try:
            with open(label_file, 'w') as f:
                for label in yolo_labels:
                    f.write(label + '\n')
            logging.info(f"Saved YOLO labels to {label_file}")
            self.update_log(f"Saved labels for {Path(img_path).name}")
        except Exception as e:
            logging.error(f"Failed to save YOLO labels to {label_file}: {str(e)}")
            messagebox.showerror("Error", f"Failed to save YOLO labels: {str(e)}")
            return

        if self.annotation_phase == 'train':
            self.train_annotated += 1
            logging.info(f"Confirmed training annotation {self.train_annotated}/2 for {img_path}")
            if self.train_annotated < 2:
                self.next_image()
                messagebox.showinfo("Annotation", f"Training image {self.train_annotated}/2 annotated. Annotate one more training image with a pollen circle and background rectangle.")
            else:
                self.annotation_phase = 'val'
                self.current_image_index = len(self.train_images)
                self.split_var.set("val")
                self.status_label.config(text="Step 4: Annotate two validation images with one pollen region (circle) and one background region (rectangle).")
                self.load_image()
                messagebox.showinfo("Annotation", "Training annotations complete. Now annotate two validation images with a pollen circle and background rectangle.")
        elif self.annotation_phase == 'val':
            self.val_annotated += 1
            logging.info(f"Confirmed validation annotation {self.val_annotated}/2 for {img_path}")
            if self.val_annotated < 2:
                self.next_image()
                messagebox.showinfo("Annotation", f"Validation image {self.val_annotated}/2 annotated. Annotate one more validation image with a pollen circle and background rectangle.")
            else:
                self.annotation_phase = None
                self.status_label.config(text="Step 5: Click 'Detect Pollen' to analyze all images or annotate more images.")
                self.detect_btn.config(state=tk.NORMAL)
                self.split_dropdown.config(state="normal")
                messagebox.showinfo("Annotation Complete", "All required annotations complete. Click 'Detect Pollen' to analyze images or annotate more images with a pollen circle and background rectangle.")
        else:
            logging.info(f"Confirmed additional annotation for {img_path}")
            self.next_image()

    def previous_image(self):
        """Navigate to the previous image."""
        logging.info("Navigating to previous image")
        if self.image_paths:
            self.current_image_index -= 1
            if self.current_image_index < 0:
                self.current_image_index = 0
                messagebox.showinfo("Info", "This is the first image.")
                logging.info("Reached first image")
            self.load_image()
        else:
            logging.warning("No images to navigate")

    def next_image(self):
        """Navigate to the next image."""
        logging.info("Navigating to next image")
        if self.image_paths:
            self.current_image_index += 1
            if self.current_image_index >= len(self.image_paths):
                self.current_image_index = len(self.image_paths) - 1
                messagebox.showinfo("Info", "Reached the last image.")
                logging.info("Reached last image")
            self.load_image()
        else:
            logging.warning("No images to navigate")

    def update_log(self, log):
        """Update the log display with new messages."""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, log + "\n")
        self.log_text.config(state=tk.DISABLED)
        self.log_text.see(tk.END)
        self.frame.update_idletasks()

    def display_result(self):
        """Display the processed image and metrics."""
        logging.info(f"Displaying result at index {self.current_result_index}")
        if not self.image_results:
            self.canvas.delete("all")
            self.metrics_label.config(text="No processed images to display.")
            self.update_navigation_buttons()
            logging.warning("No results to display")
            return
        result = self.image_results[self.current_result_index]
        try:
            img = Image.open(result["image_path"])
            mode = img.mode
            if mode in ['L', 'LA', 'P', '1', 'RGBA', 'CMYK']:
                img = img.convert('RGB')
            elif mode != 'RGB':
                raise ValueError(f"Unsupported image mode: {mode}")
            # Verify pixel data
            pixel_data = np.array(img)
            if pixel_data.shape[-1] != 3:
                raise ValueError(f"Pixel data has {pixel_data.shape[-1]} channels, expected 3")
            pil_image = img
            metrics = result["metrics"]
            img_width, img_height = pil_image.size
            scale = self.zoom_level * min(self.canvas_width / img_width, self.canvas_height / img_height)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            resized_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(resized_image)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
            metrics_text = (
                f"File: {Path(metrics['file']).name}\n"
                f"Pollen Count: {metrics['pollen_count']:.0f}\n"
                f"No Pollen Count: {metrics.get('no_pollen_count', 0):.0f}\n"
                f"Accuracy: {metrics['accuracy']:.2f}%\n"
                f"Accuracy Improvement: {metrics['accuracy_improvement']:.2f}%\n"
                f"Precision: {metrics['precision']:.2f}%\n"
                f"Recall: {metrics['recall']:.2f}%\n"
                f"mAP50: {metrics['mAP50']:.2f}%"
            )
            self.metrics_label.config(text=metrics_text)
            self.update_navigation_buttons()
            logging.info("Result displayed successfully")
        except Exception as e:
            logging.error(f"Failed to display result: {str(e)}")
            self.update_log(f"Failed to display result: {str(e)}")
            messagebox.showerror("Error", f"Failed to display result: {str(e)}")

    def show_previous_result(self):
        """Show the previous processed result."""
        logging.info("Showing previous result")
        if self.current_result_index > 0:
            self.current_result_index -= 1
            self.display_result()

    def show_next_result(self):
        """Show the next processed result."""
        logging.info("Showing next result")
        if self.current_result_index < len(self.image_results) - 1:
            self.current_result_index += 1
            self.display_result()

    def update_navigation_buttons(self):
        """Update the state of navigation buttons."""
        logging.info("Updating navigation buttons")
        self.processed_back_button.config(state=tk.NORMAL if self.current_result_index > 0 else tk.DISABLED)
        self.processed_forward_button.config(
            state=tk.NORMAL if self.current_result_index < len(self.image_results) - 1 else tk.DISABLED)

    def destroy(self):
        """Clean up the page when switching."""
        logging.info("Destroying AIPage")
        self.frame.destroy()