# home.py: Displays the homepage with a logo and welcome message.

import tkinter as tk
from tkinter import Frame, Label
from PIL import Image, ImageTk
import os

class HomePage:
    # Initialize the Home page with parent container and menu callback.
    def __init__(self, parent, toggle_menu_callback, image_results):
        self.parent = parent
        self.toggle_menu_callback = toggle_menu_callback
        self.image_results = image_results

        # Main frame with dark gray background.
        self.frame = Frame(parent, bg="#14171A")
        self.frame.pack(fill=tk.BOTH, expand=True)

        # Welcome message positioned above the logo.
        Label(self.frame, text="NETDASH", font=("Inter", 36, "bold"),
              fg="#FFB300", bg="#14171A").pack(pady=(50, 20))

        # Load and display the logo.
        logo_path = os.path.join(os.path.abspath("."), "assets/icon.png")
        try:
            logo_image = Image.open(logo_path).resize((625, 450), Image.Resampling.LANCZOS)
            self.logo_photo = ImageTk.PhotoImage(logo_image)
            logo_label = Label(self.frame, image=self.logo_photo, bg="#14171A")
            logo_label.pack(expand=True)
        except Exception as e:
            print(f"Error loading logo: {e}")

    # Clean up the page when switching.
    def destroy(self):
        self.frame.destroy()