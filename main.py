# main.py: Main application for NETDASH, managing UI and page navigation.
import tkinter as tk
from tkinter import Label, Frame, Button, Canvas
from home import HomePage
from graph_viewer import GraphViewer
from AI import AIPage
from About import AboutPage
import os
import sys
from PIL import Image, ImageTk

# Get the correct path for resources when bundled with PyInstaller.
def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

class App(tk.Tk):
    # Initialize the main application window.
    def __init__(self):
        super().__init__()
        self.title("NETDASH")
        self.configure(bg="#333333")  # Dark gray background.
        self.image_results = []
        # Set fullscreen mode.
        self.attributes('-fullscreen', True)
        # Header frame with dark orange background.
        self.header = tk.Frame(self, bg="#FF8C00", height=60)
        self.header.pack(side=tk.TOP, fill=tk.X)
        self.header.pack_propagate(False)
        # Hamburger button with orange accent.
        self.hamburger_btn = tk.Button(self.header, text="☰", font=("Inter", 24, "bold"),
                                       bg="#FFB300", fg="#FFFFFF", relief="flat",
                                       command=self.toggle_menu)
        self.hamburger_btn.pack(side=tk.LEFT, padx=15, pady=10)
        self.hamburger_btn.bind("<Enter>", lambda e: self.hamburger_btn.config(bg="#FFC107"))
        self.hamburger_btn.bind("<Leave>", lambda e: self.hamburger_btn.config(bg="#FFB300"))
        # Header title with white text.
        tk.Label(self.header, text="NETDASH", font=("Inter", 24, "bold"),
                 fg="#FFFFFF", bg="#FF8C00").pack(side=tk.LEFT, padx=10)
        # Header logo.
        logo_path = resource_path("assets/icon.png")
        try:
            logo_image = Image.open(logo_path).resize((50, 50), Image.Resampling.LANCZOS)
            self.logo_photo = ImageTk.PhotoImage(logo_image)
            logo_label = tk.Label(self.header, image=self.logo_photo, bg="#FF8C00")
            logo_label.pack(side=tk.RIGHT, padx=15)
        except Exception as e:
            print(f"Error loading header logo: {e}")
        # Page container with dark gray background.
        self.container = tk.Frame(self, bg="#333333")
        self.container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        # Menu frame for horizontal hamburger menu with dark orange background.
        self.menu_frame = tk.Frame(self, bg="#FF8C00")
        self.menu_open = False
        self.menu_y = -60  # Start off-screen above the header.
        # Fade-in effect on app start.
        self.attributes('-alpha', 0.0)
        self.fade_in()
        self.current_page = None
        self.transition_canvas = None
        self.show_home_page()

    # Fade in the app window on startup.
    def fade_in(self, alpha=0.0):
        alpha += 0.05
        self.attributes('-alpha', alpha)
        if alpha < 1.0:
            self.after(30, lambda: self.fade_in(alpha))

    # Toggle the hamburger menu with slide animation.
    def toggle_menu(self):
        if self.menu_open:
            self.slide_menu_out()
            self.hamburger_btn.config(text="☰")
        else:
            self.menu_frame.place(x=0, y=self.menu_y, relwidth=1.0, height=60)
            self.create_menu_options()
            self.slide_menu_in()
            self.hamburger_btn.config(text="✕")
        self.menu_open = not self.menu_open

    # Slide the menu down from the top.
    def slide_menu_in(self):
        if self.menu_y < 60:
            self.menu_y += 5
            self.menu_frame.place(x=0, y=self.menu_y, relwidth=1.0, height=60)
            self.after(10, self.slide_menu_in)

    # Slide the menu up to hide.
    def slide_menu_out(self):
        if self.menu_y > -60:
            self.menu_y -= 5
            self.menu_frame.place(x=0, y=self.menu_y, relwidth=1.0, height=60)
            self.after(10, self.slide_menu_out)
        else:
            self.menu_frame.place_forget()

    # Create menu options as horizontal buttons.
    def create_menu_options(self):
        for widget in self.menu_frame.winfo_children():
            widget.destroy()
        menu_items = [
            ("Home", self.show_home_page),
            ("Graphs", self.open_graph_viewer),
            ("AI", self.open_ai_page),
            ("About", self.open_about_page),
            ("Close", self.close_app)
        ]
        for text, command in menu_items:
            btn = Button(self.menu_frame, text=text, font=("Inter", 14, "bold"),
                         fg="#FFFFFF", bg="#FF8C00", relief="flat", padx=20, pady=10,
                         command=lambda cmd=command: self.execute_menu_command(cmd))
            btn.pack(side=tk.LEFT, padx=10)
            btn.bind("<Enter>", lambda e, b=btn: b.config(fg="#FFC107", bg="#2A2E30"))
            btn.bind("<Leave>", lambda e, b=btn: b.config(fg="#FFFFFF", bg="#FF8C00"))

    # Execute a menu command and close the menu.
    def execute_menu_command(self, command):
        self.toggle_menu()
        command()

    # Close the application.
    def close_app(self):
        self.destroy()

    # Store image processing results.
    def set_image_results(self, results):
        self.image_results = results

    # Transition to a new page with a black background overlay.
    def transition_to_page(self, page_class, *args):
        # Create a black canvas to cover the screen during transition.
        if not self.transition_canvas:
            self.transition_canvas = Canvas(self.container, bg="#000000", highlightthickness=0)
            self.transition_canvas.pack(fill=tk.BOTH, expand=True)

        def fade_out(step=0):
            if step < 10:
                self.after(20, lambda: fade_out(step + 1))
            else:
                if self.current_page:
                    self.current_page.destroy()
                self.transition_canvas.delete("all")
                self.current_page = page_class(self.container, self.toggle_menu, *args)
                self.current_page.frame.pack(fill=tk.BOTH, expand=True)
                fade_in()

        def fade_in(step=0):
            if step < 10:
                self.after(20, lambda: fade_in(step + 1))
            else:
                self.transition_canvas.destroy()
                self.transition_canvas = None

        fade_out()

    # Show the home page with transition.
    def show_home_page(self):
        self.transition_to_page(HomePage, self.image_results)

    # Show the graph viewer page with transition.
    def open_graph_viewer(self):
        self.transition_to_page(GraphViewer, self.image_results)

    # Show the AI page with transition.
    def open_ai_page(self):
        self.transition_to_page(AIPage, self.image_results, self.set_image_results)

    # Show the about page with transition.
    def open_about_page(self):
        self.transition_to_page(AboutPage)

if __name__ == "__main__":
    app = App()
    app.mainloop()