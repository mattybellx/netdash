# graph_viewer.py: Displays statistical graphs for processed images.
import tkinter as tk
from tkinter import Frame, Label, Button
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from data import bar_chart, scatter_plot, histogram

class GraphViewer:
    def __init__(self, parent, toggle_menu_callback, image_results):
        self.parent = parent
        self.toggle_menu_callback = toggle_menu_callback
        self.image_results = image_results
        self.current_graph = 0  # 0: Bar, 1: Scatter, 2: Histogram
        self.canvas = None

        self.frame = Frame(parent, bg="#14171A")
        self.frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=20)

        Label(self.frame, text="Image Statistics", font=("Inter", 24, "bold"),
              fg="#FFB300", bg="#14171A").pack(pady=(0, 20))

        if not self.image_results:
            Label(self.frame, text="No images processed yet.", font=("Inter", 14),
                  fg="#FFB300", bg="#14171A").pack(expand=True)
            return

        self.next_btn = Button(self.frame, text="Next Graph", font=("Inter", 12, "bold"),
                               bg="#FFB300", fg="#FFFFFF", relief="flat", padx=10, pady=5,
                               command=self.cycle_graph)
        self.next_btn.pack(pady=10)
        self.next_btn.bind("<Enter>", lambda e: self.next_btn.config(bg="#FFC107"))
        self.next_btn.bind("<Leave>", lambda e: self.next_btn.config(bg="#FFB300"))

        self.graph_frame = Frame(self.frame, bg="#1C2526", bd=1, relief="solid")
        self.graph_frame.pack(fill=tk.BOTH, expand=True)

        plt.style.use('dark_background')
        plt.rcParams.update({
            'axes.facecolor': '#1C2526',
            'figure.facecolor': '#1C2526',
            'axes.edgecolor': '#FFFFFF',
            'axes.labelcolor': '#FFFFFF',
            'xtick.color': '#FFB300',
            'ytick.color': '#FFB300',
            'grid.color': '#333333',
            'font.family': 'Inter',
            'font.size': 10
        })

        self.draw_graph()

    def draw_graph(self):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()

        fig, ax = plt.subplots(figsize=(8, 4))
        if self.current_graph == 0:
            bar_chart(ax, self.image_results)
        elif self.current_graph == 1:
            scatter_plot(ax, self.image_results)
        else:
            histogram(ax, self.image_results)

        self.canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH, padx=10, pady=10)
        plt.close(fig)

    def cycle_graph(self):
        self.current_graph = (self.current_graph + 1) % 3
        self.draw_graph()

    def destroy(self):
        self.frame.destroy()