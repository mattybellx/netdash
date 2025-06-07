# data.py: Manages data for statistical visualizations.
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Configure Seaborn for a dark theme.
sns.set_theme(style="darkgrid", rc={
    "figure.facecolor": "#1C2526",
    "axes.facecolor": "#1C2526",
    "text.color": "#FFFFFF",
    "axes.labelcolor": "#FFB300",
    "xtick.color": "#FFB300",
    "ytick.color": "#FFB300",
    "grid.color": "#333333"
})

# Initialize an empty DataFrame for statistics.
df = pd.DataFrame({
    "Image": [],
    "Pollen Count": [],
    "Density": [],
    "Confidence": [],
    "Accuracy": [],
    "Precision": [],
    "Recall": [],
    "mAP50": []
})

def update_df_with_recent(image_results):
    """Update the DataFrame with recent predictions."""
    global df
    if image_results:
        df = pd.DataFrame({
            "Image": [r["metrics"]["file"] for r in image_results],
            "Pollen Count": [r["metrics"]["pollen_count"] for r in image_results],
            "Density": [r["metrics"]["pollen_count"] / 100.0 for r in image_results],  # Example normalization
            "Confidence": [r["metrics"]["accuracy"] for r in image_results],
            "Accuracy": [r["metrics"]["accuracy"] for r in image_results],
            "Precision": [r["metrics"]["precision"] for r in image_results],
            "Recall": [r["metrics"]["recall"] for r in image_results],
            "mAP50": [r["metrics"]["mAP50"] for r in image_results]
        })

def bar_chart(ax, image_results):
    """Plot a bar chart of pollen counts."""
    update_df_with_recent(image_results)
    sns.barplot(data=df, x="Image", y="Pollen Count", hue="Image",
                dodge=False, palette="Oranges", ax=ax)
    ax.set_title("Pollen Count per Image", color="#FFB300", fontsize=14, pad=10)
    ax.set_xlabel("Image", fontsize=12)
    ax.set_ylabel("Pollen Count", fontsize=12)
    ax.tick_params(axis='x', rotation=45)

def scatter_plot(ax, image_results):
    """Plot a scatter plot of confidence vs pollen count."""
    update_df_with_recent(image_results)
    sns.scatterplot(data=df, x="Pollen Count", y="Confidence",
                    hue="Image", size="Density", sizes=(50, 300),
                    palette="Oranges", ax=ax)
    ax.set_title("Confidence vs Pollen Count", color="#FFB300", fontsize=14, pad=10)
    ax.set_xlabel("Pollen Count", fontsize=12)
    ax.set_ylabel("Confidence (%)", fontsize=12)

def histogram(ax, image_results):
    """Plot a histogram of pollen counts."""
    update_df_with_recent(image_results)
    sns.histplot(data=df, x="Pollen Count", bins=10, color="#FFB300", ax=ax)
    ax.set_title("Distribution of Pollen Counts", color="#FFB300", fontsize=14, pad=10)
    ax.set_xlabel("Pollen Count", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)