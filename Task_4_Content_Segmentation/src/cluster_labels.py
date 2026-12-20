
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "processed" / "clustered_data.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "labeled_clusters.csv"

def label_clusters():
    df = pd.read_csv(INPUT_PATH)

    cluster_names = {
        0: "International & Drama Movies",
        1: "International TV Shows",
        2: "Documentary & Family Movies",
        3: "Classic & Mixed Genre Movies"
    }

    df["cluster_name"] = df["cluster"].map(cluster_names)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCLUSTER LABELS")
    print(df["cluster_name"].value_counts().to_string())

    print("\nLabeled data saved:", OUTPUT_PATH)

if __name__ == "__main__":
    label_clusters()
