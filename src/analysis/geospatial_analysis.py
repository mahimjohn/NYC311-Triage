from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "nyc311_cleaned.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "geospatial"

EARTH_RADIUS_KM = 6371.0088
CLUSTER_RADIUS_KM = 0.25
MIN_SAMPLES = 25
MAP_SAMPLE_SIZE = 25000


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE, low_memory=False)
    required = {"borough", "latitude", "longitude", "resolution_days", "delay_flag"}
    missing = required.difference(data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for column in ["latitude", "longitude", "resolution_days", "delay_flag"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["borough"] = data["borough"].fillna("MISSING").astype(str).str.strip().str.upper()
    data.loc[data["borough"].isin(["", "NAN", "NONE"]), "borough"] = "MISSING"
    return data


def borough_analysis(data):
    result = data.groupby("borough").agg(
        complaint_count=("delay_flag", "size"),
        delayed_count=("delay_flag", "sum"),
        average_resolution_days=("resolution_days", "mean"),
        median_resolution_days=("resolution_days", "median"),
    ).reset_index()

    result["not_delayed_count"] = result["complaint_count"] - result["delayed_count"]
    result["delay_rate_percent"] = (
        result["delayed_count"] / result["complaint_count"] * 100
    )
    return result.sort_values("complaint_count", ascending=False)


def valid_coordinates(data):
    valid = data.dropna(subset=["latitude", "longitude"]).copy()
    valid = valid[
        valid["latitude"].between(40.4, 41.0)
        & valid["longitude"].between(-74.3, -73.6)
    ]
    return valid


def coordinate_quality(data, valid):
    both_present = data[["latitude", "longitude"]].notna().all(axis=1).sum()
    return pd.DataFrame([
        ["Total records", len(data)],
        ["Records with valid NYC coordinates", len(valid)],
        ["Records missing latitude or longitude", len(data) - both_present],
        ["Records with coordinates outside NYC bounds", int(both_present - len(valid))],
        ["Unique ZIP codes", data["incident_zip"].nunique() if "incident_zip" in data else np.nan],
    ], columns=["measure", "value"])


def geographic_clustering(valid):
    clustered = valid.copy()
    if clustered.empty:
        clustered["cluster_id"] = pd.Series(dtype="int64")
        return clustered, pd.DataFrame()

    radians = np.radians(clustered[["latitude", "longitude"]].to_numpy())
    model = DBSCAN(
        eps=CLUSTER_RADIUS_KM / EARTH_RADIUS_KM,
        min_samples=MIN_SAMPLES,
        metric="haversine",
        algorithm="ball_tree",
        n_jobs=-1,
    )
    clustered["cluster_id"] = model.fit_predict(radians)

    grouped = clustered[clustered["cluster_id"] != -1]
    if grouped.empty:
        summary = pd.DataFrame(columns=[
            "cluster_id", "complaint_count", "center_latitude",
            "center_longitude", "delayed_count", "delay_rate_percent",
            "main_borough"
        ])
    else:
        summary = grouped.groupby("cluster_id").agg(
            complaint_count=("cluster_id", "size"),
            center_latitude=("latitude", "mean"),
            center_longitude=("longitude", "mean"),
            delayed_count=("delay_flag", "sum"),
            main_borough=("borough", lambda values: values.mode().iloc[0]),
        ).reset_index()
        summary["delay_rate_percent"] = (
            summary["delayed_count"] / summary["complaint_count"] * 100
        )
        summary = summary.sort_values("complaint_count", ascending=False)

    return clustered, summary


def save_charts(boroughs, valid, clusters):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is not installed; skipping static charts.")
        return

    named = boroughs[~boroughs["borough"].isin(["MISSING", "UNSPECIFIED"])]

    if not named.empty:
        chart = named.sort_values("complaint_count")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(chart["borough"], chart["complaint_count"])
        ax.set(title="NYC 311 Complaints by Borough", xlabel="Complaints", ylabel="Borough")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "complaints_by_borough.png", dpi=160)
        plt.close(fig)

        chart = named.sort_values("delay_rate_percent")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(chart["borough"], chart["delay_rate_percent"])
        ax.set(title="NYC 311 Delay Rate by Borough", xlabel="Delayed requests (%)", ylabel="Borough")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "delay_rate_by_borough.png", dpi=160)
        plt.close(fig)

    if not valid.empty:
        points = valid.sample(min(len(valid), MAP_SAMPLE_SIZE), random_state=42)
        fig, ax = plt.subplots(figsize=(8, 8))
        scatter = ax.scatter(
            points["longitude"], points["latitude"],
            c=points["delay_flag"], s=2, alpha=0.35
        )
        ax.set(title="NYC 311 Complaint Locations", xlabel="Longitude", ylabel="Latitude")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(scatter, ax=ax, label="Delay flag: 0 = no, 1 = yes")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "complaint_locations.png", dpi=160)
        plt.close(fig)

    if not clusters.empty:
        top = clusters.head(20).sort_values("complaint_count")
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top["cluster_id"].astype(str), top["complaint_count"])
        ax.set(title="Largest 20 DBSCAN Hotspots", xlabel="Complaints in cluster", ylabel="Cluster ID")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "top_geographic_hotspots.png", dpi=160)
        plt.close(fig)


def save_interactive_heatmap(valid):
    try:
        import folium
        from folium.plugins import HeatMap
    except ImportError:
        print("Folium is not installed; skipping interactive HTML heatmap.")
        return

    if valid.empty:
        return

    points = valid.sample(min(len(valid), MAP_SAMPLE_SIZE), random_state=42)
    center = [points["latitude"].mean(), points["longitude"].mean()]
    map_view = folium.Map(location=center, zoom_start=10, tiles="OpenStreetMap")
    HeatMap(points[["latitude", "longitude"]].values.tolist(), radius=8, blur=12).add_to(map_view)
    map_view.save(OUTPUT_DIR / "nyc311_complaint_heatmap.html")


def save_text_summary(data, boroughs, valid, clusters):
    total = len(data)
    delayed = int(data["delay_flag"].sum())
    average_days = data["resolution_days"].mean()
    assigned = int((valid["cluster_id"] != -1).sum()) if "cluster_id" in valid else 0
    noise = len(valid) - assigned
    cluster_count = clusters["cluster_id"].nunique() if not clusters.empty else 0

    lines = [
        "NYC 311 GEOSPATIAL ANALYSIS",
        "=" * 36,
        f"Total cleaned records: {total:,}",
        f"Delayed records: {delayed:,}",
        f"Overall delay rate: {delayed / total * 100:.2f}%" if total else "Overall delay rate: N/A",
        f"Average resolution time: {average_days:.2f} days",
        "",
        "BOROUGH RESULTS",
        "-" * 36,
    ]

    for row in boroughs.itertuples(index=False):
        lines.append(
            f"{row.borough}: {row.complaint_count:,} complaints; "
            f"{row.delay_rate_percent:.2f}% delayed"
        )

    lines += [
        "",
        "GEOGRAPHIC CLUSTERING",
        "-" * 36,
        f"Valid NYC coordinate records: {len(valid):,}",
        f"DBSCAN radius: {CLUSTER_RADIUS_KM} km",
        f"Minimum points per cluster: {MIN_SAMPLES}",
        f"Clusters found: {cluster_count}",
        f"Records assigned to clusters: {assigned:,}",
        f"Noise records: {noise:,}",
        "",
        "NOTES",
        "-" * 36,
        "Complaint counts show volume, not delay risk by themselves.",
        "DBSCAN clusters show concentrations of recorded complaint locations.",
        "A hotspot does not prove that a location causes delays.",
        "Results describe this historical sample, not live NYC operations.",
    ]
    (OUTPUT_DIR / "geospatial_analysis_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading cleaned NYC 311 dataset...")
    data = load_data()

    print("Calculating borough statistics...")
    boroughs = borough_analysis(data)
    boroughs.to_csv(OUTPUT_DIR / "borough_complaint_summary.csv", index=False)

    print("Checking coordinate quality...")
    valid = valid_coordinates(data)
    quality = coordinate_quality(data, valid)
    quality.to_csv(OUTPUT_DIR / "coordinate_quality_summary.csv", index=False)

    print(f"Valid NYC coordinate records: {len(valid):,} / {len(data):,}")

    print("Running DBSCAN geographic clustering...")
    clustered, clusters = geographic_clustering(valid)
    clusters.to_csv(OUTPUT_DIR / "geographic_hotspot_clusters.csv", index=False)
    clustered.to_csv(OUTPUT_DIR / "records_with_geographic_clusters.csv", index=False)

    print("Creating charts and maps...")
    save_charts(boroughs, clustered, clusters)
    save_interactive_heatmap(clustered)
    save_text_summary(data, boroughs, clustered, clusters)

    print("\nBOROUGH SUMMARY")
    print(boroughs.to_string(index=False))
    print("\nTOP HOTSPOTS")
    print(clusters.head(10).to_string(index=False) if not clusters.empty else "No clusters found with current settings.")
    print(f"\nCompleted. Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
