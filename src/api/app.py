
from pathlib import Path
import sys

import pandas as pd

from flask import Flask, jsonify, request, send_from_directory


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FRONTEND_FOLDER = PROJECT_ROOT / "frontend"

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nyc311_cleaned.csv"
)

GEOSPATIAL_FOLDER = (
    PROJECT_ROOT
    / "reports"
    / "geospatial"
)

sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict_random_forest import predict_delay


app = Flask(
    __name__,
    static_folder=str(FRONTEND_FOLDER),
    static_url_path=""
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_data():

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    data = pd.read_csv(
        DATA_FILE,
        low_memory=False
    )

    required_columns = [
        "unique_key",
        "created_date",
        "resolution_days",
        "delay_flag",
        "borough",
        "complaint_type"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    data["created_date"] = pd.to_datetime(
        data["created_date"],
        errors="coerce"
    )

    data["resolution_days"] = pd.to_numeric(
        data["resolution_days"],
        errors="coerce"
    )

    data["delay_flag"] = pd.to_numeric(
        data["delay_flag"],
        errors="coerce"
    )

    data = data.dropna(
        subset=[
            "unique_key",
            "created_date",
            "resolution_days",
            "delay_flag"
        ]
    ).copy()

    data = data[
        (data["resolution_days"] >= 0)
        & (data["delay_flag"].isin([0, 1]))
    ].copy()

    if data.empty:

        raise ValueError(
            "No valid records found in the dataset."
        )

    return data


DATA = load_data()


# --------------------------------------------------
# DATA FILTERING
# --------------------------------------------------

def get_filtered_data(days):

    if days == "all":

        return DATA.copy()

    try:

        days = int(days)

    except (ValueError, TypeError):

        raise ValueError(
            "Invalid date filter. Use all, 30 or 90."
        )

    if days not in [30, 90]:

        raise ValueError(
            "Invalid date filter. Use all, 30 or 90."
        )

    latest_date = DATA["created_date"].max()

    start_date = (
        latest_date - pd.Timedelta(days=days)
    )

    return DATA[
        DATA["created_date"] >= start_date
    ].copy()


# --------------------------------------------------
# TREND DATA GENERATION
# --------------------------------------------------

def get_trend_data(data, days):

    trend_data = data.copy()

    if days == "30":

        trend_data["period"] = (
            trend_data["created_date"].dt.date
        )

        frequency = "day"

        trend = (
            trend_data.groupby("period")
            .size()
            .reset_index(name="complaints")
            .sort_values("period")
        )

        labels = [
            pd.Timestamp(period).strftime("%d %b")
            for period in trend["period"]
        ]

    elif days == "90":

        trend_data["period"] = (
            trend_data["created_date"].dt.to_period("W")
        )

        frequency = "week"

        trend = (
            trend_data.groupby("period")
            .size()
            .reset_index(name="complaints")
            .sort_values("period")
        )

        labels = [
            period.start_time.strftime("%d %b")
            for period in trend["period"]
        ]

    else:

        trend_data["period"] = (
            trend_data["created_date"].dt.to_period("M")
        )

        frequency = "month"

        trend = (
            trend_data.groupby("period")
            .size()
            .reset_index(name="complaints")
            .sort_values("period")
        )

        labels = [
            period.start_time.strftime("%b %Y")
            for period in trend["period"]
        ]

    return {
        "frequency": frequency,
        "labels": labels,
        "values": (
            trend["complaints"]
            .astype(int)
            .tolist()
        )
    }


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return send_from_directory(
        FRONTEND_FOLDER,
        "index.html"
    )


# --------------------------------------------------
# SYSTEM HEALTH API
# --------------------------------------------------

@app.route("/api/health")
def health():

    return jsonify({
        "status": "running",
        "dataset_loaded": True,
        "total_records": len(DATA),
        "latest_dataset_date": (
            DATA["created_date"].max().isoformat()
        )
    })


# --------------------------------------------------
# DASHBOARD API
# --------------------------------------------------

@app.route("/api/dashboard")
def dashboard():

    try:

        days = request.args.get(
            "days",
            "all"
        )

        data = get_filtered_data(days)

        if data.empty:

            return jsonify({
                "error": "No records found for the selected period."
            }), 404

        total_complaints = int(
            data["unique_key"].nunique()
        )

        delayed_complaints = int(
            data["delay_flag"].sum()
        )

        average_resolution = round(
            data["resolution_days"].mean(),
            2
        )

        delay_rate = round(
            data["delay_flag"].mean() * 100,
            2
        )

        trends = get_trend_data(
            data,
            days
        )

        borough_data = (
            data["borough"]
            .fillna("Unspecified")
            .replace("", "Unspecified")
            .value_counts()
        )

        category_data = (
            data["complaint_type"]
            .fillna("Unknown")
            .replace("", "Unknown")
            .value_counts()
            .head(7)
        )

        response = {

            "summary": {

                "total_complaints": total_complaints,

                "delayed_complaints": delayed_complaints,

                "average_resolution_days": average_resolution,

                "delay_rate": delay_rate
            },

            "trends": trends,

            "boroughs": {

                "labels": borough_data.index.tolist(),

                "values": (
                    borough_data
                    .astype(int)
                    .tolist()
                )
            },

            "categories": {

                "labels": category_data.index.tolist(),

                "values": (
                    category_data
                    .astype(int)
                    .tolist()
                )
            }
        }

        return jsonify(response)

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception:

        app.logger.exception(
            "Dashboard API error"
        )

        return jsonify({
            "error": "Unable to generate dashboard statistics."
        }), 500


# --------------------------------------------------
# MACHINE LEARNING PREDICTION API
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        request_data = request.get_json(
            silent=True
        )

        if not isinstance(request_data, dict):

            return jsonify({
                "error": "Please provide valid JSON data."
            }), 400

        if not request_data.get("created_date"):

            return jsonify({
                "error": "Created date and time are required."
            }), 400

        result = predict_delay(request_data)

        return jsonify(result)

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except FileNotFoundError as error:

        app.logger.exception(
            "Prediction model file not found"
        )

        return jsonify({
            "error": "Prediction model is unavailable."
        }), 500

    except Exception:

        app.logger.exception(
            "Random Forest prediction failed"
        )

        return jsonify({
            "error": "Unable to generate prediction."
        }), 500


# --------------------------------------------------
# GEOGRAPHIC ANALYSIS API
# --------------------------------------------------

@app.route("/api/geospatial")
def geospatial():

    try:

        borough_file = (
            GEOSPATIAL_FOLDER
            / "borough_complaint_summary.csv"
        )

        hotspot_file = (
            GEOSPATIAL_FOLDER
            / "geographic_hotspot_clusters.csv"
        )

        quality_file = (
            GEOSPATIAL_FOLDER
            / "coordinate_quality_summary.csv"
        )

        required_files = [
            borough_file,
            hotspot_file,
            quality_file
        ]

        for file in required_files:

            if not file.exists():

                raise FileNotFoundError(
                    f"Geographic analysis file missing: {file.name}"
                )

        boroughs = pd.read_csv(
            borough_file
        ).fillna(0)

        hotspots = pd.read_csv(
            hotspot_file
        ).fillna(0)

        quality = pd.read_csv(
            quality_file
        )

        quality_data = dict(
            zip(
                quality["measure"],
                quality["value"]
            )
        )

        return jsonify({

            "boroughs": boroughs.to_dict(
                orient="records"
            ),

            "hotspots": hotspots.head(15).to_dict(
                orient="records"
            ),

            "quality": quality_data

        })

    except FileNotFoundError as error:

        app.logger.exception(
            "Geographic analysis file missing"
        )

        return jsonify({
            "error": str(error)
        }), 500

    except Exception:

        app.logger.exception(
            "Geospatial API error"
        )

        return jsonify({
            "error": "Unable to load geographic analysis."
        }), 500


# --------------------------------------------------
# GEOGRAPHIC ANALYSIS IMAGE FILES
# --------------------------------------------------

@app.route("/geospatial-assets/<path:filename>")
def geospatial_assets(filename):

    allowed_files = [
        "complaint_locations.png",
        "complaints_by_borough.png",
        "delay_rate_by_borough.png",
        "top_geographic_hotspots.png"
    ]

    if filename not in allowed_files:

        return jsonify({
            "error": "File not found."
        }), 404

    file_path = GEOSPATIAL_FOLDER / filename

    if not file_path.exists():

        return jsonify({
            "error": "Geographic image is unavailable."
        }), 404

    return send_from_directory(
        GEOSPATIAL_FOLDER,
        filename
    )


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):

    return jsonify({
        "error": "Requested resource not found."
    }), 404


@app.errorhandler(500)
def internal_server_error(error):

    return jsonify({
        "error": "An internal server error occurred."
    }), 500


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)

    print(
        "NYC 311 SERVICE INTELLIGENCE SYSTEM"
    )

    print("=" * 55)

    print(
        f"Dataset records loaded: {len(DATA)}"
    )

    print(
        f"Latest dataset date: {DATA['created_date'].max()}"
    )

    print(
        "Starting Flask server..."
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
