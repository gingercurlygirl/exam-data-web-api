from collections import OrderedDict

from flask import Flask, jsonify, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("../model_xgb.joblib")  # XGBoost gives best results

possible_genres = [
    'Biography',
    'Adventure',
    'Musical',
    'War',
    'Drama',
    'Western',
    'Fantasy',
    'Romance',
    'Comedy',
    'History',
    'Family',
    'Crime',
    'Documentary',
    'Action',
    'Horror',
    'Thriller',
    'Sci-Fi',
    'Mystery',
    'Sport',
    'Animation'
]

possible_models = [
    "XGBoost",
    "RandomForest",
    "GradientBoosting",
    "LinearRegression",
]


def convert_request_dict_to_df(request_dict: dict):
    df_as_dict = OrderedDict()
    df_as_dict["Year"] = [request_dict["Year"]]
    df_as_dict["Minutes"] = [request_dict["Minutes"]]
    # add genres
    for genre in possible_genres:
        df_as_dict[genre] = [False]
    df_as_dict["numVotes"] = [request_dict["numVotes"]]

    for genre in request_dict["Genres"]:
        df_as_dict[genre][0] = True

    return pd.DataFrame.from_dict(df_as_dict)


def check_input_error_for_movie(request_dict: dict):
    # Year between 1900 and 2030
    year = request_dict.get("Year")
    if year is None:
        raise ValueError("Year parameter is missing.")
    if year < 1900 or year > 2030:
        raise ValueError("Year parameter must be between 1900 and 2030.")

    # Minutes between 40 and 240
    minutes = request_dict.get("Minutes")
    if minutes is None:
        raise ValueError("Minutes parameter is missing.")
    if minutes < 1900 or minutes > 2030:
        raise ValueError("Minutes parameter must be between 40 and 240.")

    # Number of votes between 1 and 3_000_000
    num_votes = request_dict.get("numVotes")
    if num_votes is None:
        raise ValueError("numVotes parameter is missing.")
    if num_votes < 1900 or num_votes > 2030:
        raise ValueError("numVotes parameter must be between 1 and 3000000.")

    # Acceptable genres
    genres = request_dict.get["Genres"]
    if genres is None:
        raise ValueError("Genres parameter is missing.")
    for genre in genres:
        if genre not in possible_genres:
            raise ValueError(f"Genre f{genre} is invalid. Acceptable genres: {possible_genres}")


@app.route('/predict', methods=['GET'])
def get_predict():
    request_json = request.get_json()

    try:
        check_input_error_for_movie(request_json)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    df = convert_request_dict_to_df(request_json)

    return jsonify(float(model.predict(df)[0]))


def check_input_error_for_model(request_dict: dict):
    model = request_dict.get("Model")
    if model is None:
        raise ValueError("Model parameter is missing.")
    if model not in possible_models:
        raise ValueError(f"Model f{model} is invalid. Acceptable models: {possible_models}")


@app.route('/select_model', methods=['POST'])
def select_model():
    request_json = request.get_json()

    try:
        check_input_error_for_model(request_json)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    selected_model = request_json["Model"]

    global model
    if selected_model == "RandomForest":
        model = joblib.load("../model_rfr.joblib")
    elif selected_model == "XGBoost":
        model = joblib.load("../model_xgb.joblib")
    elif selected_model == "GradientBoosting":
        model = joblib.load("../model_gbr.joblib")
    elif selected_model == "LinearRegression":
        model = joblib.load("../model_lr.joblib")

    return jsonify("Model selected and loaded successfully.")


@app.route('/genres', methods=['GET'])
def get_genres():
    return jsonify(possible_genres)


@app.route('/models', methods=['GET'])
def get_models():
    return jsonify(possible_models)


if __name__ == '__main__':
    app.run(debug=True)
