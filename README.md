# Machine Learning Project from Data to Web API

## Git LFS

This project requires git-lfs support. Install git-lfs according to your OS.
After cloning the repo run `git lfs fetch --all` and `git lfs checkout` to download files (joblib models).

## Description

A dataset from the IMDB movies page was used for data analysis so that we can assume the average rating of a certain
film.
The year of the film, minutes duration, genre and number of votes were used for the analysis. The data set was
experimented with 4 models `LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor` and `XGBRegressor`.
Later, the data was exported to a Python framework (Flask) for building a REST API using Postman.

### How to run notebook?

1. Create environment in conda `conda create --name exam_data_web_api python=3.10`
2. Activate that environment `conda activate exam_data_web_api`
3. Install requirement file `pip install -r requirements.txt`
4. Install ipykernel `python -m ipykernel install --user --name=exam_data_web_api`
5. Open notebook in jupyter and select `exam_data_web_api` as pykernel

### How to run backend?
1. Activate same environment `conda activate exam_data_web_api`
2. Run main `python3 api/main.py`

## API Endpoints

| Method | Endpoint        | Description                      | Request Body                                                               | Response       |
|--------|-----------------|----------------------------------|----------------------------------------------------------------------------|----------------|
| GET    | `/predict`      | Predict average rating for movie | `{"Year": "int", "Minutes": int, "Genres": list<string>, "numVotes": int}` | `float`        |
| GET    | `/genres`       | List of possible genres          |                                                                            | `list<string>` |
| GET    | `/models`       | List of possible models          |                                                                            | `list<string>` |
| POST   | `/select_model` | Model used for prediction        | `{"Model": "string"}`                                                      | `string`       |

