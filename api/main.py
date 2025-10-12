from flask import Flask, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

simulated_api_dict = {
'Year': [2015],
'Minutes': [124],
'Biography': [True],
'Adventure': [False],
'Musical': [False],
'War': [False],
'Drama': [False],
'Western': [False],
'Short': [False],
'Fantasy': [False],
'Reality-TV': [False],
'Romance': [False],
'Comedy': [False],
'History': [False],
'Music': [False],
'Film-Noir': [False],
'Family': [False],
'Crime': [False],
'Documentary': [False],
'Action': [False],
'Horror': [False],
'Thriller': [False],
'Sci-Fi': [False],
'News': [False],
'Game-Show': [False],
'Mystery': [False],
'Adult': [False],
'Sport': [False],
'Animation': [False],
'Talk-Show': [False],
'numVotes': [200000],
}
df = pd.DataFrame.from_dict(simulated_api_dict)
model = joblib.load("lr_model.joblib")

# READ
# {
#     "Year": [2015],
#     "Minutes": [124],
#     "NumVotes": [200000],
#     "Genre": ["Drama", "Action"],
# }


@app.route('/predict', methods=['GET'])
def get_predict():
    y_pred = model.predict(df)[0]
    return jsonify(y_pred)

if __name__ == '__main__':
    app.run(debug=True)
