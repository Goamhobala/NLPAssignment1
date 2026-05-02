from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from pathlib import Path
import pandas as pd
import numpy as np
import string

config = {
    "languages": ["xho", "orm"],
    "dataset_root_path": Path("dataset") / "masakhane-nlu" / "InjongoIntent"
}


def main():
    tune_baselines()
    # test_baselines()


def tune_baselines():
    data_loader = DataLoader(language="orm")
    train = data_loader.load_data(feature_set="train")
    val = data_loader.load_data(feature_set="dev")
    # test = data_loader.load_data(feature_set="test")

    # hyperparameter grids for tuning
    character_ngram_param_grid = {
        "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        "vectoriser__n_range": [(2, 3), (2, 4), (3, 5)]
    }

    unigram_param_grid = {
        "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
    }

    # prepare the data for the predefined split. To prevent cross validation
    # combine the data
    combined_X = pd.concat([train["text"], val["text"]], ignore_index=True)
    combined_Y = pd.concat([train["intent"], val["intent"]], ignore_index=True)

    # create the split map
    # -1 = training set, 0 = validation set
    train_indices = np.full(len(train), -1)
    val_indices = np.full(len(val), 0)
    test_fold = np.concatenate([train_indices, val_indices])
    ps = PredefinedSplit(test_fold)

    # base_line models
    unigram_pipeline = Pipeline([
        ("vectoriser", BagOfWordsVectoriser()),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])

    character_ngram_pipeline = Pipeline([
        ("vectoriser", CharacterNGramVectoriser(n_range=(2,3))),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])


    print("--- Tuning Character N-Gram Pipeline ---")
    character_ngram_grid_search = GridSearchCV(
        estimator=character_ngram_pipeline,
        param_grid=character_ngram_param_grid,
        cv=ps,
        n_jobs=-1
    )
    character_ngram_grid_search.fit(combined_X, combined_Y)

    print(f"Best Character N-Gram Parameters: {character_ngram_grid_search.best_params_}")
    print(f"Best Dev Accuracy: {character_ngram_grid_search.best_score_}")


    print("--- Tuning Unigram Pipeline (Predefined Split) ---")

    unigram_grid_search = GridSearchCV(
        estimator=unigram_pipeline,
        param_grid=unigram_param_grid,
        cv=ps,
        n_jobs=-1
    )
    unigram_grid_search.fit(combined_X, combined_Y)

    print(f"Best Unigram Parameters: {unigram_grid_search.best_params_}")
    print(f"Best Dev Accuracy: {unigram_grid_search.best_score_}")


def test_baselines():
    data_loader = DataLoader(language="orm")
    train = data_loader.load_data(feature_set="train")
    val = data_loader.load_data(feature_set="dev")
    # test = data_loader.load_data(feature_set="test")

    # base_line models
    unigram_pipeline = Pipeline([
        ("vectoriser", BagOfWordsVectoriser()),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])

    character_ngram_pipeline = Pipeline([
        ("vectoriser", CharacterNGramVectoriser(n_range=(3,3))),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])

    print("Unigram Pipeline")

    unigram_pipeline.fit(train["text"], train["intent"])
    print(unigram_pipeline.score(val["text"], val["intent"]))

    predictions = unigram_pipeline.predict(val["text"])
    false_mask = predictions != val["intent"]
    false_predictions = val[false_mask]
    false_predictions["predicted_intent"] = predictions[false_mask]
    print(false_predictions)


    print("Character N-Gram Pipeline")

    character_ngram_pipeline.fit(train["text"], train["intent"])
    print(character_ngram_pipeline.score(val["text"], val["intent"]))

    predictions = character_ngram_pipeline.predict(val["text"])
    false_mask = predictions != val["intent"]
    false_predictions = val[false_mask]
    false_predictions["predicted_intent"] = predictions[false_mask]
    print(false_predictions)

class DataLoader:
    def __init__(self, language):
        self.language = language

    def load_data(self, feature_set="train"):
        """Loads the data for the specified feature set (train, test, or validation). Returns a DataFrame with the text and intent columns."""
        with open(config["dataset_root_path"] / self.language / f"{feature_set}.jsonl") as f:
            data = pd.read_json(f, lines=True)

        return data[["text", "intent"]]

class BagOfWordsVectoriser(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.vocabulary = {}

    def fit(self, X, Y=None):
        """
        Args:
        - X: Panda Series of text data

        Fits the vectoriser to the data. Builds the vocabulary."""
        for document in X:
            document = self.document_normalisation(document)
            words = document.split(" ")

            for word in words:
                if word not in self.vocabulary:
                    self.vocabulary[word] = len(self.vocabulary)

        return self

    def transform(self, X):
        matrix_x = []

        for document in X:
            document = self.document_normalisation(document)
            words = document.split(" ")
            vector_x = [0] * len(self.vocabulary)

            for word in words:
                if word in self.vocabulary:
                    index = self.vocabulary[word]
                    vector_x[index] += 1

            matrix_x.append(vector_x)

        return np.array(matrix_x)


    def document_normalisation(self, document):
        """Normalises a document by converting it to lowercase and removing punctuation."""
        norm_doc = document.lower()

        translator = str.maketrans("", "", string.punctuation)
        norm_doc = norm_doc.translate(translator)
        return norm_doc


class CharacterNGramVectoriser(BaseEstimator, TransformerMixin):
    def __init__(self, n_range=(2, 3)):
        self.n_range = n_range
        self.vocabulary = {}

    def fit(self, X, Y=None):
        for document in X:
            document = self.document_normalisation(document)
            n_grams = self.get_n_grams(document)

            for n_gram in n_grams:
                if n_gram not in self.vocabulary:
                    self.vocabulary[n_gram] = len(self.vocabulary)

        return self

    def transform(self, X):
        matrix_x = []

        for document in X:
            document = self.document_normalisation(document)
            n_grams = self.get_n_grams(document)
            vector_x = [0] * len(self.vocabulary)

            for n_gram in n_grams:
                if n_gram in self.vocabulary:
                    index = self.vocabulary[n_gram]
                    vector_x[index] += 1

            matrix_x.append(vector_x)

        return np.array(matrix_x)

    def get_n_grams(self, document):
        n_grams = []
        for n in range(self.n_range[0], self.n_range[1] + 1):
            for j in range(len(document) - n + 1):
                n_grams.append(document[j:j+n])
        return n_grams

    def document_normalisation(self, document):
        norm_doc = document.lower()

        translator = str.maketrans("", "", string.punctuation)
        norm_doc = norm_doc.translate(translator)
        return norm_doc

if __name__ == "__main__":
    main()
