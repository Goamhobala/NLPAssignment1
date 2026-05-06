from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from scipy.sparse import lil_matrix
from pathlib import Path
import json
import tempfile
import pandas as pd
import numpy as np
import string
from bpe import BPE
import os
"""
This is not really needed
- Dataset_root_path: is for configuration of dataset for dataloader
- Languages (not used anywhere currently): here to help remember which two languages we are working with.
"""
config = {
    "languages": ["xho", "orm"],
    "dataset_root_path": Path("dataset") / "masakhane-nlu" / "InjongoIntent"
}


def dump_results(df, predictions, tokens, file_path):
    """
    Saves every row (correct and incorrect) with its prediction to file_path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    pd.DataFrame({
        'text': df["text"].values,
        'true': df["intent"].values,
        'pred': predictions,
        'tokens': tokens
    }).to_csv(file_path, index=False)

def dump_weights(model, vocab, file_path, top_n=50):
    """
    Saves the top-N highest-weighted tokens per intent class to file_path.
    Columns: intent, rank, token, weight.
    """
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    idx_to_token = {idx: token for token, idx in vocab.items()}
    rows = []
    for cidx, class_name in enumerate(model.classes_):
        weights = model.coef_[cidx]
        top_indices = np.argsort(weights)[::-1][:top_n]
        for rank, token_idx in enumerate(top_indices):
            rows.append({
                'intent': class_name,
                'rank': rank + 1,
                'token': idx_to_token[token_idx],
                'weight': float(weights[token_idx])
            })
    pd.DataFrame(rows).to_csv(file_path, index=False)


def main():
    # tune_baselines(language="orm")
    # tune_baselines(language="xho")
    # # test_baselines(language="orm")
    # # test_baselines(language="xho")
    # tune_bpe_tfidf(language="orm")
    # tune_bpe_tfidf(language="xho")
    # tune_bpe_baseline(language="orm")
    # tune_bpe_baseline(language="xho")
    # tune_bpe_ngram(language="orm")
    # tune_bpe_ngram(language="xho")
    plot_bpe_vocab_size()

def tune_baselines(language="orm"):
    """
    Does hyperparameter tuning for the two baseline pipelines (character n-gram and unigram) using GridSearchCV.
    Prints the best hyperparameters and the corresponding dev and test accuracies.
    Returns the fitted GridSearchCV for the character n-gram pipeline so cv_results_ can be used for analysis.

    #### Currently best hyperparameters found for ORM:
    ##### Character N-Gram Pipeline
    - Best Character N-Gram Parameters: {'model__C': 1.0, 'vectoriser__n_range': (3, 5)}
    - Best Dev Accuracy: 0.9375
    ##### Unigram Pipeline
    - Best Unigram Parameters: {'model__C': 5.0}
    - Best Dev Accuracy: 0.89375
    """

    data_loader = DataLoader(language=language)
    # Read the function docstring for more details on why we are using a predefined split here.
    combined_X, combined_Y, ps = data_loader.predefined_dataset_split()
    _, val, test = data_loader.get_all_data()

    # For data dumping
    unigram_param_grid = {
         "model__C": [5.0]
    }
    if param_grid is None:
        character_ngram_param_grid = {
            "model__C": [1.0],
            "vectoriser__n_range": [(3, 5)]
        }
    else:
        character_ngram_param_grid = param_grid

    # base_line models
    unigram_pipeline = Pipeline([
        ("vectoriser", BagOfWordsVectoriser()),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])

    character_ngram_pipeline = Pipeline([
        ("vectoriser", CharacterNGramVectoriser(n_range=(3, 5))),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])


    print("--- Tuning Character N-Gram Pipeline ---")
    character_ngram_grid_search = GridSearchCV(
        estimator=character_ngram_pipeline,
        param_grid=character_ngram_param_grid,
        cv=ps,
        n_jobs=-1   # runs the cv in parallel with all cores
    )
    character_ngram_grid_search.fit(combined_X, combined_Y)
    character_ngram_test_score = character_ngram_grid_search.score(test["text"], test["intent"])

    print(f"Best Character N-Gram Parameters: {character_ngram_grid_search.best_params_}")
    print(f"Best Dev Accuracy: {character_ngram_grid_search.best_score_}")
    print(f"Test Accuracy: {character_ngram_test_score}")
    
    fitted_vectoriser = character_ngram_grid_search.best_estimator_.named_steps['vectoriser']
    fitted_model = character_ngram_grid_search.best_estimator_.named_steps['model']
    ngram_tokens = lambda df: [
        " ".join(fitted_vectoriser.get_n_grams(fitted_vectoriser.document_normalisation(text)))
        for text in df["text"]
    ]
    dump_results(val,  character_ngram_grid_search.predict(val["text"]),  ngram_tokens(val),
                 f"../results/experiment_{language}_ngram_dev.csv")
    dump_results(test, character_ngram_grid_search.predict(test["text"]), ngram_tokens(test),
                 f"../results/experiment_{language}_ngram_test.csv")
    dump_weights(fitted_model, fitted_vectoriser.vocabulary,
                 f"../results/experiment_{language}_ngram_weights.csv")

    # print("--- Tuning Unigram Pipeline ---")

    # unigram_grid_search = GridSearchCV(
    #     estimator=unigram_pipeline,
    #     param_grid=unigram_param_grid,
    #     cv=ps,
    #     n_jobs=-1   # runs the cv in parallel with all cores
    # )
    # unigram_grid_search.fit(combined_X, combined_Y)
    # unigram_test_score = unigram_grid_search.score(test["text"], test["intent"])

    # print(f"Best Unigram Parameters: {unigram_grid_search.best_params_}")
    # print(f"Best Dev Accuracy: {unigram_grid_search.best_score_}")
    # print(f"Test Accuracy: {unigram_test_score}")
    # dump_results(val,  unigram_grid_search.predict(val["text"]),  word_tokens(val),
    #              f"../results/experiment_{language}_unigram_dev.csv")
    # dump_results(test, unigram_grid_search.predict(test["text"]), word_tokens(test),
    #              f"../results/experiment_{language}_unigram_test.csv")

def tune_bpe_baseline(language="xho"):
    """
    Tunes the BPE tokeniser with different hyperparameters.
    For orm:
    Best BPE Baseline Parameters: {'bpe__vocab_size': 1500, 'model__C': 10.0}
    Best Dev Accuracy: 0.909375
    Test Accuracy: 0.88125
    For xho:
    Best BPE Baseline Parameters: {'bpe__vocab_size': 1500, 'model__C': 0.5}
    Best Dev Accuracy: 0.95
    Test Accuracy: 0.9484375
    """
    data_loader = DataLoader(language=language)
    # Read the function docstring for more details on why we are using a predefined split here.
    combined_X, combined_Y, ps = data_loader.predefined_dataset_split()
    _, val, test = data_loader.get_all_data()

    param_grid = {
        "bpe__vocab_size": [100, 300, 500, 750, 1000, 1500, 2000],
        "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 15.0, 20, 25, 50, 100]
    }
    bpe_tfidf_pipeline = Pipeline([
        ("bpe", BPETokeniserAdapter()),
        ("vectoriser", BagOfWordsVectoriser()),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])
    # For data dumping
    # if language=="orm":
    #     param_grid = {
    #         "bpe__vocab_size": [1500],
    #         "model__C": [10.0]
    #     }
    # else:
    #     param_grid = {
    #         "bpe__vocab_size": [1500],
    #         "model__C": [0.5]
    #     }
    bpe_tfidf_pipeline = Pipeline([
        ("bpe", BPETokeniserAdapter()),
        ("vectoriser", BagOfWordsVectoriser()),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])


    grid_search = GridSearchCV(
        estimator=bpe_tfidf_pipeline,
        param_grid=param_grid,
        cv=ps,
        n_jobs=-1   # runs the cv in parallel with all cores
    )
    grid_search.fit(combined_X, combined_Y)
    bpe_baseline_test_score = grid_search.score(test["text"], test["intent"])

    print(f"Best BPE Baseline Parameters: {grid_search.best_params_}")
    print(f"Best Dev Accuracy: {grid_search.best_score_}")
    print(f"Test Accuracy: {bpe_baseline_test_score}")
    bpe_step = grid_search.best_estimator_.named_steps['bpe']
    
    dump_results(val,  grid_search.predict(val["text"]),  bpe_step.transform(val["text"]),
                 f"../results/experiment_{language}_bpe_baseline_dev.csv")
    dump_results(test, grid_search.predict(test["text"]), bpe_step.transform(test["text"]),
                 f"../results/experiment_{language}_bpe_baseline_test.csv")


def plot_bpe_vocab_size():
    """
    Plots dev accuracy vs bpe__vocab_size for both languages on the same plot.
    For each vocab_size, takes the best dev accuracy across all C values.
    """
    import matplotlib.pyplot as plt

    vocab_sizes = [100, 300, 500, 750, 1000, 1500, 2000]
    param_grid = {
        "bpe__vocab_size": vocab_sizes,
        "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 15.0, 20, 25, 50, 100]
    }

    results = {}
    for language in ["xho", "orm"]:
        data_loader = DataLoader(language=language)
        combined_X, combined_Y, ps = data_loader.predefined_dataset_split()

        pipeline = Pipeline([
            ("bpe", BPETokeniserAdapter()),
            ("vectoriser", BagOfWordsVectoriser()),
            ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
        ])
        gs = GridSearchCV(estimator=pipeline, param_grid=param_grid, cv=ps, n_jobs=-1)
        gs.fit(combined_X, combined_Y)

        cv_results = pd.DataFrame(gs.cv_results_)
        # For each vocab_size, take the best mean_test_score across all C values
        best_per_vocab = (
            cv_results.groupby("param_bpe__vocab_size")["mean_test_score"]
            .max()
            .reindex(vocab_sizes)
        )
        results[language] = best_per_vocab

    plt.figure(figsize=(8, 5))
    for language, scores in results.items():
        plt.plot(vocab_sizes, scores.values, marker="o", label=language)

    plt.xlabel("BPE Vocabulary Size")
    plt.ylabel("Dev Accuracy (best C per vocab size)")
    plt.title("BPE Vocab Size vs Dev Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("../results/bpe_vocab_size_plot.png", dpi=150)
    plt.show()
    print("Plot saved to ../results/bpe_vocab_size_plot.png")


def tune_bpe_ngram(language="xho"):
    """
    Orm:
    Best BPE N-gram Parameters: {'bpe__vocab_size': 1500, 'model__C': 0.5, 'vectoriser__n_range': (3, 5)}
    Best Dev Accuracy: 0.934375
    Test Accuracy: 0.9265625
    Xho:
    Best BPE N-gram Parameters: {'bpe__vocab_size': 300, 'model__C': 0.1, 'vectoriser__n_range': (3, 5)}
    Best Dev Accuracy: 0.971875
    Test Accuracy: 0.9671875
    """
    data_loader = DataLoader(language=language)
    combined_X, combined_Y, ps = data_loader.predefined_dataset_split()
    _, val, test = data_loader.get_all_data()
    # Original param grid
    # param_grid = {
    #     "bpe__vocab_size": [100, 300, 500, 750, 1000, 1500,2000],
    #     # "vectoriser__n_range": [(2, 3), (2, 4), (3, 5), (3,6), (4,6)],
    #     "vectoriser_n_range": [(1,2), (1,3), (2,3), (2,4),(3, 5)],
    #     "model__C": [0.01, 0.1, 0.5, 1, 3, 5, 10, 15, 20, 30, 50, 100]
    # }
    
    if language =="orm":
        param_grid = {
        "bpe__vocab_size": [ 1500],
        # "vectoriser__n_range": [(2, 3), (2, 4), (3, 5)],
        "vectoriser__n_range": [(3, 5)],
        "model__C": [0.5]
        }
    else:
        param_grid = {
        "bpe__vocab_size": [ 300],
        # "vectoriser__n_range": [(2, 3), (2, 4), (3, 5)],
        "vectoriser__n_range": [(3, 5)],
        "model__C": [0.1]
        }

    bpe_ngram_pipeline = Pipeline([
        ("bpe", BPETokeniserAdapter()),
        ("vectoriser", CharacterNGramVectoriser()),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])

    grid_search = GridSearchCV(
        estimator=bpe_ngram_pipeline,
        param_grid=param_grid,
        cv=ps,
        n_jobs=-1   # runs the cv in parallel with all cores
    )
    grid_search.fit(combined_X, combined_Y)
    bpe_ngram_test_score = grid_search.score(test["text"], test["intent"])

    print(f"Best BPE N-gram Parameters: {grid_search.best_params_}")
    print(f"Best Dev Accuracy: {grid_search.best_score_}")
    print(f"Test Accuracy: {bpe_ngram_test_score}")
    bpe_step = grid_search.best_estimator_.named_steps['bpe']
    dump_results(val,  grid_search.predict(val["text"]),  bpe_step.transform(val["text"]),
                 f"../results/experiment_{language}_bpe_ngram_dev.csv")
    dump_results(test, grid_search.predict(test["text"]), bpe_step.transform(test["text"]),
                 f"../results/experiment_{language}_bpe_ngram_test.csv")


def tune_bpe_tfidf(language="xho"):
    """
    Tunes the BPE tokeniser with different hyperparameters.
    For orm:
    Best BPE TF-IDF Parameters: {'bpe__vocab_size': 2000, 'model__C': 20, 'tfidf__min_df': 1}
    Best Dev Accuracy: 0.928125
    Test Accuracy: 0.91875
    For xho:
    Best BPE TF-IDF Parameters: {'bpe__vocab_size': 1500, 'model__C': 15.0, 'tfidf__min_df': 3}
    Best Dev Accuracy: 0.965625
    Test Accuracy: 0.96875
    """
    data_loader = DataLoader(language=language)
    # Read the function docstring for more details on why we are using a predefined split here.
    combined_X, combined_Y, ps = data_loader.predefined_dataset_split()
    _, val, test = data_loader.get_all_data()

    # For data dumping
    if language=="orm":
        param_grid ={
            "bpe__vocab_size": [2000],
            "tfidf__min_df": [1],
            "model__C": [20]
        }
    else:
        param_grid = {
            "bpe__vocab_size": [1500],
            "tfidf__min_df": [3],
            "model__C": [15.0]
        }
    # Original param grid
    # param_grid = {
    #     "bpe__vocab_size": [100, 300, 500, 750, 1000, 1500,2000],
    #     "tfidf__min_df": [1, 2, 3, 5],
    #     "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 15.0, 20, 25, 50, 100]
    # }
    bpe_tfidf_pipeline = Pipeline([
        ("bpe", BPETokeniserAdapter()),
        ("tfidf", TfidfVectorizer(analyzer="word", sublinear_tf=True)),
        ("model", LogisticRegression(solver="lbfgs", max_iter=1000))
    ])

    grid_search = GridSearchCV(
        estimator=bpe_tfidf_pipeline,
        param_grid=param_grid,
        cv=ps,
        n_jobs=-1   # runs the cv in parallel with all cores
    )
    grid_search.fit(combined_X, combined_Y)
    bpe_tfidf_test_score = grid_search.score(test["text"], test["intent"])

    print(f"Best BPE TF-IDF Parameters: {grid_search.best_params_}")
    print(f"Best Dev Accuracy: {grid_search.best_score_}")
    print(f"Test Accuracy: {bpe_tfidf_test_score}")






def test_baselines(language="orm"):
    """
    Tests the two baseline pipelines (character n-gram and unigram) with default hyperparameters.
    Prints the dev accuracy and some false predictions.
    """

    data_loader = DataLoader(language=language)
    train, val, test = data_loader.get_all_data()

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
    print(f"Unigram Pipeline Score: {unigram_pipeline.score(val["text"], val["intent"])}")

    print("False Predictions:")
    predictions = unigram_pipeline.predict(val["text"])
    false_mask = predictions != val["intent"]
    false_predictions = val[false_mask]
    false_predictions["predicted_intent"] = predictions[false_mask]
    print(false_predictions.head())
    print()

    print("Character N-Gram Pipeline")

    character_ngram_pipeline.fit(train["text"], train["intent"])
    print(f"Character N-Gram Pipeline Score: {character_ngram_pipeline.score(val["text"], val["intent"])}")

    print("False Predictions:")
    predictions = character_ngram_pipeline.predict(val["text"])
    false_mask = predictions != val["intent"]
    false_predictions = val[false_mask]
    false_predictions["predicted_intent"] = predictions[false_mask]
    print(false_predictions.head())




class DataLoader:
    """ Dataloader class with helper functions to load the data in desired formats"""
    #need to change paths to be more generalisable and really hardcoded to my local machine
    def __init__(self, language):
        self.language = language
        self.dataset_root_path = config["dataset_root_path"]


    def load_data(self, feature_set="train"):
        """Loads the data for the specified feature set (train, test, or validation). Returns a DataFrame with the text and intent columns."""
        with open(config["dataset_root_path"] / self.language / f"{feature_set}.jsonl") as f:
            data = pd.read_json(f, lines=True)

        return data[["text", "intent"]]

    def init_bpe_encoded_data(self, vocab_size=100):
        self.bpe_tokeniser = BPE(self.dataset_root_path / self.language / "train.jsonl")
        self.bpe_tokeniser.train(vocab_size, cache_trained_bpe=False)

    def load_bpe_encoded_data(self, feature_set="train"):
        if not hasattr(self, "bpe_tokeniser"):
            print("BPE tokeniser not initialised. Initialising with default vocab size of 100.")
            self.init_bpe_encoded_data(vocab_size=100)

        encoded_string = self.bpe_tokeniser.encode(self.dataset_root_path / self.language / f"{feature_set}.jsonl", output_format="jsonl")
        data = [json.loads(line) for line in encoded_string.strip().split('\n')]
        df = pd.DataFrame(data)

        return df[["text", "intent"]]


    def get_all_data(self):
        """Loads all the data (train, test, and validation) and returns a single DataFrame."""
        train = self.load_data(feature_set="train")
        val = self.load_data(feature_set="dev")
        test = self.load_data(feature_set="test")

        return train, val, test

    def predefined_dataset_split(self):
        """
        ### Returns
            - combined_X: the combined text data from the training and validation sets
            - combined_Y: the combined intent labels from the training and validation sets
            - ps: a PredefinedSplit object that can be used for cross-validation with the combined data

        By default GridSearchCV uses cross-validation, We use predefined split to use validation to tune just on validation set.

        https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.PredefinedSplit.html
        """
        train = self.load_data(feature_set="train")
        val = self.load_data(feature_set="dev")

        # stack/combine data vertically (rows)
        combined_X = pd.concat([train["text"], val["text"]], ignore_index=True)
        combined_Y = pd.concat([train["intent"], val["intent"]], ignore_index=True)

        # -1 = training set (exclude samples from any test set), 0 = validation set
        train_indices = np.full(len(train), -1)
        val_indices = np.full(len(val), 0)
        test_fold = np.concatenate([train_indices, val_indices])
        ps = PredefinedSplit(test_fold)

        return combined_X, combined_Y, ps

class BagOfWordsVectoriser(BaseEstimator, TransformerMixin):
    """Bag-of-words Transformer. Split on spaces between words. Code is compatible with sklearn pipelines."""
    def __init__(self, normalise=True):
        self.normalise = normalise
        self.vocabulary = {}
        self.intent_vocabulary = {}

    def fit(self, X, Y=None):
        """
        Args:
        - X: Panda Series of text data
        - Y: Panda Series of intent labels

        Fits the vectoriser to the data. Builds the vocabulary."""
        self.vocabulary = {}
        self.intent_vocabulary = {}

        for document in X:
            if self.normalise:
                document = self.document_normalisation(document)
            words = document.split(" ")

            for word in words:
                if word not in self.vocabulary:
                    self.vocabulary[word] = len(self.vocabulary)

        if Y is not None:
            for intent in Y:
                if intent not in self.intent_vocabulary:
                    self.intent_vocabulary[intent] = len(self.intent_vocabulary)

        return self

    def transform(self, X):
        matrix_x = []

        for document in X:
            if self.normalise:
                document = self.document_normalisation(document)
            words = document.split(" ")
            vector_x = [0] * len(self.vocabulary)

            for word in words:
                if word in self.vocabulary:
                    index = self.vocabulary[word]
                    vector_x[index] += 1

            matrix_x.append(vector_x)

        return np.array(matrix_x)

    def transform_y(self, Y):
        vector_y = []

        for intent in Y:
            if intent in self.intent_vocabulary:
                index = self.intent_vocabulary[intent]
                vector_y.append(index)
            else:
                print("Warning: Intent label not in vocabulary. Assigning index -1.")
                vector_y.append(-1)

        return np.array(vector_y)


    def document_normalisation(self, document):
        """Normalises a document by converting it to lowercase and removing punctuation."""
        norm_doc = document.lower()

        translator = str.maketrans("", "", string.punctuation)
        norm_doc = norm_doc.translate(translator)
        return norm_doc


class CharacterNGramVectoriser(BaseEstimator, TransformerMixin):
    """Character N-Gram Transformer. Like a sliding window operation on the text. Code is compatible with sklearn pipelines."""
    def __init__(self, n_range=(2, 3)):
        self.n_range = n_range
        self.vocabulary = {}

    def fit(self, X, Y=None):
        self.vocabulary = {}

        for document in X:
            document = self.document_normalisation(document)
            n_grams = self.get_n_grams(document)

            for n_gram in n_grams:
                if n_gram not in self.vocabulary:
                    self.vocabulary[n_gram] = len(self.vocabulary)

        return self

    def transform(self, X):
        mat = lil_matrix((len(X), len(self.vocabulary)))

        for i, document in enumerate(X):
            document = self.document_normalisation(document)
            for n_gram in self.get_n_grams(document):
                if n_gram in self.vocabulary:
                    mat[i, self.vocabulary[n_gram]] += 1

        return mat.tocsr()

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


class BPETokeniserAdapter(BaseEstimator, TransformerMixin):
    """
    Adapt BPE tokeniser to ingest pandas data format.
    """
    def __init__(self, vocab_size=300):
        self.vocab_size = vocab_size
    def fit(self, X, y=None):
        temp_jsonl = self.__create_temp_jsonl(X)
        self.bpe_ = BPE(temp_jsonl)
        self.bpe_.train(vocab_size=self.vocab_size, cache_trained_bpe=False)
        os.unlink(temp_jsonl)

        return self

    def __create_temp_jsonl(self, X):
        """
        Create a temporary jsonl file for bpe.py to read

        Returns:
        tempfile
        """
        temp_jsonl = tempfile.NamedTemporaryFile(mode="w", suffix="jsonl", delete=False)

        with open(temp_jsonl.name, "w") as f:
            for sentence in X:
                json.dump({"text": sentence}, f)
                f.write("\n")
        return temp_jsonl.name


    def transform(self, X):
        temp_jsonl = self.__create_temp_jsonl(X)

        return self.bpe_.encode(temp_jsonl, "text").strip().split("\n")


if __name__ == "__main__":
    main()
