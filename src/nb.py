from bpe import BPE
import numpy as np
from pathlib import Path
from main import DataLoader, BagOfWordsVectoriser

def main():
    # test_vocab()
    # test_naive_bayes()
    naive_bayes_hyperparameter()

def naive_bayes_hyperparameter():
    """
    Best Validation Accuracy : 0.9094
    Best k (BPE merges)      : 1500
    Best alpha (smoothing)   : 0.1
    """
    dl = DataLoader("orm")

    # hyperparameter grid
    k_values = [100, 200, 300, 500, 750, 1000, 1500, 2000]
    alpha_values = [0.001, 0.01, 0.1, 0.5, 0.75, 1.0, 2.5, 5.0]

    # store the best performing model
    best_val_accuracy = -1.0
    best_params = {"k": None, "alpha": None}

    print("Naive BayesHyperparameter Search")

    for k in k_values:
        print(f"\nBPE Vocab Size = {k} ")

        dl.init_bpe_encoded_data(vocab_size=k)
        train = dl.load_bpe_encoded_data(feature_set="train")
        val = dl.load_bpe_encoded_data(feature_set="dev")

        bagofwordsvec = BagOfWordsVectoriser(normalise=False)
        bagofwordsvec.fit(train["text"], train["intent"])

        X_train = bagofwordsvec.transform(train["text"])
        Y_train = bagofwordsvec.transform_y(train["intent"])

        X_val = bagofwordsvec.transform(val["text"])
        Y_val = bagofwordsvec.transform_y(val["intent"])

        for alpha in alpha_values:
            nb = NaiveBayes(alpha=alpha)
            nb.fit(X_train, Y_train)

            train_acc = nb.score(X_train, Y_train)
            val_acc = nb.score(X_val, Y_val)

            print(f"\tAlpha: {alpha:<5} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                best_params = {"k": k, "alpha": alpha}

    print()
    print(f"Best Validation Accuracy : {best_val_accuracy:.4f}")
    print(f"Best k (BPE merges)      : {best_params['k']}")
    print(f"Best alpha (smoothing)   : {best_params['alpha']}")

    return best_params, best_val_accuracy

def test_naive_bayes():
    dl = DataLoader("orm")
    dl.init_bpe_encoded_data(vocab_size=3000)
    train = dl.load_bpe_encoded_data(feature_set="train")

    # numeric representation
    bagofwordsvec = BagOfWordsVectoriser(normalise=False)
    bagofwordsvec.fit(train["text"], train["intent"])
    X = bagofwordsvec.transform(train["text"])
    Y = bagofwordsvec.transform_y(train["intent"])

    nb = NaiveBayes(alpha=1.0)
    nb.fit(X, Y)

    print(len(X[0]))
    print(nb.classes)
    print(nb.alpha)
    print(len(nb.log_priors))
    print(len(nb.log_likelihoods[0]))
    print("Training accuracy:", nb.score(X, Y))

    val = dl.load_bpe_encoded_data(feature_set="dev")
    X_val = bagofwordsvec.transform(val["text"])
    Y_val = bagofwordsvec.transform_y(val["intent"])
    print("Validation accuracy:", nb.score(X_val, Y_val))


def test_vocab():
    dl = DataLoader("xho")
    dl.init_bpe_encoded_data(vocab_size=100)
    train = dl.load_bpe_encoded_data(feature_set="train")

    bagofwordsvec = BagOfWordsVectoriser(normalise=False)
    bagofwordsvec.fit(train["text"], train["intent"])

    print(train.head())

    bow_vocab_set = set(bagofwordsvec.vocabulary.keys())
    bpe_vocab_set = dl.bpe_tokeniser.vocab

    if bpe_vocab_set == bow_vocab_set:
        print("Vocabularies are identical in content")
    else:
        print("Different")
        print("In BPE but not BoW:", bpe_vocab_set - bow_vocab_set)
        print("In BoW but not BPE:", bow_vocab_set - bpe_vocab_set)


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = None
        self.log_priors = None
        self.log_likelihoods = None

    def fit(self, X, Y):
        Y = np.array(Y)

        # init
        self.classes = np.unique(Y)
        n_classes = len(self.classes)
        n_samples, n_features = X.shape
        self.log_priors = np.zeros(n_classes)
        self.log_likelihoods = np.zeros((n_classes, n_features))

        for idx, c in enumerate(self.classes):
            # calculate priors
            # P(c) = N_c / N_total
            X_c = X[Y == c]
            prior = X_c.shape[0] / n_samples
            self.log_priors[idx] = np.log(prior)

            # calculate log likelihoods
            # count(w, c)
            feature_counts_c = np.sum(X_c, axis=0)
            # total words in class c
            total_count_c = np.sum(feature_counts_c)

            # laplace smoothing
            # P(w|c) = (count(w,c) + alpha) / (count(c) + alpha * |V|)
            smoothed_counts = feature_counts_c + self.alpha
            smoothed_total = total_count_c + (self.alpha * n_features)

            # store token likelihoods for each class as a row
            self.log_likelihoods[idx, :] = np.log(smoothed_counts / smoothed_total)


    def predict(self, X):
        if self.log_priors is None or self.log_likelihoods is None or self.classes is None:
            raise ValueError("Model has not been fitted yet.")

        # calculate log posterior for all classes
        # argmax( log P(c) + sum(X_i * log P(w_i|c)) )
        log_posteriors = self.log_priors + (X @ self.log_likelihoods.T)
        best_class_indices = np.argmax(log_posteriors, axis=1)

        return self.classes[best_class_indices]

    def score(self, X, Y):
        predictions = self.predict(X)
        return np.mean(predictions == Y)

if __name__ == "__main__":
    main()