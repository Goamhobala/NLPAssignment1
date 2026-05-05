from bpe import BPE
import numpy as np
from pathlib import Path
from main import DataLoader, BagOfWordsVectoriser

def main():
    # test_vocab()
    test_naive_bayes()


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