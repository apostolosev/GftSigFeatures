import numpy as np
import argparse

from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold


from data import RandomGraphDataset, MUTAGDataset


# Create an argument parser to define the training parameters
def create_parser():
    parser = argparse.ArgumentParser(description="Signature SVM for graph classification")
    parser.add_argument("--dataset", type=str, default="MUTAG", help="Dataset to use (MUTAG or PROTEINS)")
    parser.add_argument("--sig_order", type=int, default=4, help="Order of the signature transform")
    parser.add_argument("--exclude_dc", action="store_true", help="Whether to exclude the DC component from the GFT")
    parser.add_argument("--C", type=float, default=0.001, help="Regularization parameter for the SVM")
    parser.add_argument("--max_iter", type=int, default=1000, help="Maximum number of iterations for the SVM")
    parser.add_argument("--tol", type=float, default=1e-4, help="Tolerance for the SVM optimization")
    return parser 


# Main function
def main():

    # Parse the command-line arguments
    parser = create_parser()
    args = parser.parse_args()

    # Load the dataset
    dataset = MUTAGDataset(name=args.dataset, sig_order=args.sig_order, exclude_dc=args.exclude_dc)
    X, y = dataset.load_data()

    # Do a ten-fold cross-validation using a linear SVM on the signature features
    accuracies = []
    skf = StratifiedKFold(n_splits=10, shuffle=True)
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        clf = make_pipeline(StandardScaler(), LinearSVC(C=args.C, max_iter=args.max_iter, loss="hinge", penalty="l2", tol=args.tol))
        score = clf.fit(X_train, y_train).score(X_train, y_train)
        score = clf.score(X_test, y_test)
        accuracies.append(score)
        print(f"Fold accuracy: {score:.4f}")

    # Print the average accuracy and standard deviation
    print(f"Average accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")



if __name__ == "__main__":
    main()