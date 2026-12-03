"""Train and evaluate an SVM classifier on scikit-learn's Iris dataset."""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\\nClassification report:")
    print(classification_report(y_test, predictions, target_names=iris.target_names))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=iris.target_names, cmap="Blues"
    )
    plt.title("Iris Species Classification - Confusion Matrix")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
