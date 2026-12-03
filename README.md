# Iris Flower Classification

A beginner-friendly machine learning project that predicts the species of an iris flower from four measurements: sepal length, sepal width, petal length, and petal width.

## Project overview

This project trains a Support Vector Machine (SVM) classifier using the classic Iris dataset. The repository includes a standalone Python script that can run without downloading a separate CSV file.

### Features
- Loads the Iris dataset from scikit-learn
- Splits data into training and testing sets
- Scales features with StandardScaler
- Trains an SVM classification model
- Reports accuracy and a classification report
- Displays a confusion matrix

## Technologies
- Python
- scikit-learn
- Matplotlib

## Getting started

1. Clone the repository:
   ```bash
   git clone https://github.com/umershahid8901-sup/iris-flower-classification.git
   cd iris-flower-classification
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the classifier:
   ```bash
   python iris_classifier.py
   ```

The script uses scikit-learn's built-in Iris dataset, so no separate CSV download is required.

## Original notebook dataset note

The original notebook in the supplied project archive reads a file named `IRIS.csv`. That CSV is not included in the archive or this repository. The standalone script avoids this issue by loading the equivalent built-in Iris dataset provided by scikit-learn.

If you choose to run the original notebook, place an `IRIS.csv` file in the notebook's working directory with these columns:
- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`
- `species`

## Model evaluation

The script uses an SVM classifier with a stratified 80/20 train-test split. It prints evaluation metrics when run; no benchmark score is claimed in advance.

## License

See [LICENSE](LICENSE).
