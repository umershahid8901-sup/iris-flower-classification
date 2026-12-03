# Iris Flower Classification

A beginner-friendly machine learning project that predicts the species of an iris flower from four measurements: sepal length, sepal width, petal length, and petal width.

## Project overview

This project trains a Support Vector Machine (SVM) classifier using the classic Iris dataset. It includes a reproducible Python script and a Jupyter notebook from the original project.

### Features
- Loads the Iris dataset
- Splits data into training and testing sets
- Trains an SVM classification model
- Reports accuracy and a classification report
- Displays a confusion matrix

## Technologies
- Python
- pandas
- scikit-learn
- Matplotlib
- Jupyter Notebook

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

3. Run the standalone script:
   ```bash
   python iris_classifier.py
   ```

The script uses scikit-learn's built-in Iris dataset, so no separate CSV download is required.

## Jupyter notebook

The original `Iris Flower.ipynb` notebook expects a file named `IRIS.csv` in the notebook's working directory. The CSV is not included in this repository. The standalone `iris_classifier.py` script is the easiest way to run the project without that file.

Expected CSV columns:
- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`
- `species`

## Model

The script uses an SVM classifier with a stratified 80/20 train-test split. Metrics are calculated when you run the script; no benchmark score is claimed here.

## License

See [LICENSE](LICENSE).
