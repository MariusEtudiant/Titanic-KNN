# Titanic: k-nearest neighbours written with NumPy

First practical of a Python for AI course (Bachelor's degree in AI, Université Côte d'Azur, 2024). The goal was to explore the Titanic passenger data with pandas, then code a k-nearest neighbours classifier without a machine learning library.

## What the code does

- `main.py` answers the exploration questions (size, columns, highest fare, passengers over 60, survival rate by sex and class), then prepares the data: sex and port of embarkation encoded as integers, missing ages replaced by the mean, name, ticket, cabin and id dropped.
- The first 80% of rows are used for training and the last 20% for testing, without shuffling.
- `KNN.py` implements the classifier: Euclidean distance to every training passenger, majority vote among the k nearest.
- Accuracy is printed for k = 2, 5, 10 and 20.

The features are not scaled, so the fare and the age dominate the distance. Scaling them, and a shuffled or cross-validated split, would be the next steps.

## Run

```bash
pip install pandas numpy
python main.py
```

The script expects `data/titanic/train.csv`, the training file of the [course repository](https://gitlab.inria.fr/chxu/python-pour-ia-2024/-/tree/main/Python_pandas_numpy?ref_type=heads), which is not included here.
