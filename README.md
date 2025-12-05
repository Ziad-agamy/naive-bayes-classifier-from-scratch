# Naive Bayes Classifier from Scratch

A comprehensive implementation of a Naive Bayes Classifier from scratch using Python. This project demonstrates the fundamental concepts of probabilistic machine learning by categorizing news articles into five distinct topics: Sport, Business, Politics, Tech, and Entertainment.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Installation](#installation)
- [Implementation Details](#implementation-details)
    - [Preprocessing](#preprocessing)
    - [Training](#training)
    - [Prediction](#prediction)
- [Evaluation](#evaluation)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

The goal of this project is to build a text classification model without relying on high-level machine learning libraries like Scikit-learn for the core algorithm. By implementing Naive Bayes from scratch, we gain a deeper understanding of:
-   **Prior Probability**: The baseline probability of each class.
-   **Likelihood**: The probability of observing a word given a class.
-   **Laplace Smoothing**: Handling zero-frequency problems.
-   **Log-Probabilities**: Preventing numerical underflow.

The model achieves an impressive accuracy of **~99%** on the test set.

## Dataset

The project uses the **BBC News Dataset**, which consists of 2225 documents from the BBC news website corresponding to stories in five topical areas from 2004-2005.

-   **File**: `bbc-text.csv`
-   **Columns**:
    -   `text`: The content of the news article.
    -   `category`: The label of the article (Sport, Business, Politics, Tech, Entertainment).

## Features

-   **Custom Text Preprocessing**: Cleaning, tokenization, and stop-word removal.
-   **Multinomial Naive Bayes**: Implementation suitable for discrete counts (text data).
-   **Laplace Smoothing**: Robustness against unseen words.
-   **Log-Space Calculations**: Stability for long documents.
-   **Evaluation Metrics**: Confusion Matrix, Accuracy, Precision, Recall, and F1-Score.

## Installation

To run this project, you need Python installed along with the following libraries:

```bash
pip install numpy pandas matplotlib seaborn nltk
```

## Implementation Details

### Preprocessing
The `clean_text` function performs the following steps:
1.  **Lowercasing**: Converts all text to lowercase.
2.  **Noise Removal**: Removes URLs, email addresses, punctuation, and numbers.
3.  **Tokenization**: Splits text into individual words.
4.  **Stop Word Removal**: Filters out common English words (e.g., "the", "is") using NLTK.

### Training
The training process (`train_naive_bayes`) involves:
1.  **Vocabulary Creation**: Identifying all unique words in the training corpus.
2.  **Prior Probability ($P(c)$)**:
    $$P(c) = \frac{N_c}{N}$$
    Where $N_c$ is the number of documents in class $c$, and $N$ is the total number of documents.
3.  **Likelihood ($P(w|c)$)**:
    $$P(w|c) = \frac{count(w, c) + 1}{count(c) + V}$$
    Where $count(w, c)$ is the frequency of word $w$ in class $c$, $count(c)$ is the total word count in class $c$, and $V$ is the vocabulary size (Laplace smoothing).

### Prediction
For a new document, the model calculates the posterior probability for each class in log-space:
$$score_c = \log(P(c)) + \sum_{w \in doc} \log(P(w|c))$$
The class with the highest score is selected as the prediction.

## Evaluation

The model is evaluated on a test set (20% of the data).

-   **Accuracy**: ~99.21%
-   **Confusion Matrix**: Shows excellent separation between classes.
-   **Detailed Metrics**: High Precision, Recall, and F1-Score across all categories.

| Category      | Precision | Recall | F1-Score |
|---------------|-----------|--------|----------|
| Sport         | 1.00      | 0.97   | 0.98     |
| Tech          | 0.98      | 0.97   | 0.98     |
| Entertainment | 1.00      | 0.96   | 0.98     |
| Politics      | 0.99      | 0.97   | 0.98     |
| Business      | 0.99      | 0.97   | 0.98     |

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the [MIT License](LICENSE).
