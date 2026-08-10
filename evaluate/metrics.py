from sklearn.metrics import accuracy_score, classification_report
import numpy as np
# I imported sklearn for my own veridication testing of my metrics which
# ends up only being used in main function for this file


def accuracy(true_labels, predicted_labels):
    """
    Compares each predicted genre label with the corresponding true
    genre label and returns the proportion of correct predictions. Refactored
    to work for either segment or song level data or genre-index arrays
    instead of name strings, this is dependent on what the caller passes
    as an argument

    Args:
        true_label (list[str]) or array-like: the actual genres from the
        test data
        predicted_labels (list[str]) or array-like: the genres predicted
        by the model

    Returns:
        accuracy (float): The overall accuracy, the number of correct
        predictions divided by the total number of predictions
        range 0.0-1.0
    Raises:
        ValueError: if true_labels and predicted_labels have different lengths
            a more specific error is raised must describe the same examples
            and prints the length differences
        ValueError: checks for if there are zero examples passed in from
        true_labels
    """
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)
    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            f"true label has {len(true_labels)}"
            f"Predicted labels has {len(predicted_labels)}"
            "Must describe the same examples "
        )
    if len(true_labels) == 0:
        raise ValueError("Accuracy got zero examples")
    return float((true_labels == predicted_labels).mean())


def per_genre(true_labels, predicted_labels):
    """
    Calculates the accuracy of classification per each genre

    Compares the predicted genre labels with true genre labels
    computes the accuracy for each genre independently

    Args:
        true_label (list[str]): the actual genres from the test data
        predicted_labels (list[str]): the genres predicted by the model

    Returns:
        per_genre_accuracy (dict[str, float]): maps each genre label to
        its accuracy correct predictions / total predictions for that
        genre, range 0.0-1.0
    """
    genre_counts = {}
    per_genre_accuracy = {}

    for i in range(len(true_labels)):
        genre = true_labels[i]
        if genre not in genre_counts:
            genre_counts[genre] = {"total": 0, "correct": 0}
        if genre == predicted_labels[i]:
            genre_counts[genre]["correct"] += 1

        genre_counts[genre]["total"] += 1

    for genre in genre_counts:
        total = genre_counts[genre]["total"]
        correct = genre_counts[genre]["correct"]

        accuracy = (correct/total)
        per_genre_accuracy[genre] = accuracy

    return per_genre_accuracy


def confusion_matrix(true_labels, predicted_labels):
    """
    Builds a confusion matrix comparing true vs.
    predicted genre labels

    For every prediction, counts number of times
    the classified predicted genre matches the
    true genre label

    Args:
        true_label (list[str]): the actual genres from the test data
        predicted_labels (list[str]): the genres predicted by the model

    Returns:
        confusion_matrix (dict[str, dict[str, int]]): A nested dict
        the outer dict key gives the segments true genre label, and the
        inner dict maps each predicted genre to the number of times that
        genre was predicted. This gives the genre mix-ups at the segment
        level
    """
    confusion_matrix = {}

    for i in range(len(true_labels)):
        genre = true_labels[i]
        predicted = predicted_labels[i]
        if genre not in confusion_matrix:
            confusion_matrix[genre] = {}
        if predicted not in confusion_matrix[genre]:
            confusion_matrix[genre][predicted] = 1
        else:
            confusion_matrix[genre][predicted] += 1

    return confusion_matrix


def top_k_accuracy(probabilities, true_label_indices, k=2):
    """
    Fraction of examples where the true label is given in
    the top-k highest probability predictions

    Args:
        probabilties: numpy array shape (N, 10) N = # segments, 10 = # genres
        true_label_indices: array shape (N) gives the true genre index
        k: int the number of top predictions

    Returns:
        Float fraction of the number of segments or songs that had the
        true label within their top k predictions
    Raises:
        ValueError: if there are not any examples found in probabilites, array
        has no rows
        ValueError: if k is greater than the number of genre classes in
        probabilities
    """
    # turn into nparray to call shape for error handling
    probabilities = np.asanyarray(probabilities)
    true_label_indices = np.asanyarray(true_label_indices)

    if probabilities.shape[0] == 0:
        raise ValueError("No example segments are given, accuracy is undefined")
    if k > probabilities.shape[1]:
        raise ValueError(f"k = {k} is greater than total number of classes(genres) ="
                         f" {probabilities.shape[1]}")
    sorted_indices = np.argsort(probabilities, axis=1)
    top_k_indices = sorted_indices[:, -k:]

    return float(np.any(true_label_indices[:, None] == top_k_indices, axis=1).mean())


def main():
    """
    Gives a manual test of the metrics functions using fake labels,
    separate from any given model predictions or test data
    """
    true_labels = ["rock", "jazz", "rock", "pop", "jazz", "rock"]
    predicted_labels = ["rock", "jazz", "pop", "pop", "rock", "rock"]

    my_accuracy = accuracy(true_labels, predicted_labels)
    print(f"My accuracy: {my_accuracy}")

    sk_accuracy = accuracy_score(true_labels, predicted_labels)
    print(f"Sklearn accuracy: {sk_accuracy}")

    print(classification_report(true_labels, predicted_labels))

    print("Per-genre accuracy:", per_genre(true_labels, predicted_labels))
    print("confusion matrix", confusion_matrix(true_labels, predicted_labels))


if __name__ == "__main__":
    main()
