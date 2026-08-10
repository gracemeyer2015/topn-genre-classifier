from collections import Counter
from cli.inference import load_model
from evaluate.metrics import confusion_matrix, per_genre, top_k_accuracy
from evaluate.visualize import plot_confusion_matrix, plot_per_genre_accuracy
from build_dataset import GENRES
from evaluate.song_level import (
    aggregate_song_probabilities, song_level_true_labels, run_model_on_split,
    segment_level_accuracy, song_level_accuracy
)


CHECKPOINT_PATH = "experiments/dr0.25-wd1e-4-bnT-200ep/20260803-164349_final/checkpoint.pt"
TEST_DATA_PATH = "data/processed/test.npz"
TOP_K = 2


def main():
    model, label_mapping = load_model(CHECKPOINT_PATH)

    # Run model over test set once used for segment and song level
    probabilities, y, song_id = run_model_on_split(model, TEST_DATA_PATH)

    # genre_accuracy matrix_dict still use genre strings
    predicted_indices = probabilities.argmax(axis=1)
    true_labels = [GENRES[i] for i in y]
    predicted_labels = [GENRES[i] for i in predicted_indices]

    print(f"Total Segments Evaluated: {len(true_labels)}")
    print(f"Test Set Genre Distribution: {Counter(true_labels)}")

    seg_accuracy = segment_level_accuracy(probabilities, y)
    genre_accuracy = per_genre(true_labels, predicted_labels)
    matrix_dict = confusion_matrix(true_labels, predicted_labels)

    print(f"Segment-Level Accuracy: {seg_accuracy:.4f}")
    print(f"Segment-Level Per-Genre Accuracy: {genre_accuracy}")

    plot_confusion_matrix(
            matrix_dict, title="Genre Confusion Matrix Segment-Level",
            output_path="docs/figures/confusion_matrix.png"
    )
    plot_per_genre_accuracy(
        genre_accuracy, title="Segment-Level Per Genre Accuracy",
        output_path="docs/figures/per_genre_accuracy.png"
    )

    # Song-level Evaluation
    _, avg_probs = aggregate_song_probabilities(probabilities, song_id)
    _, true_label_indices = song_level_true_labels(y, song_id)
    predicted_song_indices = avg_probs.argmax(axis=1)

    # still need genre string for per_genre and confusion_matrix
    song_true_labels = [GENRES[i] for i in true_label_indices]
    song_pred_labels = [GENRES[i] for i in predicted_song_indices]

    song_accuracy, _ = song_level_accuracy(probabilities, y, song_id)
    song_genre_accuracy = per_genre(song_true_labels, song_pred_labels)
    song_matrix_dict = confusion_matrix(song_true_labels, song_pred_labels)

    print(f"Song-Level Accuracy: {song_accuracy:.4f}")
    print(f"Song-Level Per-Genre Accuracy: {song_genre_accuracy}")

    plot_confusion_matrix(
        song_matrix_dict, title="Genre Confusion Matrix Song-Level",
        output_path="docs/figures/song_level_confusion_matrix.png"
    )
    plot_per_genre_accuracy(
        song_genre_accuracy, title="Song-Level Per Genre Accuracy",
        output_path="docs/figures/song_level_per_genre_accuracy.png"
    )

    # Comparison
    top_k_song = top_k_accuracy(avg_probs, true_label_indices, k=TOP_K)
    top_k_segment = top_k_accuracy(probabilities, y, k=TOP_K)

    print(f"Top-{TOP_K} Accuracy Song-Level: {top_k_song:.4f}")
    print(f"Top-{TOP_K} Accuracy Segment-Level: {top_k_segment:.4f}")
    print(f"Segment-Level Accuracy: {seg_accuracy:.4f}")
    print(f"Song-Level Accuracy: {song_accuracy:.4f}")
    print(f"Difference: {song_accuracy - seg_accuracy:+.4f}")


if __name__ == "__main__":
    main()
