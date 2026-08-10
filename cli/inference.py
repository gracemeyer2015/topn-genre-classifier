import torch
from build_dataset import GENRES
from evaluate.song_level import build_model_from_config
from pathlib import Path

CHECKPOINT_PATH = "experiments/dr0.25-wd1e-4-bnT-200ep/20260803-164349_final/checkpoint.pt"


def load_model(checkpoint_path):
    """
    Load the model and its state dictionary from specified checkpoint path,
    reading the checkpoint's config.json to build the right architecture
    (dropout_rate, use_batchnorm)

    Args:
        checkpoint_path (str): Path to the checkpoint.pt file
            The checkpoint's config is found within the same folder

    Returns: Tuple containing:
        model: The loaded model with the state dictionary applied.
        label_mapping: A dictionary mapping class indices to genre labels.
    """
    config_path = Path(checkpoint_path).parent/"config.json"
    model = build_model_from_config(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    index_to_genre = {i: genre for i, genre in enumerate(GENRES)}

    return model, index_to_genre


def predict_genre(model, tensors, label_mapping, top_n=5):
    """
    Uses the model to predict the genre of a preprocessed audio tensor and
    returns printed top-n closest music genre matches ranked by confidence.

    Args:
        model: The model and its state dictionary.
        tensor: The preprocessed audio tensor.
        label_mapping: A dictionary mapping class indices to genre labels.
        top_n (int): The number of top genre matches to return (default: 5).

    Returns:
        None: Prints the top-n closest music genre matches ranked by confidence.
    """
    all_probabilities = []
    for tensor in tensors:
        output = model(tensor)
        # convert to probabilites
        probabilities = torch.softmax(output, dim=1)
        all_probabilities.append(probabilities)

    stacked = torch.stack(all_probabilities)
    avg_probabilities = stacked.mean(dim=0)

    top_prob, top_indices = torch.topk(avg_probabilities, top_n)

    results = []
    for i in range(len(top_prob[0])):
        prob = top_prob[0][i].item()
        indx = top_indices[0][i].item()
        genre = label_mapping[indx]

        results.append((genre, prob*100))

    return results
