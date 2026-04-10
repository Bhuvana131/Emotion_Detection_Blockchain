
"""
fusion.py
=========
Score-level fusion: combines image CNN and audio LSTM confidences
into a single emotion prediction.
"""

import numpy as np
from config import EMOTIONS, FUSION_IMAGE_WEIGHT, FUSION_AUDIO_WEIGHT


def fuse_predictions(image_conf: dict, audio_conf: dict,
                     img_weight: float = FUSION_IMAGE_WEIGHT,
                     aud_weight: float = FUSION_AUDIO_WEIGHT) -> dict:
    """
    Weighted average fusion of two confidence dicts.

    Parameters
    ----------
    image_conf : dict  {emotion: confidence_0_to_100}
    audio_conf : dict  {emotion: confidence_0_to_100}

    Returns
    -------
    dict with keys: emotion, confidence, all_scores, input_type
    """
    # Normalise weights
    total = img_weight + aud_weight
    w_img = img_weight / total
    w_aud = aud_weight / total

    fused = {}
    for e in EMOTIONS:
        fused[e] = round(
            w_img * image_conf.get(e, 0.0) +
            w_aud * audio_conf.get(e, 0.0),
            2
        )

    best_emotion = max(fused, key=fused.get)
    return {
        "emotion":    best_emotion,
        "confidence": fused[best_emotion],
        "all_scores": fused,
        "input_type": "both",
    }


def single_modality_result(conf_dict: dict, modality: str) -> dict:
    """
    Wraps a single-modality confidence dict into the standard result format.
    modality: 'image' or 'audio'
    """
    best_emotion = max(conf_dict, key=conf_dict.get)
    return {
        "emotion":    best_emotion,
        "confidence": conf_dict[best_emotion],
        "all_scores": conf_dict,
        "input_type": f"{modality}_only",
    }