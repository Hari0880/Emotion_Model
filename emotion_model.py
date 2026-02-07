"""
Emotion Model - Predict emotions from text using a pre-trained transformer.
Supports: anger, disgust, fear, joy, neutral, sadness, surprise
"""

from __future__ import annotations

from typing import Optional

from transformers import pipeline

from text_preprocess import preprocess


class EmotionModel:
    """Predict emotions from English text using DistilRoBERTa fine-tuned for emotion classification."""

    EMOTION_LABELS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")

    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"):
        """Load the emotion classification model."""
        self.classifier = pipeline(
            "text-classification",
            model=model_name,
            return_all_scores=True,
        )

    def predict(self, text: str, top_k: Optional[int] = 1) -> list:
        """
        Predict emotion(s) from a single text.

        Args:
            text: Input text to classify
            top_k: Number of top emotions to return (None = all scores)

        Returns:
            List of {"label": emotion, "score": probability}
        """
        if not text or not text.strip():
            return [{"label": "neutral", "score": 0.0}]

        cleaned = preprocess(text.strip())
        result = self.classifier(cleaned if cleaned else text.strip())[0]
        if top_k:
            result = sorted(result, key=lambda x: x["score"], reverse=True)[:top_k]
        return result

    def predict_batch(self, texts: list, top_k: Optional[int] = 1) -> list:
        """
        Predict emotions for multiple texts.

        Args:
            texts: List of input texts
            top_k: Number of top emotions per text (None = all scores)

        Returns:
            List of results, one per input text
        """
        if not texts:
            return []
        inputs = []
        for t in texts:
            s = t.strip() if t else ""
            cleaned = preprocess(s) if s else ""
            inputs.append(cleaned if cleaned else s)
        results = self.classifier(inputs)
        if top_k:
            results = [
                sorted(r, key=lambda x: x["score"], reverse=True)[:top_k]
                for r in results
            ]
        return results

    def get_emotion(self, text: str) -> str:
        """Return only the top predicted emotion label."""
        pred = self.predict(text, top_k=1)
        return pred[0]["label"] if pred else "neutral"


def main():
    """Interactive CLI for emotion detection."""
    print("Loading emotion model...")
    model = EmotionModel()

    print("\nEmotion Model Ready! (anger, disgust, fear, joy, neutral, sadness, surprise)")
    print("Enter text to predict emotion. Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            text = input("Text: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            break

        result = model.predict(text, top_k=3)
        print("Emotions:", result)
        print(f"→ Top: {result[0]['label']} ({result[0]['score']:.2%})\n")


if __name__ == "__main__":
    main()
