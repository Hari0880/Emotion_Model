"""Example usage of the Emotion Model."""

from emotion_model import EmotionModel


def main():
    # Load the model (downloads on first run)
    model = EmotionModel()

    # Single prediction - get just the top emotion
    text = "I'm so happy we finally got the project approved!"
    emotion = model.get_emotion(text)
    print(f"'{text}'")
    print(f"→ Emotion: {emotion}\n")

    # Single prediction - get top 3 emotions with scores
    text = "This is terrifying, I can't believe what happened"
    emotions = model.predict(text, top_k=3)
    print(f"'{text}'")
    print("Top 3 emotions:")
    for e in emotions:
        print(f"  - {e['label']}: {e['score']:.2%}")
    print()

    # Batch prediction
    texts = [
        "What an amazing day!",
        "I'm really angry about this situation.",
        "The news made me sad.",
    ]
    results = model.predict_batch(texts, top_k=1)
    print("Batch predictions:")
    for t, r in zip(texts, results):
        print(f"  '{t}' → {r[0]['label']}")


if __name__ == "__main__":
    main()
