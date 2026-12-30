from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer

dataset = load_dataset(
    "mteb/HateSpeechPortugueseClassification",
    split="train"
)

textos = dataset["text"]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(textos)
dim = X.shape[1]

print(f"Dim: {dim}")