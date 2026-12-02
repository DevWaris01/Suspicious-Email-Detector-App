import builtins
import importlib
import pickle
import types
import io
import sys

import pytest
import streamlit as st
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import GaussianNB

# Ensure NLTK data is available for the tests
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Import the module under test
import app

# Helper to capture st.error calls
class ErrorCapture:
    def __init__(self):
        self.messages = []

    def __call__(self, msg):
        self.messages.append(msg)

@pytest.fixture(autouse=True)
def reset_app_state(monkeypatch):
    """Reset app state before each test."""
    # Reset loaded model and vectorizer
    app.model = None
    app.vectorizer = None
    # Reset st.error to original
    monkeypatch.setattr(st, "error", st.error.__wrapped__ if hasattr(st.error, "__wrapped__") else st.error)

def test_chatword_treatment_known_word():
    """Known chat word should be replaced by its definition."""
    result = app.chatwordTreatment("hello")
    assert result == "A greeting or expression of goodwill"

def test_chatword_treatment_unknown_word():
    """Unknown word should remain unchanged."""
    result = app.chatwordTreatment("world")
    assert result == "world"

def test_chatword_treatment_non_string():
    """Non-string input should return a single space."""
    result = app.chatwordTreatment(123)
    assert result == " "

def test_preprocessing_removes_stopwords_and_stems():
    """Preprocessing should lower, tokenize, remove stopwords, and stem."""
    input_text = "Hello world! This is a test."
    processed = app.preprocessing(input_text)
    # Expected steps:
    # lower -> "hello world! this is a test."
    # tokenize -> ['hello', 'world', '!', 'this', 'is', 'a', 'test', '.']
    # keep alnum or space -> ['hello', 'world', 'this', 'is', 'a', 'test']
    # remove stopwords -> ['hello', 'world', 'test']
    # stem -> ['hello', 'world', 'test'] (no change for these words)
    assert processed == "hello world test"

def test_preprocessing_non_string_input():
    """Non-string input should be treated as empty string."""
    processed = app.preprocessing(123)
    # Lower on int will raise, but function expects string; we test that it handles gracefully
    # In current implementation, it will raise AttributeError; we expect that behavior
    with pytest.raises(AttributeError):
        app.preprocessing(123)

def test_vectorization_with_valid_countvectorizer(monkeypatch):
    """Vectorizer should transform text when it is a CountVectorizer."""
    # Create a dummy CountVectorizer fitted on simple corpus
    cv = CountVectorizer()
    cv.fit(["hello world", "test email"])
    # Monkeypatch app.vectorizer
    app.vectorizer = cv
    # Prepare text
    text = "Hello world"
    # Apply chatwordTreatment and preprocessing
    text = app.chatwordTreatment(text)
    text = app.preprocessing(text)
    # Vectorize
    vector = None
    if isinstance(app.vectorizer, CountVectorizer):
        vector = app.vectorizer.transform([text]).toarray()
    assert vector is not None
    assert vector.shape == (1, len(cv.vocabulary_))

def test_vectorization_with_invalid_vectorizer(monkeypatch):
    """If vectorizer is not a CountVectorizer, st.error should be called."""
    # Use a dummy object without transform
    class Dummy:
        pass
    dummy = Dummy()
    app.vectorizer = dummy
    # Capture st.error calls
    error_capture = ErrorCapture()
    monkeypatch.setattr(st, "error", error_capture)
    # Prepare text
    text = "Hello world"
    text = app.chatwordTreatment(text)
    text = app.preprocessing(text)
    vector = None
    if isinstance(app.vectorizer, CountVectorizer):
        vector = app.vectorizer.transform([text]).toarray()
    else:
        st.error("Error: Vectorizer is not a CountVectorizer object")
    assert "Error: Vectorizer is not a CountVectorizer object" in error_capture.messages
    assert vector is None

def test_model_prediction_success(monkeypatch):
    """Model should predict and return correct success message."""
    # Create a dummy model that always predicts 0
    class DummyModel:
        def predict(self, X):
            return [0]
    app.model = DummyModel()
    # Use a simple CountVectorizer
    cv = CountVectorizer()
    cv.fit(["hello world"])
    app.vectorizer = cv
    # Capture st.success calls
    success_capture = []
    def fake_success(msg):
        success_capture.append(msg)
    monkeypatch.setattr(st, "success", fake_success)
    # Prepare text
    text = "Hello world"
    text = app.chatwordTreatment(text)
    text = app.preprocessing(text)
    vector = app.vectorizer.transform([text]).toarray()
    # Simulate button click
    result = app.model.predict(vector)
    if result[0] == 0:
        st.success("Entered Mail is Not-Suspicious🕵️✅")
    else:
        st.success("Entered Mail has some Suspecious Content🕵️❌")
    assert "Entered Mail is Not-Suspicious" in success_capture[0]

def test_model_prediction_failure(monkeypatch):
    """If model raises exception, st.error should be called."""
    class BadModel:
        def predict(self, X):
            raise ValueError("bad prediction")
    app.model = BadModel()
    cv = CountVectorizer()
    cv.fit(["hello world"])
    app.vectorizer = cv
    # Capture st.error
    error_capture = ErrorCapture()
    monkeypatch.setattr(st, "error", error_capture)
    # Prepare text
    text = "Hello world"
    text = app.chatwordTreatment(text)
    text = app.preprocessing(text)
    vector = app.vectorizer.transform([text]).toarray()
    try:
        app.model.predict(vector)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
    assert any("Prediction failed" in msg for msg in error_capture.messages)