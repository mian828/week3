
import re
import string

# A compact built-in stop-word list keeps the project runnable without downloads.
STOP_WORDS = set("""
a an the and or but if while with to of for in on at by from is are was were be been being
this that these those it its i me my we our you your he she they them their as very really
""".split())

def clean_text(text):
    """Lowercase text, remove punctuation, normalize spaces, and remove stop words."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = re.findall(r"\b[a-z]+\b", text)  # tokenization
    tokens = [word for word in tokens if word not in STOP_WORDS]
    return " ".join(tokens)
