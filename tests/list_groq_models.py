
from groq import Groq
from app.config import GROQ_API_KEY


def main():
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    client = Groq(api_key=GROQ_API_KEY)
    models = client.models.list()

    print("Models available to your Groq API key:\n")

    for model in models.data:
        if getattr(model, "active", False):
            print(model.id)


if __name__ == "__main__":
    main()