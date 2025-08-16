
import requests

# Replace with your Render deployment URL (no trailing slash)
BASE_URL = "https://<your-render-url>.onrender.com"

def main():
    print("Choose language: Kannada or English")
    lang_choice = input("Language: ").strip().lower()

    if lang_choice not in ["kannada", "english"]:
        print("❌ Invalid choice. Please enter 'Kannada' or 'English'.")
        return

    sentence1 = input("Enter first sentence: ").strip()
    sentence2 = input("Enter second sentence: ").strip()

    endpoint = f"/similarity/{lang_choice}" if lang_choice in ["kannada", "english"] else "/similarity"
    url = f"{BASE_URL}{endpoint}"

    payload = {
        "text1": sentence1,
        "text2": sentence2
    }

    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            similarity = response.json().get("similarity")
            print("\n✅ Result:")
            print(f"Language: {lang_choice.capitalize()}")
            print(f"Text1: {sentence1}")
            print(f"Text2: {sentence2}")
            print(f"Similarity Score: {similarity}")
        else:
            print(f"❌ API Error [{response.status_code}]: {response.text}")
    except Exception as e:
        print("❌ Request failed:", str(e))

if __name__ == "__main__":
    main()
