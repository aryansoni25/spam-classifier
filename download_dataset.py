import pandas as pd
import urllib.request
import zipfile
import io

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

print("Downloading dataset...")

response = urllib.request.urlopen(URL)

with zipfile.ZipFile(io.BytesIO(response.read())) as archive:

    with archive.open("SMSSpamCollection") as file:

        df = pd.read_csv(
            file,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8"
        )

df.to_csv("data/spam.csv", index=False)

print("Dataset saved successfully!")
print("Shape:", df.shape)
print(df.head())

print("\nClass distribution:")
print(df["label"].value_counts())

