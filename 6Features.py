
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "processed_data" / "processed_6_features.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Path to PhiUSIIL dataset (.zip or .csv)")
args = parser.parse_args()

datos = pd.read_csv(args.input)
urls = datos["URL"]

def url_charact(url):
    dictionary = {}
    dictionary["URL_Length:"] = len(url)
    puntos = url.count(".")
    diagonales = url.count("/")
    guiones = url.count("-")
    interrog = url.count("?")
    arroba = url.count("@")

    dictionary["At_Symbol_Count:"] = arroba
    dictionary["Slash_Count:"] = diagonales
    dictionary["Hyphen_Count:"] = guiones
    dictionary["Question_Mark_Count:"] = interrog
    dictionary["Dot_Count:"] = puntos
    dictionary["Original_URL:"] = url
    return dictionary

url_characteristics = urls.apply(url_charact).tolist()
url_dataframe = pd.DataFrame(url_characteristics)
url_dataframe_6f = pd.concat([url_dataframe, datos["label"]], axis=1)
url_dataframe_6f = url_dataframe_6f.drop_duplicates(subset=["Original_URL:"])
url_dataframe_6f = url_dataframe_6f.reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
url_dataframe_6f.to_csv(OUTPUT_PATH, index=False)

print(f"Dataset saved to: {OUTPUT_PATH}")
print(f"Total records: {len(url_dataframe_6f)}")

