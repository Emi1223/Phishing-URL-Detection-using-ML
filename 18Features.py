
import argparse
from pathlib import Path
import pandas as pd
import tldextract as tld
import ipaddress
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "processed_data" / "processed_18_features.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Path to PhiUSIIL dataset (.zip or .csv)")
args = parser.parse_args()

datos = pd.read_csv(args.input)
urls = datos["URL"]

def url_final_clean(url):
    Characteristics = {}
    Characteristics["URL_Length:"] = len(url)
    puntos = url.count(".")
    diagonales = url.count("/")
    guiones = url.count("-")
    interrog = url.count("?")
    arroba = url.count("@")
    Characteristics["At_Symbol_Count:"] = arroba
    Characteristics["Slash_Count:"] = diagonales
    Characteristics["Hyphen_Count:"] = guiones
    Characteristics["Question_Mark_Count:"] = interrog
    Characteristics["Dot_Count:"] = puntos
    Characteristics["Original_URL:"] = url

    parsed = urlparse(url)
    if parsed.scheme == "https":
        Characteristics["Is_HTTPS:"] = 1
    else:
        Characteristics["Is_HTTPS:"] = 0

    try:
        ipaddress.ip_address(parsed.hostname)
        Characteristics["Has_IP:"] = 1
    except ValueError:
        Characteristics["Has_IP:"] = 0

    if parsed.hostname is None:
        Characteristics["Host_Length:"] = 0
    else:
        Characteristics["Host_Length:"] = len(parsed.hostname)

    try:
        port = parsed.port
        Characteristics["Has_Port:"] = int(port is not None)
    except ValueError:
        Characteristics["Has_Port:"] = 0

    partes = [p for p in parsed.path.strip("/").split("/") if p]
    Characteristics["Directory_Count:"] = len(partes)
    Characteristics["Path_Length:"] = len(parsed.path)
    Characteristics["Query_Length:"] = len(parsed.query)

    params = parse_qs(parsed.query)
    Characteristics["Parameter_Count:"] = len(params)
    Characteristics["Total_Parameters:"] = sum(len(v) for v in params.values())

    extraction = tld.extract(str(url))
    Characteristics["Suffix_Length:"] = len(extraction.suffix)

    if extraction.subdomain == "":
        Characteristics["Subdomain_Count:"] = 0
    else:
        Characteristics["Subdomain_Count:"] = len(extraction.subdomain.split("."))

    Characteristics["Domain_Length:"] = len(extraction.domain)
    return Characteristics

URL_DataSet_Clean = urls.apply(url_final_clean).tolist()
URL_DataSet = pd.DataFrame(URL_DataSet_Clean)
URL_DataSet = pd.concat([URL_DataSet, datos["label"]], axis=1)
URL_DataSet = URL_DataSet.drop_duplicates(subset=["Original_URL:"])
URL_DataSet = URL_DataSet.reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
URL_DataSet.to_csv(OUTPUT_PATH, index=False)

print(f"Dataset saved to: {OUTPUT_PATH}")
print(f"Total records: {len(URL_DataSet)}")

