def url_charact(url):
    diccio = {}
    diccio["URL_Length:"] = len(url)
    puntos = url.count(".")
    diagonales = url.count("/")
    guiones = url.count("-")
    interrog = url.count("?")
    arroba = url.count("@")

    diccio["At_Symbol_Count:"] = arroba
    diccio["Slash_Count:"] = diagonales
    diccio["Hyphen_Count:"] = guiones
    diccio["Question_Mark_Count:"] = interrog
    diccio["Dot_Count:"] = puntos
    diccio["Original_URL:"] = url
    return diccio

url_characteristics = ((urls.apply(url_charact)).tolist())
url_dataframe = pd.DataFrame(url_characteristics)
url_dataframe2 = pd.concat([url_dataframe, datos["label"]], axis=1)
url_dataframe2 = url_dataframe2.drop_duplicates(subset=["Original_URL:"])
url_dataframe2 = url_dataframe2.reset_index(drop=True)
