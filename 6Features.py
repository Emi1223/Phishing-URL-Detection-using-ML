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
    return diccio

url_characteristics = ((urls.apply(url_charact)).tolist())
url_dataframe = pd.DataFrame(url_characteristics)
url_dataframe_6f = pd.concat([url_dataframe, datos["label"]], axis=1)
url_dataframe_6f = url_dataframe_6f.drop_duplicates(subset=["Original_URL:"])
url_dataframe_6f = url_dataframe_6f.reset_index(drop=True)
