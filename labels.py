CLASS_NAMES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")

CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}

CLASS_DISPLAY_NAMES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}
