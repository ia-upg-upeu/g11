"""Dish classes of PeruFoodNet: folder name -> display name, and CLIP text prompts."""
import unicodedata

# Folder name in the original dataset -> name shown to the user (Spanish).
DISHES = {
    "Aguadito": "Aguadito",
    "Aji de Gallina": "Ají de gallina",
    "Anticuchos": "Anticuchos",
    "Arroz Chaufa": "Arroz chaufa",
    "Arroz Tapado": "Arroz tapado",
    "Arroz con Mariscos": "Arroz con mariscos",
    "Arroz con Pollo": "Arroz con pollo",
    "Bisteck a lo Pobre": "Bistec a lo pobre",
    "Caldo de Gallina": "Caldo de gallina",
    "Carapulcra": "Carapulcra",
    "Cau Cau": "Cau cau",
    "Causa Limeña": "Causa limeña",
    "Ceviche": "Ceviche",
    "Chanfainita": "Chanfainita",
    "Chicharron de Mariscos": "Chicharrón de mariscos",
    "Chicharron de cerdo": "Chicharrón de cerdo",
    "Choclo con Queso": "Choclo con queso",
    "Choritos a la Chalaca": "Choritos a la chalaca",
    "Escabeche": "Escabeche",
    "Frejoles": "Frejoles",
    "Humitas": "Humitas",
    "Lentejitas": "Lentejitas",
    "Locro": "Locro",
    "Lomo Saltado": "Lomo saltado",
    "Ocopa": "Ocopa",
    "Olluquito": "Olluquito",
    "Papa Rellena": "Papa rellena",
    "Papa a la Huancaina": "Papa a la huancaína",
    "Patasca": "Patasca",
    "Picante de cuy": "Picante de cuy",
    "Pollo a la Brasa": "Pollo a la brasa",
    "Pollo al horno con puré": "Pollo al horno con puré",
    "Pulpo al Olivo": "Pulpo al olivo",
    "Rocoto Relleno": "Rocoto relleno",
    "Sopa a la Minuta": "Sopa a la minuta",
    "Tacu Tacu": "Tacu tacu",
    "Tallarin Saltado": "Tallarín saltado",
    "Tallarines Rojos": "Tallarines rojos",
    "Tallarines Verdes": "Tallarines verdes",
    "Tamales": "Tamales",
}
CLASSES = sorted(DISHES)

# Prompt templates compared on the validation split. The first one is the template
# style the base paper (Radford et al., 2021) used for Food-101.
TEMPLATES = {
    "food": "a photo of {}, a type of food.",
    "peruvian_food": "a photo of {}, a type of Peruvian food.",
}


def ascii_name(text: str) -> str:
    """Lowercase name without accents, used inside the English prompt."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return plain.lower()


def prompts(template: str) -> list:
    """One prompt per class, in the order of CLASSES."""
    return [TEMPLATES[template].format(ascii_name(DISHES[c])) for c in CLASSES]
