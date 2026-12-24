"""Allergens each dish usually contains, based on its common recipe.

"usual": ingredients of the traditional recipe. "possible": frequent variations.
Recipes change between restaurants, so this table never proves that a dish is safe.
"""
_G, _S, _H, _L, _M = "gluten", "soya", "huevo", "leche", "maní"
_F, _C, _O, _N, _A = "pescado", "crustáceos", "moluscos", "frutos secos", "sésamo"

ALLERGENS = {  # dish: (usual, possible)
    "Aguadito": ([], []),
    "Aji de Gallina": ([_L, _G, _N, _H], [_M]),
    "Anticuchos": ([], [_S, _G]),
    "Arroz Chaufa": ([_H, _S, _G], [_A, _C]),
    "Arroz Tapado": ([_H], []),
    "Arroz con Mariscos": ([_C, _O], [_F, _L]),
    "Arroz con Pollo": ([], [_G]),
    "Bisteck a lo Pobre": ([_H], [_S, _G]),
    "Caldo de Gallina": ([_G, _H], []),
    "Carapulcra": ([_M], [_G]),
    "Cau Cau": ([], []),
    "Causa Limeña": ([_H], [_F, _C]),
    "Ceviche": ([_F], [_C, _O, _L]),
    "Chanfainita": ([], []),
    "Chicharron de Mariscos": ([_C, _O, _G], [_F, _H]),
    "Chicharron de cerdo": ([], [_G]),
    "Choclo con Queso": ([_L], []),
    "Choritos a la Chalaca": ([_O], []),
    "Escabeche": ([], [_F, _H, _G]),
    "Frejoles": ([], []),
    "Humitas": ([_L], []),
    "Lentejitas": ([], []),
    "Locro": ([_L], [_H]),
    "Lomo Saltado": ([_S, _G], []),
    "Ocopa": ([_L, _M, _G, _H], [_N, _C]),
    "Olluquito": ([], []),
    "Papa Rellena": ([_H], [_G]),
    "Papa a la Huancaina": ([_L, _G, _H], []),
    "Patasca": ([], []),
    "Picante de cuy": ([_M], []),
    "Pollo a la Brasa": ([], [_S, _G]),
    "Pollo al horno con puré": ([_L], [_S, _G]),
    "Pulpo al Olivo": ([_O, _H], [_G]),
    "Rocoto Relleno": ([_L, _H], [_M]),
    "Sopa a la Minuta": ([_G, _L, _H], []),
    "Tacu Tacu": ([], [_H]),
    "Tallarin Saltado": ([_G, _S], [_H, _A]),
    "Tallarines Rojos": ([_G], [_L, _H]),
    "Tallarines Verdes": ([_G, _L], [_N]),
    "Tamales": ([], [_M, _H]),
}
