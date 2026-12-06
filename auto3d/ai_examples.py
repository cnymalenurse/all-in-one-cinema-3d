# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎨 AI example photos for Claude Colorizer AI, made automatically on THIS PC (no internet after the model download).

Choose what to make, how many (1-1000 at a time) and where to put them (People or Objects folder):
* Faces    - photo-realistic portraits of men and women aged 18-85 of the 69 backgrounds used for the photo
             search, in turn seen from the front, at a 45° angle (three-quarter view) and from the side
             (profile), each with the natural, true-to-life skin tone and hair colour of that background
* Objects  - everyday things that appear in films (kitchen items, food, furniture, vehicles, tools, electronics,
             personal items, garden and street objects) in many colours and materials, in everyday surroundings
* Clothing - full-body photos of men's and women's fashion in many different styles and colours, each garment in
             a fabric (wool, tweed, silk, satin, velvet, linen, denim, leather, cashmere ...) and a fabric pattern
             (pinstripe, houndstooth, herringbone, floral, paisley, polka-dot, gingham, tartan, argyle ...) that suit it
The mix is automatic: every batch continues where the last one stopped (ages, backgrounds, angles, styles and
colours keep rotating), so every new picture is different and the set stays balanced.
* model: SG161222/RealVisXL_V5.0 (photo-realistic Stable Diffusion XL, CreativeML Open RAIL++-M licence),
  fp16 files only, about 7 GB, saved in models/realvisxl - downloaded once, resumable
* every picture is a JPEG of at most 125 KB, named ai_face_0001.jpg / ai_outfit_0001.jpg / ai_object_0001.jpg ...,
  in its own 📂 subfolder of People / Objects ("AI faces", "AI clothing", "AI objects") so unwanted ones are easy
  to find and delete; GENERATED.csv next to them records the prompt, seed and model of each one
* AI pictures are made on purpose, so the photo sorter leaves them where they are (side views often have no
  face the face finder can see) and the colorizer does not skip them as "computer-generated".
"""
import csv
import json
import gc
import os
import random
import re

from .config import FOLDERS

REPO = "SG161222/RealVisXL_V5.0"
MODEL_NAME = "RealVisXL V5.0"
LICENCE = "AI-generated with RealVisXL V5.0 (CreativeML Open RAIL++-M)"
SDXL_DIR = os.path.join(FOLDERS["models"], "realvisxl")
SIZE_GB = 7.0
FILES = ["model_index.json", "scheduler/scheduler_config.json",
         "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
         "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
         "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
         "tokenizer/vocab.json",
         "tokenizer_2/merges.txt", "tokenizer_2/special_tokens_map.json", "tokenizer_2/tokenizer_config.json",
         "tokenizer_2/vocab.json",
         "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
         "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"]
MAX_AT_ONCE = 1000                   # 1 ... 1000 photos per press of 🎨 Make
KINDS = {"face": ("Faces", "people"), "outfit": ("Clothing", "objects"),        # kind -> (menu name, default folder)
         "object": ("Objects", "objects"), "place": ("Places & Landscapes", "places"),
         "animal": ("Animals & Sea Life", "animals")}
AI_SUB = {"face": "AI faces", "outfit": "AI clothing", "object": "AI objects",   # 📂 each kind in its own subfolder
          "place": "AI places", "animal": "AI animals"}
PLACE_SIZE = (1216, 832)             # wide landscape picture
ANIMAL_SIZE = (1152, 896)            # animals: a little wider than tall
OBJECT_SIZE = (1152, 896)            # landscape, the object in its everyday surroundings
MAX_BYTES = 125_000                  # no AI picture is bigger than 125 KB
STEPS = 28
GUIDANCE = 5.0
FACE_SIZE = (1024, 1024)
OUTFIT_SIZE = (832, 1216)            # portrait, full body
CSV_NAME = "GENERATED.csv"
FIELDS = ["file", "kind", "prompt", "seed", "model", "licence", "reality"]
PREFIX = "ai_"
WHAT = {"face": "face", "outfit": "clothing", "object": "everyday-object", "place": "place / landscape",
        "animal": "animal / sea-life"}
_PIPE = {}

NEGATIVE = ("black and white, monochrome, grayscale, sepia, desaturated, painting, drawing, illustration, cartoon, "
            "anime, 3d render, cgi, plastic skin, airbrushed, doll, blurry, out of focus, lowres, jpeg artifacts, "
            "deformed, disfigured, extra fingers, bad anatomy, watermark, text, logo, nsfw, nude, cleavage")

VIEWS = [("front", "front view, facing the camera, looking straight into the lens"),
         ("45", "three-quarter view, head turned 45 degrees to the side"),
         ("side", "side profile view, head turned 90 degrees, face seen from the side")]
HAIR = ["short hair", "long hair", "curly hair", "wavy hair", "straight hair", "braided hair", "cropped hair",
        "hair tied back", "shoulder-length hair", "messy hair"]
EXPRESSION = ["neutral expression", "gentle smile", "broad smile", "serious expression", "thoughtful expression",
              "relaxed expression"]
LIGHT = ["soft window light", "natural daylight outdoors", "golden hour sunlight", "overcast daylight",
         "warm indoor light", "studio softbox lighting", "open shade"]
BACKGROUND = ["plain grey backdrop", "blurred park background", "blurred city street", "blurred living room",
              "blurred office", "blurred garden", "blurred cafe", "plain beige wall", "blurred beach",
              "blurred countryside"]
TOPS = ["t-shirt", "sweater", "button-up shirt", "hoodie", "denim jacket", "blouse", "polo shirt", "cardigan",
        "flannel shirt", "knit top"]

# 👔 men's and 👗 women's fashion: many styles, each in many colours (and some patterns)
MEN_STYLES = [
    "{c} two-piece business suit with a white shirt and tie", "{c} three-piece suit with a pocket square",
    "{c} tuxedo with a bow tie", "{c} wool overcoat over a suit", "{c} blazer with jeans and loafers",
    "{c} casual chinos with a crisp white shirt", "jeans and a {c} crew-neck t-shirt",
    "{c} linen shirt and light linen trousers", "{c} polo shirt and khaki shorts",
    "{c} knit sweater and corduroy trousers", "{c} cardigan, collared shirt and slacks",
    "{c} denim jacket over a grey t-shirt", "{c} leather biker jacket, black jeans and boots",
    "{c} bomber jacket and cargo pants", "{c} hoodie, joggers and sneakers", "{c} tracksuit and running shoes",
    "{c} plaid flannel shirt, jeans and work boots", "{c} work overalls and safety boots",
    "{c} rain jacket and hiking gear", "{c} puffer jacket, beanie and winter boots",
    "{c} short-sleeve shirt with a tropical print and shorts", "{c} vintage 1950s suit with a fedora hat",
    "{c} 1970s-style wide-collar shirt and flared trousers", "{c} turtleneck and tailored trousers",
    "{c} trench coat over smart-casual clothes", "{c} oversized streetwear t-shirt, baggy jeans and high-top sneakers",
    "{c} waistcoat over a rolled-sleeve shirt and dark trousers", "{c} quilted gilet over a checked shirt",
    "{c} varsity jacket, white t-shirt and jeans", "{c} smart knit polo and pleated trousers",
]
WOMEN_STYLES = [
    "{c} summer sundress and sandals", "{c} floral maxi dress", "{c} evening gown", "{c} cocktail dress and heels",
    "{c} business pantsuit with a white blouse", "{c} blouse and pencil skirt", "{c} blazer, t-shirt and jeans",
    "{c} trench coat over business clothes", "{c} wool coat, scarf and boots", "jeans and a {c} knit sweater",
    "{c} cardigan over a white top and skirt", "{c} denim jacket over a summer dress",
    "{c} leather jacket, black jeans and ankle boots", "{c} jumpsuit with a belt",
    "{c} linen shirt and wide-leg trousers", "{c} pleated midi skirt and a fitted top",
    "{c} wrap dress", "{c} turtleneck and tailored trousers", "{c} yoga outfit and sneakers",
    "{c} hoodie, leggings and running shoes", "{c} puffer jacket, knit hat and winter boots",
    "{c} rain jacket and hiking clothes", "{c} vintage 1950s swing dress", "{c} 1970s bohemian maxi skirt and peasant blouse",
    "{c} tweed jacket and straight trousers", "{c} oversized streetwear hoodie, cargo pants and chunky sneakers",
    "{c} shirt dress with a belt", "{c} knitted twin-set and A-line skirt", "{c} silk blouse and palazzo trousers",
    "{c} smart-casual sweater dress and knee boots",
]
COLOURS = ["navy blue", "red", "forest green", "beige", "charcoal grey", "burgundy", "mustard yellow", "sky blue",
           "black", "white", "olive green", "chocolate brown", "pink", "teal", "orange", "purple", "camel",
           "light grey", "royal blue", "cream", "emerald green", "coral", "lavender", "rust"]
# 🧵 fabrics and fabric patterns, chosen to suit each kind of garment (a suit in tweed or pinstripe wool, a dress in
# silk or a floral print, knitwear in cashmere or argyle ...)
FABRICS = {
    "tailored": ["fine wool", "tweed", "gabardine", "linen", "velvet", "wool flannel", "mohair blend", "cotton twill"],
    "dress":    ["silk", "satin", "chiffon", "crepe", "cotton poplin", "linen", "jersey", "lace", "velvet", "organza"],
    "knit":     ["cashmere", "merino wool", "chunky cable knit", "cotton knit", "ribbed knit", "mohair"],
    "jacket":   ["leather", "suede", "denim", "waxed cotton", "corduroy", "wool melton", "nylon", "canvas"],
    "casual":   ["cotton", "linen", "denim", "jersey", "flannel", "chambray", "corduroy", "seersucker", "fleece"],
    "sport":    ["technical nylon", "performance jersey", "cotton fleece", "ripstop", "soft-shell"],
}
PATTERNS = {
    "tailored": ["", "pinstripe", "houndstooth", "herringbone", "windowpane check", "glen plaid", "chalk stripe", ""],
    "dress":    ["", "floral print", "paisley", "polka-dot", "gingham", "geometric print", "abstract print", "striped",
                 "botanical print", "toile print"],
    "knit":     ["", "argyle", "Fair Isle", "cable-knit", "striped", "colour-block"],
    "jacket":   ["", "", "quilted", "checked", "colour-block", "patchwork"],
    "casual":   ["", "striped", "gingham", "tartan plaid", "checked", "Hawaiian print", "paisley", "chevron",
                 "camouflage", "tie-dye"],
    "sport":    ["", "colour-block", "striped", "geometric print"],
}
_KIND_WORDS = [("knit", ("sweater", "cardigan", "turtleneck", "knit", "twin-set", "polo and pleated")),
               ("tailored", ("suit", "tuxedo", "blazer", "overcoat", "pantsuit", "trench", "waistcoat", "tweed",
                             "pencil skirt", "tailored", "wool coat")),
               ("dress", ("dress", "gown", "blouse", "skirt", "jumpsuit", "palazzo")),
               ("jacket", ("leather", "bomber", "denim jacket", "puffer", "rain jacket", "varsity", "gilet",
                           "jacket")),
               ("sport", ("tracksuit", "yoga", "running", "joggers", "leggings", "hiking"))]


def garment_kind(style):
    for kind, words in _KIND_WORDS:
        if any(w in style for w in words):
            return kind
    return "casual"


_NAMED_FABRIC = re.compile(r"\b(linen|wool|tweed|leather|denim|jeans|corduroy|flannel|knit|silk|velvet|fleece)\b")
_NAMED_PATTERN = re.compile(r"\b(floral|plaid|print|tweed|checked|striped)\b")


def outfit_text(i):
    """(sex, outfit, fabric, pattern) for clothing picture i (0-based): men and women in turn; every style meets
    every colour, and each garment gets a fabric and a fabric pattern that suit it (a style that already names
    its fabric or pattern - a linen shirt, a floral dress - keeps it)."""
    sex = "man" if i % 2 == 0 else "woman"
    styles = MEN_STYLES if sex == "man" else WOMEN_STYLES
    k = i // 2
    style = styles[k % len(styles)]
    colour = COLOURS[(k * 7 + k // len(styles)) % len(COLOURS)]       # every style meets every colour over time
    kind = garment_kind(style)
    fm = _NAMED_FABRIC.search(style)
    fabric = ("denim" if fm.group(1) == "jeans" else fm.group(1)) if fm else \
        FABRICS[kind][(k * 5 + k // len(styles)) % len(FABRICS[kind])]
    pats = PATTERNS[kind]
    pattern = "" if _NAMED_PATTERN.search(style) else pats[(k * 3 + i + k // len(styles)) % len(pats)]
    return sex, style.format(c=colour), fabric, pattern


def _person(age, sex):
    return ("man" if sex == "m" else "woman"), "adult"


def face_prompt(i):
    """(prompt, seed, info) for face number i (0-based) - always the same for the same i.
    Men and women in turn; front / 45° / side in turn; every background gets all six combinations;
    ages 18-85 spread evenly."""
    from .example_download import _GROUPS
    rnd = random.Random(1000 + i)
    sex = "m" if i % 2 == 0 else "f"
    view = VIEWS[(i // 2) % 3]
    group = _GROUPS[(i // 6) % len(_GROUPS)]
    age = 18 + (i * 37 + rnd.randint(0, 36)) % 68                     # 18 ... 85
    who, _ = _person(age, sex)
    extra = ""
    if sex == "m" and age >= 25 and rnd.random() < 0.3:
        extra = ", " + rnd.choice(["light stubble", "full beard", "short beard", "moustache"])
    if age >= 60:
        extra += ", grey hair, natural wrinkles"
    elif age >= 45 and rnd.random() < 0.4:
        extra += ", some grey hair, fine lines"
    prompt = (f"RAW color photo, detailed close-up portrait of a {age}-year-old {group} {who}, {view[1]}, "
              f"{rnd.choice(HAIR)}{extra}, {rnd.choice(EXPRESSION)}, wearing a {rnd.choice(COLOURS)} "
              f"{rnd.choice(TOPS)}, {rnd.choice(LIGHT)}, {rnd.choice(BACKGROUND)}, natural authentic skin tone "
              f"and hair colour true to a {group} person, true-to-life skin colour, highly detailed skin texture "
              "with pores, sharp focus on the eyes, 85mm lens, realistic photograph")
    return prompt, 10_000 + i, {"age": age, "sex": sex, "view": view[0], "group": group}


def outfit_prompt(i):
    """(prompt, seed, info) for clothing picture i (0-based)."""
    rnd = random.Random(5000 + i)
    sex, outfit, fabric, pattern = outfit_text(i)
    from .example_download import _GROUPS
    group = _GROUPS[(i * 11) % len(_GROUPS)]
    age = rnd.randint(20, 70)
    where = rnd.choice(["on a city sidewalk", "in a park", "in front of a plain studio backdrop",
                        "in a bright living room", "outside a cafe", "on a quiet street", "in an office lobby",
                        "on a fashion photo set", "in a shopping street", "by a brick wall"])
    prompt = (f"RAW color photo, full body fashion photo of a {age}-year-old {group} {sex} wearing {outfit} "
              f"in {(pattern + ' ') if pattern else ''}{fabric}, standing {where}, "
              f"natural pose, {rnd.choice(LIGHT)}, detailed {fabric} texture with visible weave, drape and sheen, "
              "true-to-life fabric colours, natural skin tone, sharp focus, 50mm lens, realistic photograph")
    return prompt, 20_000 + i, {"sex": sex, "outfit": outfit, "fabric": fabric, "pattern": pattern}


# 🏠 everyday objects: (what, uses a colour, where it is) - things that appear in films, in many colours/materials
OBJECTS = [
    # kitchen & food
    ("{c} ceramic coffee mug", True, "kitchen"), ("{c} enamel teapot", True, "kitchen"),
    ("cast-iron frying pan", False, "kitchen"), ("{c} electric kettle", True, "kitchen"),
    ("{c} toaster", True, "kitchen"), ("{c} stand mixer", True, "kitchen"), ("wooden cutting board with vegetables", False, "kitchen"),
    ("bowl of fresh fruit with apples, oranges and bananas", False, "kitchen"), ("loaf of crusty bread", False, "kitchen"),
    ("glass bottle of olive oil", False, "kitchen"), ("stack of {c} dinner plates", True, "kitchen"),
    ("copper cooking pot", False, "kitchen"), ("{c} refrigerator", True, "kitchen"), ("basket of red tomatoes", False, "kitchen"),
    ("lemons and limes in a bowl", False, "kitchen"), ("birthday cake with candles", False, "table"),
    ("plate of spaghetti with tomato sauce", False, "table"), ("cup of coffee and a croissant", False, "table"),
    ("glass of orange juice", False, "table"), ("bottle of red wine and two glasses", False, "table"),
    ("{c} tablecloth with a vase of flowers", True, "table"), ("bowl of green salad", False, "table"),
    # home
    ("{c} upholstered armchair", True, "living room"), ("{c} three-seat sofa with cushions", True, "living room"),
    ("wooden dining chair", False, "living room"), ("bookshelf full of books", False, "living room"),
    ("{c} table lamp with a fabric shade", True, "living room"), ("{c} patterned rug", True, "living room"),
    ("{c} curtains at a window", True, "living room"), ("bed with a {c} bedspread", True, "bedroom"),
    ("wooden chest of drawers", False, "bedroom"), ("{c} velvet cushion", True, "living room"),
    ("potted green houseplant", False, "living room"), ("vase of {c} roses", True, "living room"),
    ("grandfather clock", False, "living room"), ("{c} bath towels on a rail", True, "bathroom"),
    ("ceramic bathroom sink and mirror", False, "bathroom"), ("{c} front door with brass handle", True, "street"),
    # electronics & old technology
    ("vintage radio", False, "living room"), ("rotary telephone in {c}", True, "living room"),
    ("old television set", False, "living room"), ("{c} typewriter", True, "office"), ("film camera", False, "office"),
    ("record player with vinyl records", False, "living room"), ("{c} alarm clock", True, "bedroom"),
    ("desk lamp", False, "office"), ("laptop on a wooden desk", False, "office"), ("{c} rotary sewing machine", True, "office"),
    # personal items
    ("{c} leather handbag", True, "studio"), ("{c} umbrella", True, "street"), ("{c} felt hat", True, "studio"),
    ("pair of {c} leather shoes", True, "studio"), ("wristwatch with a {c} strap", True, "studio"),
    ("{c} suitcase", True, "station"), ("pair of sunglasses", False, "studio"), ("stack of old books", False, "office"),
    ("{c} wool scarf", True, "studio"), ("pocket watch on a chain", False, "studio"), ("{c} backpack", True, "street"),
    # vehicles
    ("{c} family car", True, "street"), ("vintage {c} car from the 1950s", True, "street"), ("{c} bicycle", True, "street"),
    ("{c} motorcycle", True, "street"), ("{c} city bus", True, "street"), ("{c} pickup truck", True, "countryside"),
    ("{c} scooter", True, "street"), ("red tractor", False, "countryside"), ("{c} steam locomotive", True, "station"),
    ("{c} rowing boat", True, "lake"),
    # garden, street and buildings
    ("{c} watering can", True, "garden"), ("wooden garden bench", False, "garden"), ("flower bed with tulips", False, "garden"),
    ("{c} wooden fence", True, "garden"), ("{c} mailbox", True, "street"), ("red brick wall with ivy", False, "street"),
    ("{c} painted wooden barn", True, "countryside"), ("street lamp", False, "street"), ("{c} phone box", True, "street"),
    ("shop window with fruit and vegetables", False, "street"), ("fire hydrant", False, "street"),
    ("{c} garden shed", True, "garden"), ("wheelbarrow full of soil", False, "garden"), ("stone fountain", False, "garden"),
    # tools & work
    ("{c} toolbox with tools", True, "garage"), ("wooden ladder", False, "garage"), ("{c} metal bucket", True, "garage"),
    ("hammer and nails on a workbench", False, "garage"), ("{c} gas can", True, "garage"), ("{c} paint cans", True, "garage"),
    ("{c} oil lantern", True, "garage"), ("coil of rope", False, "garage"),
    # toys, sport & leisure
    ("{c} teddy bear", True, "bedroom"), ("{c} rubber ball", True, "garden"), ("wooden rocking horse", False, "bedroom"),
    ("{c} kite", True, "countryside"), ("chess board with pieces", False, "table"), ("{c} guitar", True, "living room"),
    ("piano", False, "living room"), ("{c} tennis racket and balls", True, "studio"), ("{c} picnic blanket with a basket", True, "countryside"),
]
OBJECT_COLOURS = ["red", "blue", "green", "yellow", "white", "black", "cream", "brown", "orange", "pink", "teal",
                  "navy blue", "grey", "burgundy", "mint green", "mustard yellow", "light blue", "olive green",
                  "silver", "copper"]
_PLACE = {"kitchen": "on a kitchen counter in a home kitchen", "table": "on a dining table",
          "living room": "in a cosy living room", "bedroom": "in a bedroom", "bathroom": "in a bathroom",
          "office": "on a wooden desk in a study", "studio": "on a plain table against a soft backdrop",
          "street": "on a town street", "station": "at a railway station", "countryside": "in the countryside",
          "lake": "by a lake", "garden": "in a garden", "garage": "in a garage workshop"}


OBJECT_VIEWS = ["close-up", "seen from the side", "seen from slightly above", "shown in its surroundings",
                "three-quarter view"]


def object_text(i):
    """(what, colour, place) for everyday-object picture i: every object in turn, each time in another colour."""
    n = len(OBJECTS)
    what, coloured, place = OBJECTS[i % n]
    colour = OBJECT_COLOURS[(i // n * 7 + i * 3) % len(OBJECT_COLOURS)] if coloured else ""
    return (what.format(c=colour) if coloured else what), colour, place


def object_base(i):
    """The object without its colour - what the real reference photos are searched for."""
    what = OBJECTS[i % len(OBJECTS)][0]
    return re.sub(r"\s+", " ", what.replace("{c} ", "").replace(" in {c}", "").replace("{c}", "")).strip()


def object_prompt(i):
    """(prompt, seed, info) for everyday-object picture i (0-based)."""
    rnd = random.Random(7000 + i)
    thing, colour, place = object_text(i)
    view = OBJECT_VIEWS[(i // len(OBJECTS) + i) % len(OBJECT_VIEWS)]
    prompt = (f"RAW color photo of a {thing} {_PLACE[place]}, {view}, everyday scene, {rnd.choice(LIGHT)}, true-to-life "
              "colours and materials, detailed texture of wood, metal, glass, ceramic and fabric, natural shadows, "
              "sharp focus, 35mm lens, realistic photograph")
    return prompt, 30_000 + i, {"object": thing, "base": object_base(i), "colour": colour, "place": place,
                                "view": view}


# 🏞 places and landscapes: (what - also the web search for the real reference photos, the place itself)
PLACES = [
    ("mountain valley", "a wide green mountain valley with snow-capped peaks, pine forest and a winding river"),
    ("alpine lake", "a clear alpine lake reflecting rocky mountains, with a pebble shore and evergreen trees"),
    ("sandy beach", "a sandy beach with gentle waves, turquoise shallow water and dunes with beach grass"),
    ("rocky coastline", "a rugged rocky coastline with cliffs, crashing surf and a lighthouse on the headland"),
    ("deciduous forest", "a deciduous forest path with tall oak and beech trees, ferns and leaf litter"),
    ("pine forest", "a quiet pine forest with tall trunks, a mossy floor and light shafts between the trees"),
    ("wildflower meadow", "a rolling wildflower meadow with poppies, daisies and long grass, hills behind"),
    ("farmland", "patchwork farmland with wheat fields, a red barn, hedgerows and a dirt road"),
    ("vineyard", "vineyard rows on a sunny hillside with a stone farmhouse and cypress trees"),
    ("desert canyon", "a red sandstone desert canyon with layered rock walls, sagebrush and a dry riverbed"),
    ("sand desert", "golden sand dunes in a desert with rippled sand and a few dry shrubs"),
    ("waterfall", "a tall waterfall falling into a green pool, wet dark rocks and lush moss"),
    ("river", "a wide river bending through grassland, with willows on the banks and a wooden fishing boat"),
    ("countryside lane", "a narrow countryside lane between stone walls and green fields with sheep"),
    ("prairie", "endless golden prairie grass under a big sky with a lone windmill and fence posts"),
    ("swamp", "a misty swamp with cypress trees, hanging moss and still brown-green water"),
    ("tropical island", "a tropical island beach with palm trees, white sand and a coral-blue lagoon"),
    ("snowy landscape", "a snowy winter landscape with frosted fir trees, a frozen pond and a wooden cabin"),
    ("autumn park", "a city park in autumn with orange and red maple trees, a path, benches and fallen leaves"),
    ("rose garden", "a formal rose garden with gravel paths, clipped hedges, a fountain and roses in many colours"),
    ("town main street", "an American small-town main street with brick storefronts, awnings, signs and parked cars"),
    ("european old town", "a European old-town square with cobblestones, pastel-painted houses and a church tower"),
    ("village", "a rural village with thatched cottages, flower boxes, a stone bridge and a duck pond"),
    ("harbour", "a fishing harbour with colourful boats, wooden piers, nets, gulls and harbour buildings"),
    ("city street", "a busy city street with stone office buildings, shop windows, traffic and pedestrians"),
    ("suburban street", "a leafy suburban street with painted wooden houses, front lawns, picket fences and trees"),
    ("farmhouse", "a white farmhouse with a porch, a vegetable garden, a tractor and fields behind"),
    ("train station", "a railway station platform with a steam locomotive, iron columns and a station clock"),
    ("city skyline", "a city skyline seen across a river with bridges, brick and stone buildings and water"),
    ("country road", "a two-lane country road through rolling hills with telephone poles and an old diner"),
    ("church", "a white-painted country church with a steeple, gravestones and old trees around it"),
    ("castle", "a medieval stone castle on a hill above a river, with green fields and woods around it"),
    ("living room", "a cosy living room interior with a sofa, armchairs, rug, wooden furniture, lamps and plants"),
    ("kitchen", "a home kitchen interior with cabinets, a stove, a table with chairs, curtains and tiled walls"),
    ("diner", "a classic diner interior with a counter, stools, booths, a checkered floor and chrome details"),
    ("library", "a library interior with tall wooden bookshelves full of books, reading tables and green lamps"),
    ("hotel lobby", "an elegant hotel lobby with marble floors, a reception desk, armchairs and a chandelier"),
    ("ballroom", "a grand ballroom with polished parquet, red velvet curtains, gilded walls and chandeliers"),
    ("theatre", "a theatre auditorium with red seats, balconies, a stage with curtains and warm lights"),
    ("office", "an office interior with wooden desks, filing cabinets, typewriters, telephones and windows"),
    ("bedroom", "a bedroom interior with a made bed, patterned bedspread, wardrobe, rug and window curtains"),
    ("school classroom", "a school classroom with wooden desks, a chalkboard, a globe and maps on the walls"),
    ("general store", "a country general store interior with wooden shelves of goods, a counter and barrels"),
    ("saloon", "an old western saloon interior with a long wooden bar, bottles, a piano and card tables"),
    ("western town", "a dusty old western frontier town street with wooden buildings, hitching posts and horses"),
    ("garden", "a back garden with a lawn, flower borders, a vegetable patch, a shed and a fence"),
    ("lake cabin", "a wooden cabin by a calm lake with a dock, a canoe and forest around it"),
    ("market", "an outdoor market with fruit and vegetable stalls, striped awnings and shoppers"),
    ("parking lot", "a roadside motel with a neon sign, a parking lot with cars and a gas station"),
    ("rainy street", "a rainy city street at dusk with wet pavement, umbrellas, reflections and lit windows"),
]
SEASONS = ["in spring", "in summer", "in early autumn", "in late autumn", "on a winter day", "in high summer"]
PLACE_LIGHT = ["bright midday sun and blue sky with white clouds", "golden hour sunlight", "soft overcast daylight",
               "clear morning light", "late afternoon sun with long shadows", "light after rain with dramatic clouds",
               "hazy summer light", "blue hour dusk with warm lit windows"]
PLACE_VIEWS = ["wide shot", "eye-level view", "seen from a slight height", "view along the length of it",
               "wide-angle view"]
_INDOOR = ("interior", "lobby", "classroom", "store interior")


def place_text(i):
    """(base, the place described) for places-and-landscapes picture i: every place in turn."""
    base, what = PLACES[i % len(PLACES)]
    return base, what


def place_prompt(i):
    """(prompt, seed, info) for places-and-landscapes picture i (0-based)."""
    rnd = random.Random(9000 + i)
    base, what = place_text(i)
    lap = i // len(PLACES)
    indoor = any(w in what for w in _INDOOR)
    view = PLACE_VIEWS[(lap + i) % len(PLACE_VIEWS)]
    if indoor:
        light = rnd.choice(["daylight through the windows", "warm lamp light", "soft natural window light",
                            "evening light from lamps and windows"])
        prompt = (f"RAW color photo of {what}, {view}, {light}, true-to-life colours of wood, fabric, paint, brick "
                  "and metal, natural shadows, sharp focus, 24mm lens, realistic interior photograph")
        season = ""
    else:
        season = SEASONS[(lap * 5 + i) % len(SEASONS)]
        light = PLACE_LIGHT[(lap * 3 + i * 7) % len(PLACE_LIGHT)]
        prompt = (f"RAW color photo of {what} {season}, {view}, {light}, true-to-life natural colours of sky, "
                  "foliage, grass, water, earth, stone and brick, natural shadows, atmospheric depth, sharp focus, "
                  "24mm lens, realistic landscape photograph")
    return prompt, 50_000 + i, {"place": base, "base": base, "season": season, "light": light, "view": view}


# 🐾 animals of every kind and sea life: (name - also the web search for the real reference photos, where it is)
ANIMALS = [
    # pets and farm animals
    ("golden retriever dog", "on green grass in a garden"), ("german shepherd dog", "in a park"),
    ("dachshund dog", "on a living-room rug"), ("black labrador retriever", "by a lake"),
    ("tabby cat", "on a windowsill"), ("siamese cat", "on a sofa"), ("ginger cat", "in a garden"),
    ("black and white cat", "on a wooden porch"), ("chestnut horse", "in a paddock"), ("palomino horse", "in a meadow"),
    ("black horse", "on a farm"), ("pony", "in a field"), ("donkey", "on a farm track"),
    ("holstein cow", "in a pasture"), ("hereford cow", "in a field"), ("highland cattle", "in the highlands"),
    ("pig", "in a farmyard"), ("sheep", "on a hillside"), ("goat", "on a rocky farm"), ("brown hen", "in a farmyard"),
    ("rooster", "on a fence"), ("mallard duck", "on a pond"), ("goose", "on a farm"), ("turkey", "on a farm"),
    ("rabbit", "on grass"), ("guinea pig", "in hay"), ("budgerigar", "on a perch"),
    # wild mammals
    ("lion", "on the African savanna"), ("lioness", "in tall dry grass"), ("tiger", "in a jungle"),
    ("leopard", "on a tree branch"), ("cheetah", "on the savanna"), ("jaguar", "by a river in the rainforest"),
    ("african elephant", "on the savanna"), ("asian elephant", "in a forest"), ("giraffe", "among acacia trees"),
    ("zebra", "on the plains"), ("rhinoceros", "in the bush"), ("hippopotamus", "in a river"),
    ("gorilla", "in a rainforest"), ("chimpanzee", "in a forest"), ("orangutan", "in the treetops"),
    ("grizzly bear", "by a mountain river"), ("black bear", "in a forest"), ("polar bear", "on arctic ice"),
    ("giant panda", "in a bamboo forest"), ("red fox", "in a meadow"), ("gray wolf", "in a snowy forest"),
    ("white-tailed deer", "in a forest clearing"), ("red deer stag", "on a misty moor"), ("moose", "in a marsh"),
    ("elk", "in a mountain meadow"), ("american bison", "on the prairie"), ("kangaroo", "in the outback"),
    ("koala", "in a eucalyptus tree"), ("raccoon", "by a stream"), ("red squirrel", "on a tree trunk"),
    ("eastern gray squirrel", "in a park"), ("hedgehog", "in autumn leaves"), ("badger", "at the edge of a wood"),
    ("otter", "on a river bank"), ("beaver", "at a pond"), ("camel", "in the desert"), ("llama", "in the Andes"),
    ("meerkat", "in the desert"), ("sloth", "hanging in a tree"), ("bat", "at dusk"),
    # birds
    ("bald eagle", "perched on a branch"), ("barn owl", "on a fence post"), ("peacock", "in a garden"),
    ("flamingo", "in a lagoon"), ("scarlet macaw parrot", "in the rainforest"), ("toucan", "on a branch"),
    ("european robin", "on a branch"), ("blue jay", "on a feeder"), ("northern cardinal", "in snow"),
    ("hummingbird", "at a flower"), ("swan", "on a lake"), ("pelican", "on a pier"), ("emperor penguin", "on ice"),
    ("puffin", "on a sea cliff"), ("kingfisher", "by a stream"), ("pheasant", "in a field"),
    # reptiles, amphibians, insects
    ("green sea turtle", "swimming over a reef"), ("tortoise", "on grass"), ("crocodile", "on a river bank"),
    ("alligator", "in a swamp"), ("chameleon", "on a branch"), ("green iguana", "on a rock"),
    ("corn snake", "on leaves"), ("red-eyed tree frog", "on a leaf"), ("monarch butterfly", "on a flower"),
    ("honey bee", "on a flower"), ("ladybug", "on a leaf"), ("dragonfly", "by a pond"),
    # sea life
    ("bottlenose dolphin", "leaping from the sea"), ("humpback whale", "breaching in the ocean"),
    ("orca", "in the ocean"), ("great white shark", "underwater in blue water"),
    ("whale shark", "in deep blue water"), ("manta ray", "gliding underwater"), ("clownfish", "in a sea anemone"),
    ("blue tang fish", "on a coral reef"), ("mandarin fish", "on a reef"), ("seahorse", "among sea grass"),
    ("octopus", "on the sea floor"), ("jellyfish", "glowing in dark water"), ("starfish", "on a rock pool"),
    ("sea urchin", "on a reef"), ("lobster", "on rocks underwater"), ("crab", "on a sandy beach"),
    ("harbor seal", "on rocks by the sea"), ("sea lion", "on a beach"), ("walrus", "on arctic ice"),
    ("sea otter", "floating in kelp"), ("coral reef with tropical fish", "in clear shallow water"),
    ("school of sardines", "in the open ocean"), ("moray eel", "in a reef crevice"), ("lionfish", "on a reef"),
    ("parrotfish", "on a coral reef"), ("angelfish", "on a coral reef"), ("pufferfish", "underwater"),
    ("atlantic salmon", "in a river"), ("rainbow trout", "in a clear stream"), ("koi carp", "in a garden pond"),
]
ANIMAL_LIGHT = ["soft natural daylight", "golden hour light", "bright sunny day", "overcast daylight",
                "early morning light", "late afternoon sun"]
ANIMAL_VIEWS = ["close-up portrait", "full body", "side view, full body", "three-quarter view",
                "medium shot", "head and shoulders"]
_UNDERWATER = ("underwater", "reef", "sea floor", "deep blue", "open ocean", "dark water", "sea grass", "kelp",
               "in blue water", "crevice")


def _a(name):
    return ("an " if name[0].lower() in "aeiou" else "a ") + name


def animal_text(i):
    """(name, where) for animal picture i: every animal in turn."""
    return ANIMALS[i % len(ANIMALS)]


def animal_prompt(i):
    """(prompt, seed, info) for animals-and-sea-life picture i (0-based)."""
    name, where = animal_text(i)
    lap = i // len(ANIMALS)
    view = ANIMAL_VIEWS[(lap * 2 + i) % len(ANIMAL_VIEWS)]
    if any(w in where for w in _UNDERWATER):
        light = ["clear blue water with sun rays from above", "bright tropical water", "soft blue underwater light",
                 "deep blue water"][(lap + i) % 4]
        prompt = (f"RAW color photo of {_a(name)} {where}, {view}, {light}, true-to-life natural colours of the "
                  "animal, water and coral, sharp focus, realistic underwater wildlife photograph, National "
                  "Geographic style")
    else:
        light = ANIMAL_LIGHT[(lap * 5 + i) % len(ANIMAL_LIGHT)]
        prompt = (f"RAW color photo of {_a(name)} {where}, {view}, {light}, true-to-life natural colours of fur, "
                  "feathers, scales, eyes and skin, detailed texture, natural background, sharp focus, 200mm lens, "
                  "realistic wildlife photograph")
    return prompt, 70_000 + i, {"animal": name, "base": name, "where": where, "light": light, "view": view}


# ------------------------------------------------------------------ model
def is_downloaded():
    return os.path.exists(os.path.join(SDXL_DIR, ".complete"))


def download(log=print, stop=None):
    """fp16 model files -> models/realvisxl (about 7 GB, resumable, with progress)."""
    if is_downloaded():
        return SDXL_DIR
    from .hfget import hf_file
    log(f"{MODEL_NAME} (photo-realistic image model, about {SIZE_GB:.0f} GB): {len(FILES)} files")
    for f in FILES:
        if stop is not None and stop.is_set():
            raise RuntimeError("stopped")
        hf_file(REPO, f, os.path.join(SDXL_DIR, *f.split("/")), log=log, what=f"{MODEL_NAME} {f}", min_bytes=1,
                stop=stop)
    with open(os.path.join(SDXL_DIR, ".complete"), "w", encoding="utf-8") as fh:
        fh.write(REPO)
    return SDXL_DIR


def ensure_packages(log=print):
    import importlib
    import importlib.util
    need = [m for m in ("diffusers", "accelerate") if importlib.util.find_spec(m) is None]
    if not need:
        return
    import subprocess
    import sys
    from . import ffmpeg_io as fio
    from .pipenv import constraint_args, pip_env
    log("  Installing the image-model libraries (first use, one time)...")
    py = sys.executable.replace("pythonw.exe", "python.exe")
    r = subprocess.run([py, "-m", "pip", "install", "--disable-pip-version-check", "diffusers>=0.35",
                        "accelerate>=1.0", *constraint_args()], env=pip_env(), capture_output=True, text=True,
                       creationflags=getattr(fio, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError("could not install diffusers/accelerate: " + (r.stdout + r.stderr)[-300:])
    importlib.invalidate_caches()


def _ready(log, stop=None):
    check_pc()
    from . import config
    if not getattr(config, "ALLOW_COLOUR_DOWNLOAD", True) and not is_downloaded():
        raise RuntimeError(f"{MODEL_NAME} is not installed - run download_models.bat (it is installed "
                           "beforehand, not while the program runs)")
    ensure_packages(log)
    if not is_downloaded():
        log(f"  {MODEL_NAME} is not on this PC yet - downloading it once (about {SIZE_GB:.0f} GB)...")
        download(log, stop)


def check_pc():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("making AI photos needs an NVIDIA graphics card (CUDA)")
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    if vram < 5.5:
        raise RuntimeError(f"making AI photos needs 6 GB+ of graphics memory (this card has {vram:.0f} GB)")
    return vram


def _pipe(log):
    if "p" in _PIPE:
        if _PIPE.get("where") == "parked":            # 🧠 parked in RAM during a video job: back on the card
            log("  AI photo model back from RAM to the graphics card…")
            _PIPE["p"].to("cuda")
            _PIPE["where"] = "cuda"
        return _PIPE["p"]
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
    vram = check_pc()
    log(f"  Loading {MODEL_NAME} - about a minute...")
    p = StableDiffusionXLPipeline.from_pretrained(SDXL_DIR, torch_dtype=torch.float16, variant="fp16",
                                                  use_safetensors=True)
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True)
    p.set_progress_bar_config(disable=True)
    if vram >= 10:
        p.to("cuda")                      # 12 GB cards (e.g. RTX 4070): everything on the card, fastest
        _PIPE["where"] = "cuda"
    else:
        p.enable_model_cpu_offload()      # 🧠 8 GB cards: the parts wait in RAM, only the working one is on the card
        _PIPE["where"] = "offload"
    try:
        p.enable_vae_tiling()
    except Exception:
        pass
    _PIPE["p"] = p
    return p


def release():
    """After a batch: park the model in RAM on PCs with plenty of RAM (quick next batch), otherwise let it go."""
    try:
        from . import sysprofile
        prof = sysprofile._P.get("p")
        if prof is not None and prof.park_in_ram:
            return park()
    except Exception:       # noqa
        pass
    unload()


def park():
    """🧠 A video job starts: the idle AI photo model gives its graphics memory back but stays in RAM (PCs with
    plenty of RAM), so the next batch starts in seconds instead of loading the 7 GB model again."""
    p = _PIPE.get("p")
    if p is None:
        return
    if _PIPE.get("where") == "cuda":
        try:
            p.to("cpu")
            _PIPE["where"] = "parked"
        except Exception:       # noqa
            unload()
            return
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def unload():
    _PIPE.clear()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def render(prompt, seed, size, log=print):
    """One picture (PIL RGB). A black result (rare fp16 overflow) is made again with the VAE in full precision."""
    import numpy as np
    import torch
    p = _pipe(log)
    w, h = size
    for attempt in range(2):
        with torch.inference_mode():
            im = p(prompt=prompt, negative_prompt=NEGATIVE, width=w, height=h, num_inference_steps=STEPS,
                   guidance_scale=GUIDANCE, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        if float(np.asarray(im.convert("L")).mean()) > 8 or attempt:
            return im.convert("RGB")
        log("    black picture - making it again with full-precision decoding")
        try:
            p.vae.config.force_upcast = True
        except Exception:
            try:
                p.vae.to(dtype=torch.float32)
            except Exception:
                pass


# ------------------------------------------------------------------ jobs
def _name(kind, i):
    return f"{PREFIX}{kind}_{i + 1:04d}.jpg"


def is_generated(path):
    return os.path.basename(path).lower().startswith(PREFIX)


def _record(folder, row):
    path = os.path.join(folder, CSV_NAME)
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("file") != row["file"]]
    rows.append(row)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def record_reality(path, text):
    """🌐 Note in GENERATED.csv what the reality check changed in this AI photo."""
    folder, name = os.path.split(path)
    csv_path = os.path.join(folder, CSV_NAME)
    row = {"file": name}
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("file") == name:
                    row = dict(r)
    row["reality"] = text
    _record(folder, row)


def ai_folder(kind, folder):
    """📂 Where AI photos of this kind go inside People / Objects: their own subfolder, so they are easy to look
    through and delete. Claude Colorizer AI reads the subfolders too."""
    return os.path.join(folder, AI_SUB[kind])


def tidy(folders):
    """AI photos made by an older version straight into People / Objects -> their 📂 AI subfolder (with their
    GENERATED.csv lines). Returns how many were moved."""
    moved = 0
    pat = re.compile(r"(?i)^" + re.escape(PREFIX) + r"(face|outfit|object|place|animal)_\d+\.jpg$")
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        old_csv = os.path.join(folder, CSV_NAME)
        rows = {}
        if os.path.exists(old_csv):
            with open(old_csv, encoding="utf-8", newline="") as f:
                rows = {r["file"]: r for r in csv.DictReader(f)}
        left = dict(rows)
        for f in sorted(os.listdir(folder)):
            m = pat.match(f)
            if not m:
                continue
            sub = ai_folder(m.group(1).lower(), folder)
            os.makedirs(sub, exist_ok=True)
            os.replace(os.path.join(folder, f), os.path.join(sub, f))
            if f in rows:
                _record(sub, rows[f])
                left.pop(f, None)
            moved += 1
        if moved and os.path.exists(old_csv):
            keep = [r for r in left.values()]
            if keep:
                with open(old_csv, "w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=FIELDS, restval="", extrasaction="ignore")
                    w.writeheader()
                    w.writerows(keep)
            else:
                os.remove(old_csv)
    return moved


def next_index(kind, folders):
    """The number the next picture of this kind gets: after the highest one already made in any of the folders
    (and their 📂 AI subfolders), so a new batch never repeats a picture."""
    pat = re.compile(re.escape(PREFIX + kind) + r"_(\d+)\.jpg$", re.I)
    top = 0
    for d in folders:
        for root in (d, *[os.path.join(d, x) for x in AI_SUB.values()]):
            if os.path.isdir(root):
                for f in os.listdir(root):
                    m = pat.match(f)
                    if m:
                        top = max(top, int(m.group(1)))
    return top


def shrink_all(folders, limit=None, log=print, stop=None):
    """AI pictures made before the 125 KB limit (in the folders, their 📂 AI subfolders and the 👁 preview) are
    saved smaller. Returns how many were made smaller."""
    from .example_download import save_small
    from PIL import Image
    limit = limit or MAX_BYTES
    n = 0
    for top in folders:
        if not os.path.isdir(top):
            continue
        for root, dirs, files in os.walk(top):
            for f in files:
                if stop is not None and stop.is_set():
                    return n
                p = os.path.join(root, f)
                if not (is_generated(f) and f.lower().endswith((".jpg", ".jpeg"))):
                    continue
                if os.path.getsize(p) <= limit:
                    continue
                try:
                    with Image.open(p) as im:
                        im.load()
                        img = im.convert("RGB")
                    st = os.stat(p)
                    save_small(img, p + ".part", limit=limit)
                    os.replace(p + ".part", p)
                    os.utime(p, (st.st_atime, st.st_mtime))       # same place in "newest first"
                    n += 1
                except Exception as e:      # noqa
                    log(f"  could not make {f} smaller ({type(e).__name__})")
    if n:
        log(f"  🗜 {n} older AI photo(s) saved smaller - every AI photo is now at most {limit // 1000} KB.")
    return n


# ------------------------------------------------------------------ 👁 preview before saving
DEST_NOTE = "_destination.json"          # preview file -> the People / Objects folder it is meant for


def preview_dir():
    """👁 New AI photos wait here (outside People / Objects, so Claude Colorizer AI does not learn from them yet)
    until the operator has picked which ones to keep."""
    from .config import APP_DIR                       # (not in temp: 🧹 Clear temp must not delete them)
    return os.path.join(APP_DIR, "AI photo preview")


def _numbers_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "ai_photo_numbers.json")


def _used(kind):
    """The highest picture number ever made of this kind - deleted pictures are not made again."""
    try:
        with open(_numbers_file(), encoding="utf-8") as f:
            return int(json.load(f).get(kind, 0))
    except Exception:
        return 0


def _set_used(kind, top):
    path = _numbers_file()
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        d = {}
    if top > int(d.get(kind, 0)):
        d[kind] = top
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(path + ".tmp", path)


def _dest_note(holding):
    try:
        with open(os.path.join(holding, DEST_NOTE), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_note(holding, note):
    path = os.path.join(holding, DEST_NOTE)
    if not note:
        if os.path.exists(path):
            os.remove(path)
        return
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(note, f, indent=1)
    os.replace(path + ".tmp", path)


def _rows(folder):
    path = os.path.join(folder, CSV_NAME)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def _drop_rows(folder, names):
    rows = _rows(folder)
    left = [r for n, r in rows.items() if n not in set(names)]
    path = os.path.join(folder, CSV_NAME)
    if len(left) == len(rows):
        return
    if not left:
        os.remove(path)
        return
    with open(path + ".tmp", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(left)
    os.replace(path + ".tmp", path)


def pending(holding=None):
    """👁 AI photos still waiting for the operator's decision: [(path, People/Objects folder), …], oldest first."""
    holding = holding or preview_dir()
    if not os.path.isdir(holding):
        return []
    note = _dest_note(holding)
    out = []
    for f in sorted(os.listdir(holding)):
        if is_generated(f) and f.lower().endswith(".jpg") and f in note:
            out.append((os.path.join(holding, f), note[f]))
    return out


def keep(paths, holding=None, log=print):
    """✓ Move the chosen preview photos into their People / Objects 📂 AI subfolder (with their GENERATED.csv line).
    Returns the saved files."""
    from .example_import import MAX_PER_FOLDER, count_photos
    holding = holding or preview_dir()
    note, rows = _dest_note(holding), _rows(holding)
    saved, done = [], []
    pat = re.compile(r"(?i)^" + re.escape(PREFIX) + r"(face|outfit|object|place|animal)_\d+\.jpg$")
    for p in paths:
        name = os.path.basename(p)
        m, folder = pat.match(name), note.get(name)
        if not m or not folder or not os.path.exists(p):
            continue
        sub = ai_folder(m.group(1).lower(), folder)
        if count_photos(sub) >= MAX_PER_FOLDER:            # every 📂 AI folder holds up to 10000 pictures
            log(f"  {os.path.basename(sub)} already has {MAX_PER_FOLDER} photos - {name} stays in the preview.")
            continue
        os.makedirs(sub, exist_ok=True)
        dest = os.path.join(sub, name)
        os.replace(p, dest)
        _record(sub, rows.get(name) or {"file": name, "kind": m.group(1).lower(), "model": REPO,
                                         "licence": LICENCE})
        saved.append(dest)
        done.append(name)
    _drop_rows(holding, done)
    _save_note(holding, {k: v for k, v in note.items() if k not in set(done)})
    return saved


def discard(paths, holding=None):
    """🗑 Delete preview photos the operator doesn't want. Returns how many were deleted."""
    holding = holding or preview_dir()
    note, gone = _dest_note(holding), []
    for p in paths:
        name = os.path.basename(p)
        try:
            os.remove(os.path.join(holding, name))
        except FileNotFoundError:
            pass
        gone.append(name)
    _drop_rows(holding, gone)
    _save_note(holding, {k: v for k, v in note.items() if k not in set(gone)})
    return len(gone)


def make(kind, count, folder, log=print, progress=None, stop=None, renderer=None, others=(), reality=True,
         fetch=None, holding=None):
    """Make `count` (1-1000) AI photos of `kind` ("face" or "outfit") into `folder` (People or Objects).
    The mix continues where the last batch stopped. Afterwards (reality=True) every new photo is checked against
    real photos from the web and its colours are made realistic (reality_check.py). Returns the files made.
    👁 With `holding` the photos are made into that preview folder instead; keep() / discard() decide later."""
    from .example_download import save_small
    from .example_import import MAX_PER_FOLDER, count_photos
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    count = max(1, min(MAX_AT_ONCE, int(count)))
    os.makedirs(folder, exist_ok=True)
    tidy([folder, *others])                            # older AI photos -> their 📂 subfolders
    note = _dest_note(holding) if holding else {}
    waiting = sum(1 for f, v in note.items() if v == folder and f.lower().startswith(f"{PREFIX}{kind}_"))
    room = MAX_PER_FOLDER - count_photos(ai_folder(kind, folder)) - waiting    # 📂 each AI folder: up to 10000
    if room <= 0:
        raise RuntimeError(f"the {AI_SUB[kind]} folder already has {MAX_PER_FOLDER} photos - the most it can hold")
    if count > room:
        log(f"  Only {room} more photo(s) fit in that folder ({MAX_PER_FOLDER} at most) - making {room}.")
        count = room
    start = next_index(kind, [folder, *others])
    if holding:                                        # 👁 deleted preview photos are never made again
        start = max(start, next_index(kind, [holding]), _used(kind))
    if renderer is None:
        _ready(log, stop)
        renderer = render
    what = WHAT[kind]
    sub = holding or ai_folder(kind, folder)
    os.makedirs(sub, exist_ok=True)
    where = ("the preview - you choose which to keep" if holding
             else f"{os.path.basename(folder)}\\{AI_SUB[kind]}")
    log(f"🎨 Making {count} AI {what} photo(s) (numbers {start + 1}-{start + count}) into {where} - roughly "
        "5-10 seconds each on an RTX 4070.")
    prompt_of, size = {"face": (face_prompt, FACE_SIZE), "outfit": (outfit_prompt, OUTFIT_SIZE),
                       "object": (object_prompt, OBJECT_SIZE), "place": (place_prompt, PLACE_SIZE),
                       "animal": (animal_prompt, ANIMAL_SIZE)}[kind]
    made = []
    for k in range(count):
        if stop is not None and stop.is_set():
            log("  Stopped - press Make again to carry on with new pictures.")
            break
        i = start + k
        prompt, seed, _ = prompt_of(i)
        name = _name(kind, i)
        dest = os.path.join(sub, name)
        im = renderer(prompt, seed, size, log)
        save_small(im, dest + ".part", limit=MAX_BYTES)
        os.replace(dest + ".part", dest)
        _record(sub, {"file": name, "kind": kind, "prompt": prompt, "seed": seed, "model": REPO,
                         "licence": LICENCE})
        made.append(dest)
        if holding:
            _set_used(kind, i + 1)
            note[name] = folder
            _save_note(holding, note)
        if progress:
            progress(k + 1, count, what)
    log(f"  ✓ {len(made)} AI {what} photo(s) made.")
    if made and reality and not (stop is not None and stop.is_set()):
        release()                        # the graphics memory is not needed for the check
        from .reality_check import check
        try:
            check(made, log=log, progress=progress, stop=stop, fetch=fetch)
        except Exception as e:      # noqa - the photos stay as they are; 🌐 Check against real photos later
            log(f"  Reality check not done ({type(e).__name__}: {str(e)[:100]})")
    return made
