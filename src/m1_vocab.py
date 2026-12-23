"""Module 1 vocabulary: concept set T (400 words, 17 categories, stratified) and
the five probe strategies' word sets. Everything frozen to JSON after the
spaced-form single-token filter (module-0 rule). Probe sets are disjoint from T
(notes §8.5); random/highfreq are also mutually disjoint to keep strategies distinct.

Run: python -m src.m1_vocab
"""

import json
import math
import random
from datetime import date
from pathlib import Path

from src.extract import load_model
from src.vocab import is_single_token_spaced

DATA = Path(__file__).resolve().parent.parent / "data"

CONCEPT_CATEGORIES = {
    "animals": """dog cat horse bird fish lion tiger bear wolf snake elephant monkey rabbit deer fox
        sheep goat pig cow chicken duck goose frog turtle spider ant bee butterfly mouse rat squirrel
        whale dolphin shark eagle owl crow pigeon parrot bat crab snail worm octopus lobster camel
        donkey zebra giraffe kangaroo panda leopard cheetah""",
    "tools": """hammer knife screwdriver saw drill wrench shovel needle scissors brush axe nail screw
        bolt pliers chisel clamp ladder rope chain hook anchor gear lever pulley hinge lock key
        flashlight candle match glue tape ruler compass pencil pen eraser chalk pin""",
    "foods": """bread cheese apple rice meat milk sugar salt egg soup butter honey potato tomato carrot
        onion garlic pepper bean pea corn wheat flour cake cookie candy chocolate coffee tea juice
        wine beer banana orange grape lemon peach pear plum cherry melon strawberry yogurt cream
        sauce oil vinegar spice herb nut""",
    "professions": """doctor teacher lawyer farmer nurse engineer writer painter singer judge police
        soldier chef waiter driver pilot sailor tailor baker butcher plumber electrician carpenter
        mechanic scientist professor student accountant manager actor dancer musician photographer
        gardener fisherman banker clerk secretary librarian""",
    "body": """hand foot head eye ear mouth arm leg finger heart nose tooth tongue hair skin bone blood
        brain neck shoulder knee elbow chest stomach back throat lip chin forehead muscle nerve lung
        liver kidney vein joint skull rib hip wrist ankle""",
    "abstract": """justice freedom truth beauty time death love war peace power knowledge wisdom courage
        fear hope faith honor duty pride shame guilt joy anger sorrow happiness sadness pain pleasure
        dream reality memory thought idea concept reason logic belief doubt trust chance fate luck
        destiny nature culture art science history future""",
    "clothing": """shirt pants dress skirt coat jacket hat cap shoe boot sock glove scarf belt tie suit
        sweater jeans shorts underwear uniform robe sandal slipper helmet crown veil apron pocket
        button zipper collar sleeve hood purse wallet glasses watch ring necklace earring bracelet""",
    "furniture": """table chair bed sofa desk lamp shelf drawer cabinet mirror curtain carpet rug pillow
        blanket towel clock vase frame picture door window wall floor ceiling roof stairs fence gate
        garage basement attic bathroom bedroom toilet sink shower bathtub fridge stove microwave
        washer dryer broom mop bucket""",
    "vehicles": """car truck bus train airplane boat ship bicycle motorcycle taxi ambulance subway tram
        helicopter rocket van jeep wagon cart trailer sled canoe kayak yacht ferry scooter tractor
        crane tire engine brake steering highway street bridge tunnel station airport harbor dock""",
    "plants_nature": """tree flower grass leaf branch root seed fruit bush rose tulip daisy sunflower
        lily oak pine maple birch willow palm cactus fern moss mushroom vine weed forest jungle meadow
        field valley mountain hill river lake ocean beach island desert rain snow wind storm cloud""",
    "buildings": """house building tower castle church temple school hospital hotel restaurant shop
        store market mall office factory farm barn warehouse museum library theater cinema stadium
        gym prison jail palace hut cabin cottage tent park zoo playground monastery dormitory
        laboratory observatory lighthouse windmill""",
    "sports_games": """football soccer basketball baseball tennis golf volleyball hockey cricket rugby
        boxing swimming running cycling skiing skating surfing climbing hiking fishing hunting chess
        cards dice puzzle toy doll kite balloon racket goal medal trophy champion coach referee
        player team race marathon gymnastics wrestling""",
    "music_arts": """music song piano guitar violin drum flute trumpet saxophone cello harp banjo melody
        rhythm harmony chord band orchestra choir concert opera ballet sculpture poem poetry novel
        story essay drama comedy tragedy cartoon movie film radio television camera instrument
        speaker microphone record album stage audience""",
    "kitchen": """spoon fork plate bowl cup mug glass bottle pot pan toaster blender mixer kettle teapot
        pitcher tray napkin tablecloth dish saucer jug ladle spatula whisk grater peeler colander
        corkscrew canister casserole saucepan skillet wok recipe menu meal breakfast lunch dinner
        snack dessert""",
    "emotions": """happy sad angry afraid surprised disgusted calm nervous excited bored tired proud
        ashamed jealous grateful hopeful lonely confused curious brave honest kind gentle cruel
        selfish generous patient lazy clever stupid wise foolish silly serious funny polite rude
        friendly hostile shy bold quiet""",
    "school_science": """book notebook paper calculator computer screen keyboard printer internet
        website email password file folder document lesson homework exam grade university college
        lecture seminar experiment theory hypothesis equation formula graph chart diagram map atlas
        globe dictionary encyclopedia test class""",
    "verbs": """run walk jump swim fly crawl climb sing speak talk whisper shout cry laugh smile frown
        eat drink sleep wake sit stand read write draw cook bake boil fry cut chop mix pour wash clean
        sweep wipe open close push pull throw catch kick hug kiss hold carry lift drop break fix
        build create""",
}

# NSM semantic primes (Wierzbicka), single-word English exponents. Multiword
# exponents ("don't want", "there is", "a long time") mapped to their single-word
# carrier or omitted; ~63 candidates before filtering.
NSM_PRIMES = """i you someone something people body kind part this same other else one two some all much
    many little few good bad big small know think want feel see hear say words true do happen move
    touch somewhere live die time now before after long short moment place here above below far near
    side inside not maybe can because if very more like"""

N_CONCEPTS = 400
N_PROBES = {"highfreq": 500, "random": 500}
GREEDY_POOL = 200


def _words(text: str) -> list[str]:
    return text.split()


def build_concepts(model, seed: int = 42) -> dict:
    """Filter each category, then stratified-sample to N_CONCEPTS and split A/B 80/20."""
    rng = random.Random(seed)
    filtered: dict[str, list[str]] = {}
    seen: set[str] = set()
    for cat, text in CONCEPT_CATEGORIES.items():
        kept = []
        for w in _words(text):
            if w in seen:
                continue
            seen.add(w)
            if is_single_token_spaced(model, w):
                kept.append(w)
        filtered[cat] = kept

    quota = math.ceil(N_CONCEPTS / len(filtered))
    sampled: dict[str, list[str]] = {}
    leftovers: list[str] = []
    for cat, ws in filtered.items():
        ws = ws.copy()
        rng.shuffle(ws)
        take = min(quota, len(ws))
        sampled[cat] = sorted(ws[:take])
        leftovers += ws[take:]
    total = sum(len(ws) for ws in sampled.values())
    if total < N_CONCEPTS:                      # top up from leftovers
        rng.shuffle(leftovers)
        need = N_CONCEPTS - total
        extra = sorted(leftovers[:need])
        sampled["_extra"] = extra
    concepts = sorted({w for ws in sampled.values() for w in ws})[:N_CONCEPTS]
    concept_set = set(concepts)

    # A/B split, stratified by category (80/20, min 1 in B per category)
    split_a, split_b = [], []
    for cat, ws in sampled.items():
        ws = [w for w in ws if w in concept_set]
        rng.shuffle(ws)
        n_b = max(1, round(len(ws) * 0.2))
        split_b += ws[:n_b]
        split_a += ws[n_b:]
    return {"categories": {c: [w for w in ws if w in concept_set] for c, ws in sampled.items()},
            "all": concepts,
            "split_A": sorted(split_a), "split_B": sorted(split_b),
            "filtered_counts": {c: len(ws) for c, ws in filtered.items()}}


def build_probes(model, concept_set: set[str], seed: int = 42) -> dict:
    from wordfreq import top_n_list
    freq = top_n_list("en", 9000)
    single = [w for w in freq if w.isalpha() and is_single_token_spaced(model, w)]
    avail = [w for w in single if w not in concept_set]

    highfreq = avail[:N_PROBES["highfreq"]]
    highfreq_set = set(highfreq)

    rng = random.Random(seed)
    mid = [w for w in avail[1000:] if w not in highfreq_set]
    random_probes = sorted(rng.sample(mid, min(N_PROBES["random"], len(mid))))

    nsm = [w for w in _words(NSM_PRIMES)
           if w not in concept_set and is_single_token_spaced(model, w)]

    pool_src = [w for w in avail[500:2500] if w not in highfreq_set]
    greedy_pool = sorted(rng.sample(pool_src, min(GREEDY_POOL, len(pool_src))))

    return {"highfreq": highfreq, "random": random_probes, "nsm": sorted(nsm),
            "greedy_pool": greedy_pool}


def main():
    model = load_model("gpt2-small")
    concepts = build_concepts(model)
    concept_set = set(concepts["all"])
    probes = build_probes(model, concept_set)

    out = {
        "metadata": {"tokenizer": "gpt2", "created": str(date.today()), "seed": 42,
                     "filter": "spaced-form single-token (module-0 rule)",
                     "n_concepts": len(concepts["all"]),
                     "n_split_A": len(concepts["split_A"]), "n_split_B": len(concepts["split_B"]),
                     "disjointness": "all probe sets disjoint from concepts (notes §8.5)"},
        "concepts": concepts,
        "probes": probes,
    }
    (DATA / "module1_vocab.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    print(f"concepts: {len(concepts['all'])} (A {len(concepts['split_A'])} / B {len(concepts['split_B'])})")
    print("per-category kept:", {c: len(v) for c, v in concepts["categories"].items()})
    print(f"probes: highfreq {len(probes['highfreq'])}, random {len(probes['random'])}, "
          f"nsm {len(probes['nsm'])}, greedy_pool {len(probes['greedy_pool'])}")
    for name, ps in probes.items():
        overlap = concept_set & set(ps)
        assert not overlap, f"{name} overlaps concepts: {overlap}"
    print("disjointness OK")


if __name__ == "__main__":
    main()
