"""Top six rows of held-out game maps. Rotate for the other seat.

# outside, . procedural, ^ fixed ridge, + fixed cover, = fixed open.
The source links describe the historical motifs. Geometry is designed for the game.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Battlefield:
    name: str
    description: str
    source: str
    rows: tuple[str, ...]
    obstacle_kind: str = "void"


BATTLES = {
    "arcole": Battlefield(
        "Arcole (1796 · Marsh Causeways)",
        "The marshes by the Alpone become two raised paths that meet on a short crossing.",
        "https://www.napoleon-series.org/military-info/virtual/c_arcola.html",
        ("#..........#", "#..........#", "#..........#", "##........##", "##..=##=..##", "####====####"),
        "river",
    ),
    "rivoli": Battlefield(
        "Rivoli (1797 · Adige Gorge)",
        "A stepped edge and a ridge trace the rim of the plateau over the Adige.",
        "https://empirenapoleon.com/en/batailles/rivoli",
        ("..........##", "..........##", ".........###", ".......^^###", "......^#####", "......^#####"),
        "cliff",
    ),
    "marengo": Battlefield(
        "Marengo (1800 · Fontanone Plain)",
        "Short gaps across the plain suggest bends in the Fontanone stream.",
        "https://empirenapoleon.com/en/batailles/marengo",
        ("............", "............", "............", "............", ".###........", "....##..##.."),
        "river",
    ),
    "salamanca": Battlefield(
        "Salamanca (1812 · The Arapiles)",
        "Two compact patches of high ground recall the twin Arapiles hills.",
        "https://www.nam.ac.uk/explore/battle-salamanca",
        ("##........##", "#..........#", "............", "............", "...^^.......", "...^........"),
    ),
    "lodi": Battlefield(
        "Lodi (1796 · Adda Bridge)",
        "A narrow bridge over the Adda connects two broad banks.",
        "https://www.napoleon.org/en/magazine/places/lodi-2",
        ("............", "............", "............", "............", "............", "#####==#####"),
        "river",
    ),
    "pyramids": Battlefield(
        "Pyramids (1798 · Nile Bank)",
        "A long open strip runs beside a curved boundary inspired by the Nile at Embabeh.",
        "https://empirenapoleon.com/en/batailles/pyramides",
        ("........####", ".........###", ".........###", "..===.....##", "..===......#", "...===.....#"),
    ),
    "eylau": Battlefield(
        "Eylau (1807 · Frozen Ponds)",
        "Two open patches stand for frozen ponds between parallel ridges.",
        "https://empirenapoleon.com/en/batailles/eylau",
        ("#..........#", "............", "............", "...^^^^.....", ".===........", "#==........."),
    ),
    "dresden": Battlefield(
        "Dresden (1813 · Elbe Districts)",
        "Blocks of urban cover follow a bend inspired by the Elbe through Dresden.",
        "https://www.historyofwar.org/articles/battles_dresden_26_aug.html",
        ("#..........#", "#...........", "............", "...++..++...", "##.++.......", "###........."),
    ),
    "ligny": Battlefield(
        "Ligny (1815 · Village Chain)",
        "Small patches of cover mark a chain of villages along a winding brook.",
        "https://www.napoleon-empire.org/en/battles/ligny.php",
        ("............", "............", "............", ".........++.", "..++...##...", "##..++#....#"),
        "river",
    ),
    "corunna": Battlefield(
        "Corunna (1809 · Elviña Ridge)",
        "A ridge runs down to a pocket of village cover inspired by Elviña.",
        "https://www.peninsularwar.org/coruna.htm",
        ("###.......##", "##........##", "#..........#", "#..^^^......", "......^++...", ".......+...."),
    ),
    "vimeiro": Battlefield(
        "Vimeiro (1808 · Coastal Heights)",
        "A coastal ridge stretches from the edge of the board towards Vimeiro.",
        "https://peninsularwar.org/vimeiro.htm",
        ("##..........", "##..........", "###.........", "###^^.......", "##...^^.....", "#......+...."),
    ),
    "talavera": Battlefield(
        "Talavera (1809 · Flank Hill)",
        "A hill on one side of a broad field becomes a raised spur on each half.",
        "https://durhamrecordoffice.org.uk/catalogue-item/?ImagesOnly=&ItemID=169785&PageNum=53&Variations=",
        ("############", "#...........", "#...........", "...........#", ".^^........#", ".^^.......##"),
    ),
    "busaco": Battlefield(
        "Buçaco (1810 · Long Crest)",
        "A continuous diagonal crest recalls the long Buçaco ridge.",
        "https://collection.nam.ac.uk/detail.php?acc=1951-02-36--1",
        ("##........##", "##........##", "##.........#", "##.^^......#", "#....^^....#", "#......^...#"),
        "cliff",
    ),
    "badajoz": Battlefield(
        "Badajoz (1812 · Walled City)",
        "The fortified city on the Guadiana inspires two angular enclosures with narrow gates.",
        "https://www.napoleon-series.org/military-info/battles/1812/Peninsula/Badajoz/c_salaberry.html",
        ("##........##", "#..........#", "............", "..#..++..#..", "..##.==.##..", "....#..#...."),
    ),
    "quatre_bras": Battlefield(
        "Quatre Bras (1815 · Crossroads)",
        "Two intersecting strips of open ground mark the crossroads at Quatre Bras.",
        "https://www.napoleon-series.org/military-info/battles/1815/hundred/c_chapter3.html",
        ("####....####", "###......###", "###......###", "###..==..###", "##...==...##", "============"),
    ),
}
