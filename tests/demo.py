"""The demo page from the competition website: identities, ground truth and a prediction."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

DOCUMENT = "6200de64-4366-4eca-9623-6b371e6f1db1"
PAGE = "843eb4b1-659f-40af-b52f-5161be3a3b14"

IDENTITIES: list[dict[str, object]] = [  # the public metadata.jsonl
    {"id": 1, "name": "Jan Amos Komenský", "wikidata_id": "Q12735", "nlcr_aut": "jk01061444",
     "short_description": "Czech teacher and philosopher (1592–1670)"},
    {"id": 2, "name": "František Palacký", "wikidata_id": "Q159642", "nlcr_aut": "jk01091537",
     "short_description": "Czech historian (1798–1876)"},
    {"id": 3, "name": "Josef Jungmann", "wikidata_id": "Q508939", "nlcr_aut": "jk01052183",
     "short_description": "Czech linguist and poet (1773–1847)"},
    {"id": 4, "name": "Jan Evangelista Purkyně", "wikidata_id": "Q159542",
     "nlcr_aut": "jk01101764", "short_description": "Czech physiologist (1787–1869)"},
    {"id": 5, "name": "Bedřich Smetana", "wikidata_id": "Q48173", "nlcr_aut": "jk01120043",
     "short_description": "Czech composer (1824–1884)"},
    {"id": 6, "name": "Ján Kollár", "wikidata_id": "Q220550", "nlcr_aut": "jk01061359",
     "short_description": "Slovak poet writing in Czech (1793–1852)"},
]  # fmt: skip

# On the page but not in the public metadata: participants have to discover them.
HIDDEN_IDENTITIES: list[dict[str, object]] = [
    {"id": 7, "name": "Josef Mánes", "wikidata_id": "Q955415", "nlcr_aut": "jk01080037",
     "short_description": "Czech painter (1820–1871)"},
    {"id": 8, "name": "Karel Havlíček Borovský", "wikidata_id": "Q452084",
     "nlcr_aut": "jk01040361", "short_description": "Czech journalist and writer (1821–1856)"},
]  # fmt: skip

GROUND_TRUTH: list[dict[str, object]] = [
    {"id": 1, "top": 77, "left": 151, "height": 282, "width": 182, "type": "face"},
    {"id": 1, "top": 516, "left": 83, "height": 55, "width": 376, "type": "mention"},
    {"id": 3, "top": 118, "left": 665, "height": 260, "width": 210, "type": "face"},
    {"id": 3, "top": 519, "left": 648, "height": 53, "width": 315, "type": "mention"},
    {"id": 4, "top": 656, "left": 171, "height": 256, "width": 193, "type": "face"},
    {"id": 4, "top": 1068, "left": 114, "height": 59, "width": 326, "type": "mention"},
    {"id": 6, "top": 632, "left": 681, "height": 309, "width": 225, "type": "face"},
    {"id": 6, "top": 1063, "left": 683, "height": 57, "width": 243, "type": "mention"},
    {"id": 7, "top": 1177, "left": 168, "height": 291, "width": 206, "type": "face"},
    {"id": 7, "top": 1630, "left": 142, "height": 53, "width": 265, "type": "mention"},
    {"id": 8, "top": 1232, "left": 724, "height": 267, "width": 190, "type": "face"},
    {"id": 8, "top": 1624, "left": 646, "height": 57, "width": 309, "type": "mention"},
]

# Example prediction: Jungmann's face with the wrong ID (5), an extra box over Jungmann's name
# (IoU 0.36; the better-fitting box takes that name, so the extra one pairs with nothing and
# is ignored), Kollár's face missed, Havlíček split over two new IDs (102, 103), Mánes found
# under new ID 101.
PREDICTIONS: list[dict[str, object]] = [
    {"id": 1, "top": 67, "left": 163, "height": 296, "width": 190},
    {"id": 1, "top": 519, "left": 77, "height": 51, "width": 386},
    {"id": 5, "top": 136, "left": 651, "height": 254, "width": 220},
    {"id": 3, "top": 517, "left": 652, "height": 55, "width": 307},
    {"id": 3, "top": 519, "left": 798, "height": 53, "width": 200},
    {"id": 4, "top": 666, "left": 179, "height": 264, "width": 187},
    {"id": 4, "top": 1070, "left": 116, "height": 57, "width": 332},
    {"id": 6, "top": 1065, "left": 679, "height": 57, "width": 251},
    {"id": 101, "top": 1183, "left": 158, "height": 283, "width": 220},
    {"id": 101, "top": 1629, "left": 147, "height": 56, "width": 259},
    {"id": 102, "top": 1220, "left": 730, "height": 277, "width": 186},
    {"id": 103, "top": 1627, "left": 643, "height": 54, "width": 318},
]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
