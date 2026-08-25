import json

records = [
    {
        "id": "2401.00001",
        "title": "Sector Rotation by Factor Model and Fundamental Analysis",
        "abstract": "This study presents an analytical approach to sector rotation, leveraging both factor models and fundamental metrics.",
        "authors": ["Runjia Yang", "Beining Shi"],
        "versions": [
            {"created": "Sat, 18 Nov 2023 05:01:37 GMT"}
        ],
        "journal-ref": None,
        "categories": "q-fin.PM"
    },
    {
        "id": "2401.00002",
        "title": "Prompt emission of relativistic protons up to GeV energies from M6.4-class solar flare on July 17, 2023",
        "abstract": "We show evidence of particle acceleration at GEV energies associated directly with protons from the prompt emission of a long-duration M6-class solar flare on July 17, 2023.",
        "authors": ["Carlos Navia", "Marcel Oliveira", "Andre Nepomuceno"],
        "versions": [
            {"created": "Tue, 28 Nov 2023 14:55:21 GMT"}
        ],
        "journal-ref": "Braz J Phys 54, 249 (2024)",
        "categories": "astro-ph.SR"
    },
    {
        "id": "2401.00003",
        "title": "Generative Inverse Design of Metamaterials with Functional Responses by Interpretable Learning",
        "abstract": "Metamaterials with functional responses can exhibit varying properties under different conditions. This work addresses the rapid inverse design of such metamaterials.",
        "authors": [
            "Wei Wayne Chen",
            "Rachel Sun",
            "Doksoo Lee",
            "Carlos M. Portela",
            "Wei Chen"
        ],
        "versions": [
            {"created": "Fri, 8 Dec 2023 04:24:03 GMT"}
        ],
        "journal-ref": None,
        "categories": "physics.optics cs.LG"
    }
]

path = r".\data\test-metadata.jsonl"

with open(path, "w", encoding="utf-8", newline="\n") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Created:", path)
print("Records:", len(records))