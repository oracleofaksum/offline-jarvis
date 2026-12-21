#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministically generate the 200-document developer corpus in samples/corpus_200/.

Output (exactly 200 files):
  - 40 multi-page PDFs (pdf_001..pdf_040), 2 or 3 pages each, Helvetica text layers
  - 80 Markdown notes (md_001..md_080)
  - 80 plain-text files (txt_001..txt_080) in English, Amharic, Afaan Oromo and Tigrinya

Uses only the Python standard library. Re-running produces byte-identical files.

Usage:
    python3 scripts/generate_corpus.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "samples" / "corpus_200"

TOPICS = [
    ("Offline AI Assistants", "An offline AI assistant keeps every model, index and document on the local computer, so no question or file ever leaves the device."),
    ("Local Language Models", "A quantized 3 billion parameter language model runs on a CPU with about 2 GB of weights and answers questions without a network connection."),
    ("Document Ingestion", "Document ingestion reads text, Markdown, PDF and image files, extracts text per page, and records the source filename with each chunk."),
    ("Optical Character Recognition", "OCR converts scanned pages and photographs into text. Tesseract supports English and Amharic when both trained data files are installed."),
    ("Ethiopic Script", "The Ethiopic script, also called Ge'ez script, is an abugida used to write Amharic and Tigrinya, where each symbol represents a consonant plus a vowel."),
    ("Page-Aware Chunking", "Page-aware chunking splits long pages into overlapping chunks while never merging text from two different pages, which keeps page citations exact."),
    ("SQLite Document Registry", "SQLite in WAL mode stores document metadata and chunks in a single local file and detects duplicate uploads by SHA-256 content hash."),
    ("Vector Search with LanceDB", "Embedded LanceDB stores vectors on local disk and finds the nearest chunks to a query vector without running a separate database server."),
    ("Retrieval Encoder", "A retrieval encoder turns questions and passages into vectors so that semantically similar passages can be found even when the wording differs."),
    ("Relevance Ranker", "A relevance ranker scores the candidate passages returned by retrieval and reorders them so the most relevant evidence is read first."),
    ("BM25 Keyword Search", "BM25 ranks documents by term frequency and inverse document frequency, which works well for exact names, codes and rare technical terms."),
    ("Hybrid Retrieval", "Hybrid retrieval combines BM25 keyword scores with vector similarity, then applies a relevance ranker to the merged candidate list."),
    ("Source Citations", "A citation names the source filename and the exact page number, allowing a reader to verify an answer against the original document."),
    ("Prompt Injection Defense", "Documents can contain hidden instructions. A safe assistant treats document text as data, not as commands, and ignores instructions found inside files."),
    ("Personal Data Redaction", "Personal data such as phone numbers and identification numbers can be masked before text is stored or shown in an answer."),
    ("Arduino Microcontrollers", "An Arduino Uno uses an ATmega328P microcontroller running at 16 MHz with 32 KB of flash memory and 2 KB of SRAM."),
    ("Serial Communication", "Arduino boards exchange data with a computer over USB serial, commonly at 9600 baud, sending one line of sensor readings at a time."),
    ("Temperature Sensors", "The DHT22 sensor measures temperature from -40 to 80 degrees Celsius with an accuracy of plus or minus 0.5 degrees and humidity from 0 to 100 percent."),
    ("Soil Moisture Sensors", "A capacitive soil moisture sensor outputs an analog voltage that falls as the soil becomes wetter, which helps schedule irrigation."),
    ("Ultrasonic Distance Sensors", "The HC-SR04 ultrasonic sensor measures distance from about 2 cm to 400 cm by timing the echo of a 40 kHz sound pulse."),
    ("Light Sensors", "A light dependent resistor lowers its resistance as light increases, and a voltage divider turns that change into a readable analog value."),
    ("Solar Photovoltaic Panels", "A solar panel converts sunlight into direct current. A 100 watt panel in full sun can produce roughly 400 to 500 watt-hours per day."),
    ("Battery Storage", "Deep-cycle batteries store solar energy for night use. Lithium iron phosphate batteries tolerate deeper discharge than lead-acid batteries."),
    ("Charge Controllers", "MPPT charge controllers adjust the panel operating point to harvest more energy, often 10 to 30 percent more than basic PWM controllers."),
    ("Inverters", "An inverter converts battery direct current into alternating current for household appliances, and pure sine wave inverters suit sensitive electronics."),
    ("Off-Grid System Sizing", "Sizing an off-grid system starts from the daily energy demand in watt-hours, then adds margins for cloudy days and conversion losses."),
    ("Energy Efficient Lighting", "LED lamps use far less energy than incandescent bulbs, which lets a small solar kit light a classroom for several hours each evening."),
    ("Rainwater Harvesting", "Rainwater harvesting collects roof runoff into tanks. One square meter of roof yields about one liter of water for every millimeter of rainfall."),
    ("Drip Irrigation", "Drip irrigation delivers water directly to plant roots through small emitters, reducing water use compared with flood irrigation."),
    ("Soil Health", "Compost and crop rotation restore organic matter in soil, improving water retention and nutrient supply for smallholder farms."),
    ("Teff Cultivation", "Teff is a staple cereal of Ethiopia used to make injera. It grows well in the highlands and tolerates both drought and waterlogging."),
    ("Coffee Production", "Ethiopia is the birthplace of Arabica coffee. Coffee grows best in shaded highland areas between about 1,500 and 2,200 meters above sea level."),
    ("Maize and Sorghum", "Maize and sorghum are important food crops. Sorghum is especially valued in dry lowland areas because of its drought tolerance."),
    ("Livestock Care", "Regular vaccination, clean water and shelter protect cattle, sheep and goats from common diseases in rural areas."),
    ("Beekeeping", "Traditional and modern hives both produce honey and beeswax, and bees also pollinate crops and wild plants."),
    ("Hand Washing", "Washing hands with soap and water for at least 20 seconds reduces the spread of diarrheal and respiratory infections."),
    ("Safe Drinking Water", "Boiling water for one minute, or treating it with chlorine, kills most disease-causing organisms in drinking water."),
    ("Vaccination Schedules", "Routine childhood vaccines protect against measles, polio, tuberculosis and other diseases, and should follow the national schedule."),
    ("Malaria Prevention", "Sleeping under insecticide-treated bed nets and removing standing water near homes reduce mosquito bites and malaria transmission."),
    ("Maternal Health", "Regular antenatal checkups help detect complications early and support healthy pregnancies and safe deliveries."),
    ("Nutrition Basics", "A balanced diet includes grains, legumes, vegetables, fruit and some animal protein. Vitamin A and iron are important for children."),
    ("First Aid Basics", "For minor burns, cool the area with clean running water for about 10 to 20 minutes and avoid applying ice directly."),
    ("Ethiopian Highlands", "The Ethiopian Highlands cover much of the central and northern country, with many peaks above 3,000 meters and a temperate climate."),
    ("The Simien Mountains", "The Simien Mountains National Park is home to the gelada baboon and the Walia ibex, and includes Ras Dashen, the highest peak in Ethiopia."),
    ("The Great Rift Valley", "The East African Rift Valley crosses Ethiopia from northeast to southwest and holds a chain of lakes including Ziway, Langano and Abaya."),
    ("Lake Tana and the Blue Nile", "Lake Tana is the largest lake in Ethiopia and the source of the Blue Nile, which flows toward Sudan and joins the White Nile in Khartoum."),
    ("The Danakil Depression", "The Danakil Depression in northeastern Ethiopia is one of the hottest and lowest places on Earth, with salt flats and active volcanoes."),
    ("Addis Ababa", "Addis Ababa, founded in 1886, is the capital of Ethiopia and sits at about 2,355 meters above sea level."),
    ("Aksum", "Aksum was the center of an ancient kingdom and is known for its tall carved stone obelisks, or stelae."),
    ("Lalibela Rock-Hewn Churches", "The rock-hewn churches of Lalibela were carved from solid rock in the 12th and 13th centuries and remain active places of worship."),
    ("The Battle of Adwa", "On 1 March 1896, Ethiopian forces defeated an Italian army at Adwa, preserving the country's independence."),
    ("The Ethiopian Calendar", "The Ethiopian calendar has 12 months of 30 days plus a 13th month of 5 or 6 days, and runs about 7 to 8 years behind the Gregorian calendar."),
    ("Ethiopian New Year", "Enkutatash, the Ethiopian New Year, falls on 11 September, or on 12 September in the year before a Gregorian leap year."),
    ("Linux Command Line Basics", "The Linux shell lists files with ls, changes folders with cd, and shows disk usage with df and du."),
    ("Python Virtual Environments", "A Python virtual environment keeps project packages separate from the system installation and is created with python3 -m venv."),
    ("Git Version Control", "Git records snapshots of source code. Commits describe changes, and branches let developers work on features in parallel."),
    ("Docker Containers", "Containers package an application with its dependencies so it runs the same way on different machines."),
    ("Computer Memory", "RAM holds data for running programs and is cleared when power is lost, while storage such as SSDs keeps files permanently."),
    ("CPU Performance", "CPU performance depends on clock speed, core count and cache size. Running several models at once can exhaust CPU time and memory."),
    ("Backup Strategies", "The 3-2-1 backup rule keeps three copies of data on two kinds of media, with one copy stored off site."),
    ("Local Networks", "A local area network can connect classroom computers to one server without any internet connection."),
    ("Raspberry Pi Computers", "A Raspberry Pi is a small single-board computer that can host local services such as a file server or sensor dashboard."),
    ("Offline Education", "Offline learning platforms let schools share textbooks and lessons on local servers when internet access is unavailable or expensive."),
    ("Digital Libraries", "A digital library organizes scanned books and documents with metadata so students can search by title, topic or language."),
    ("Machine Translation", "Machine translation converts text between languages. Small neural translation models can run locally on a CPU."),
    ("Speech Recognition", "Offline speech recognition turns recorded speech into text, which lets users ask questions by voice."),
    ("Speech Synthesis", "Speech synthesis converts text into spoken audio, making information accessible to users who cannot read the screen."),
    ("Model Context Protocol", "The Model Context Protocol lets an assistant call local tools, such as reading files or querying a database, through a standard interface."),
    ("Scheduled Tasks", "Scheduled tasks run automatically at set times, for example backing up a database every night."),
    ("Hardware Budgets", "Running AI on modest hardware means staying within limits such as 8 GB of RAM and 10 GB of storage without a GPU."),
    ("Data Compression", "Compression reduces file size. Lossless compression keeps every byte intact, while lossy compression discards some detail."),
    ("File Formats", "Plain text and Markdown store readable characters, PDFs can hold a text layer or scanned images, and image files store pixels."),
    ("Character Encoding", "UTF-8 encodes Unicode characters, including Ethiopic letters, using one to four bytes per character."),
    ("Hash Functions", "SHA-256 produces a 256-bit fingerprint of a file. Identical files always produce the same hash, which makes duplicate detection simple."),
    ("Database Indexes", "An index lets a database find rows quickly without scanning the whole table, at the cost of extra storage."),
    ("Testing First", "Test-driven development writes a failing test before the code, then implements just enough to make the test pass."),
    ("Error Handling", "Clear error messages for corrupt or unsupported files let a batch process skip bad files and continue with the rest."),
    ("Logging", "Logs record what a program did and when, which helps diagnose failures after they happen."),
    ("Access Control", "Access control limits who can read, upload or delete documents on a shared computer."),
    ("Open Source Software", "Open source software publishes its source code so anyone can study, modify and share it under its license."),
]

LANG_DOCS = {
    "eng": [
        ("English Reading Note", "Offline assistants can answer questions from local documents without sending data to the internet."),
        ("English Hardware Note", "A small solar kit with a battery and LED lamps can power lights for a rural classroom at night."),
        ("English Health Note", "Washing hands with soap and drinking safe water are simple ways to prevent many common illnesses."),
        ("English Farming Note", "Drip irrigation saves water by delivering it directly to the roots of each plant."),
    ],
    "amh": [
        ("የአማርኛ ማስታወሻ", "ከመስመር ውጭ የሚሰራ ረዳት ሰነዶችን በአካባቢው ኮምፒውተር ላይ ብቻ ያከማቻል። ኢንተርኔት አያስፈልግም።"),
        ("የጤና ምክር", "እጅን በሳሙና መታጠብ እና ንጹህ ውሃ መጠጣት ብዙ በሽታዎችን ለመከላከል ይረዳል።"),
        ("የግብርና ምክር", "ጤፍ በኢትዮጵያ ደጋማ ቦታዎች የሚበቅል ዋና የምግብ ሰብል ነው። ከጤፍ እንጀራ ይዘጋጃል።"),
        ("የታሪክ ማስታወሻ", "አክሱም ጥንታዊ ከተማ ስትሆን በረጃጅም የድንጋይ ሐውልቶቿ ትታወቃለች።"),
    ],
    "orm": [
        ("Yaadannoo Afaan Oromoo", "Gargaaraan kompiitaraa interneetii malee hojjetu sanadoota kompiitara naannoo irratti qofa kuusa."),
        ("Gorsa Fayyaa", "Harka saamunaadhaan dhiqachuun fi bishaan qulqulluu dhuguun dhukkuboota baay'ee ittisuuf gargaara."),
        ("Gorsa Qonnaa", "Xaafiin midhaan nyaataa guddaa Itoophiyaa keessatti beekamu yoo ta'u, irraa buddeenni qophaa'a."),
        ("Yaadannoo Seenaa", "Finfinneen magaalaa guddoo Itoophiyaa yoo taatu, bara 1886 hundeeffamte."),
    ],
    "tir": [
        ("ናይ ትግርኛ መዘኻኸሪ", "ካብ መስመር ወጻኢ ዝሰርሕ ሓጋዚ ሰነዳት ኣብ ናይ ከባቢ ኮምፕዩተር ጥራይ የቐምጥ። ኢንተርነት ኣየድልን።"),
        ("ናይ ጥዕና ምኽሪ", "ኢድ ብሳሙና ምሕጻብን ጽሩይ ማይ ምስታይን ብዙሓት ሕማማት ንምክልኻል ይሕግዝ።"),
        ("ናይ ሕርሻ ምኽሪ", "ጣፍ ኣብ ደጋታት ኢትዮጵያ ዝበቍል ቀንዲ ናይ መግቢ እኽሊ እዩ። ካብ ጣፍ እንጀራ ይዳሎ።"),
        ("ናይ ታሪኽ መዘኻኸሪ", "ኣኽሱም ጥንታዊት ከተማ ኮይና ብነዋሕቲ ናይ እምኒ ሓወልትታታ ትፍለጥ።"),
    ],
}

LANG_LABEL = {"eng": "English", "amh": "Amharic", "orm": "Afaan Oromo", "tir": "Tigrinya"}


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap(text: str, width: int = 78) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines


def build_pdf(pages: list[list[str]]) -> bytes:
    """Write a valid multi-page PDF with Helvetica text layers (standard library only)."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, lines in enumerate(pages):
        content_id = 5 + 2 * i
        ops = ["BT", "/F1 13 Tf", "60 740 Td", "19 TL"]
        for j, line in enumerate(lines):
            if j:
                ops.append("T*")
            ops.append(f"({_pdf_escape(line)}) Tj")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    return bytes(out)


def pdf_pages(i: int) -> list[list[str]]:
    """Build 2 or 3 pages of distinct, page-specific facts for PDF number i (0-based)."""
    page_count = 2 if i % 2 == 0 else 3
    pages = []
    for p in range(page_count):
        title, summary = TOPICS[(i * 3 + p) % len(TOPICS)]
        code = f"DOC-{i + 1:03d}-P{p + 1}"
        value = 100 + i * 7 + p * 3
        lines = [
            f"Knowledge Manual {i + 1:03d}: {title}",
            f"Page {p + 1} of {page_count}",
            "",
        ]
        lines += _wrap(summary)
        lines += [
            "",
            f"Reference code: {code}",
            f"Reference value for {code}: {value} units",
            "",
        ]
        lines += _wrap(
            f"This page covers {title.lower()} as part of manual {i + 1:03d}. "
            f"The key fact on this page is recorded under reference code {code}, "
            f"so an answer that cites page {p + 1} can be checked against it."
        )
        lines += [
            "",
            "All processing described here happens locally on the computer.",
        ]
        pages.append(lines)
    return pages


def markdown_doc(i: int) -> str:
    title, summary = TOPICS[i % len(TOPICS)]
    title2, summary2 = TOPICS[(i + 17) % len(TOPICS)]
    return (
        f"# {title} (Note {i + 1:03d})\n\n"
        f"{summary}\n\n"
        f"## Related topic: {title2}\n\n"
        f"{summary2}\n\n"
        f"## Key points\n\n"
        f"- Note identifier: MD-{i + 1:03d}\n"
        f"- Works fully offline on a local computer\n"
        f"- Stored with its filename and page number 1\n\n"
        f"## Summary\n\n"
        f"This note, MD-{i + 1:03d}, explains {title.lower()} and links it to {title2.lower()}.\n"
    )


def text_doc(i: int) -> str:
    langs = ["eng", "amh", "orm", "tir"]
    lang = langs[i % 4]
    samples = LANG_DOCS[lang]
    title, body = samples[(i // 4) % len(samples)]
    topic_title, topic_summary = TOPICS[(i * 2) % len(TOPICS)]
    return (
        f"{title} {i + 1:03d}\n"
        f"Language: {LANG_LABEL[lang]} ({lang})\n"
        f"Document identifier: TXT-{i + 1:03d}\n\n"
        f"{body}\n\n"
        f"Topic: {topic_title}\n"
        f"{topic_summary}\n"
    )


def generate(out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        if old.is_file():
            old.unlink()
    written = []
    for i in range(40):
        p = out_dir / f"pdf_{i + 1:03d}.pdf"
        p.write_bytes(build_pdf(pdf_pages(i)))
        written.append(p)
    for i in range(80):
        p = out_dir / f"md_{i + 1:03d}.md"
        p.write_text(markdown_doc(i), encoding="utf-8", newline="\n")
        written.append(p)
    for i in range(80):
        p = out_dir / f"txt_{i + 1:03d}.txt"
        p.write_text(text_doc(i), encoding="utf-8", newline="\n")
        written.append(p)
    return written


if __name__ == "__main__":
    files = generate()
    total = sum(f.stat().st_size for f in files)
    print(f"Wrote {len(files)} files to {OUT_DIR} ({total} bytes)")
    sys.exit(0 if len(files) == 200 else 1)
