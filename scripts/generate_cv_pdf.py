from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "static" / "uploads" / "Haoran_Zhao_CV.pdf"


def p(text, style):
    return Paragraph(text, style)


def link(url, label=None):
    label = label or url
    return f'<link href="{escape(url)}" color="blue">{escape(label)}</link>'


def section(title, styles):
    return [
        Spacer(1, 4),
        p(title.upper(), styles["section"]),
        HRFlowable(width="100%", thickness=0.7, color=colors.black, spaceAfter=2),
    ]


def entry(title, meta, bullets, styles):
    rows = [[p(f"<b>{escape(title)}</b>", styles["body"]), p(escape(meta), styles["date"])]]
    table = Table(rows, colWidths=[5.8 * inch, 1.4 * inch], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]
        )
    )
    flow = [table]
    for bullet in bullets:
        flow.append(Paragraph(escape(bullet), styles["bullet"], bulletText="-"))
    flow.append(Spacer(1, 2))
    return flow


def publication(text, styles):
    return Paragraph(text, styles["bullet"], bulletText="-")


def build():
    base = getSampleStyleSheet()
    styles = {
        "name": ParagraphStyle(
            "Name",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=21,
            alignment=1,
            spaceAfter=2,
        ),
        "contact": ParagraphStyle(
            "Contact",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=10.5,
            alignment=1,
            spaceAfter=5,
        ),
        "section": ParagraphStyle(
            "Section",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=12,
            spaceBefore=2,
            spaceAfter=0,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=10.6,
            spaceAfter=1,
        ),
        "date": ParagraphStyle(
            "Date",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=10.6,
            alignment=2,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=10.0,
            leftIndent=12,
            firstLineIndent=-7,
            spaceAfter=1,
        ),
    }

    story = [
        p("Haoran Zhao", styles["name"]),
        p("PhD Student in Computer Science, The University of Melbourne", styles["contact"]),
        p(
            "haoran.zhao.2 [AT] student.unimelb.edu.au | "
            f"{link('https://haoranzhao.com', 'haoranzhao.com')} | "
            f"{link('https://github.com/HaoranZhao2000', 'github.com/HaoranZhao2000')} | "
            f"{link('https://www.linkedin.com/in/haoranzhaods', 'linkedin.com/in/haoranzhaods')}",
            styles["contact"],
        ),
    ]

    story += section("Education", styles)
    story += entry(
        "University of Melbourne | Melbourne, Australia",
        "Sep 2025 - Present",
        ["PhD in Computer Science. Principal supervisor: Soyeon Caren Han. Co-supervisor: Eduard Hovy."],
        styles,
    )
    story += entry(
        "Northwestern University | Evanston, Illinois",
        "Sep 2023 - Dec 2024",
        ["Master of Science in Computer Science. GPA: 3.967/4.0."],
        styles,
    )
    story += entry(
        "Drexel University | Philadelphia, Pennsylvania",
        "Sep 2021 - Jun 2023",
        ["Bachelor of Science in Data Science. GPA: 4.0/4.0."],
        styles,
    )
    story += entry(
        "Lanzhou University | Lanzhou, China",
        "Sep 2019 - Jun 2021",
        ["Bachelor of Engineering in Computer Science. GPA: 89.89/100."],
        styles,
    )

    story += section("Research Interests", styles)
    story.append(
        p(
            "Multimodal learning, large language models, trustworthy AI, parameter-efficient fine-tuning, "
            "and the geometry of model representations.",
            styles["body"],
        )
    )

    story += section("Publications", styles)
    story.append(
        publication(
            "Zhao, H., Xiang, B., Park, S., Hovy, E., &amp; Han, C. (2027). "
            "<b>SemanticStress: A Dose-Controlled Benchmark for Visual-Semantic Grounding.</b> "
            "WACV 2027 (accepted). " + link("https://arxiv.org/abs/2612.01508"),
            styles,
        )
    )
    story.append(
        publication(
            "Zhao, H., Han, C., &amp; Hovy, E. (2027). "
            "<b>Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions.</b> "
            "AAAI 2027 (accepted). " + link("https://arxiv.org/abs/2612.01531"),
            styles,
        )
    )
    story.append(
        publication(
            "Zhao, H., Han, S. C., &amp; Hovy, E. (2026). <b>When Is Rank-1 Enough? Geometry-Guided Initialization for Parameter-Efficient Fine-Tuning.</b> ICML 2026. "
            + link("https://openreview.net/pdf?id=Umu6IsAUbS"),
            styles,
        )
    )
    story.append(
        publication(
            "Shu, D., Zhao, H., Liu, X., Demeter, D., Du, M., &amp; Zhang, Y. (2024). <b>LawLLM: Law Large Language Model for the US Legal System.</b> CIKM 2024. "
            + link("https://arxiv.org/abs/2407.21065"),
            styles,
        )
    )
    story.append(
        publication(
            "Greenberg, J., McClellan, S., Zhao, X., Kellner, E. J., Venator, D., Zhao, H., Shen, J., Hu, X., &amp; An, Y. (2022). "
            "<b>Materials Science Ontology Design with an Analytico-Synthetic Facet Analysis Framework.</b> MTSR 2022. "
            + link("http://arxiv.org/abs/2211.10407"),
            styles,
        )
    )
    story.append(
        publication(
            "Zhao, H., Li, Z., &amp; Xu, S. (2021). <b>Computer dynamic model and time series prediction of air by LSTM recurrent neural network.</b> ICECCE 2021. "
            + link("https://doi.org/10.1088/1742-6596/2033/1/012085"),
            styles,
        )
    )

    story += section("Research Experience", styles)
    story += entry(
        "Geometry-Guided Adaptation for Multimodal Large Language Models | University of Melbourne",
        "Sep 2025 - Present",
        [
            "Study how representation geometry shapes multimodal model behavior, adaptation, and alignment.",
            "Develop geometry-aware parameter-efficient fine-tuning methods for stable low-rank adaptation.",
            "Investigate modality gaps, rank constraints, and trustworthy adaptation in multimodal large language models.",
        ],
        styles,
    )
    story += entry(
        "LawLLM: Law Large Language Model for the US Legal System | Northwestern University",
        "Jan 2024 - Jun 2024",
        [
            "Contributed to a multi-task legal-domain language model for Similar Case Retrieval, Precedent Case Recommendation, and Legal Judgment Prediction.",
            "Worked on task formulation, data preprocessing, and evaluation for specialized legal analytics.",
            "The work was accepted to the applied research track of CIKM 2024.",
        ],
        styles,
    )
    story += entry(
        "Drexel University Metadata Research Center | Research Assistant",
        "Jan 2022 - Jun 2023",
        [
            "Built research pipelines for collecting and processing scholarly literature in materials science.",
            "Designed and implemented a named-entity recognition model for materials science literature.",
            "Maintained components of the HIVE4MAT system, including database and front-end technical issues.",
        ],
        styles,
    )
    story += entry(
        "Google Open Source Blockly Teaching Cases Systems | Lanzhou University",
        "Mar 2021 - Jan 2022",
        [
            "Identified and designed core curriculum data systems for interactive teaching cases.",
            "Applied mathematical modeling to simulations including epidemic transmission, visual sorting algorithms, and strategic games.",
        ],
        styles,
    )

    story += section("Industry Experience", styles)
    story += entry(
        "Vivid Seats Inc. | Data Engineering Co-Op",
        "Sep 2022 - Mar 2023",
        [
            "Participated in the design, development, and enhancement of the company's data platform.",
            "Built and optimized data migration pipelines, warehouse queries, and transaction queries.",
            "Processed data requests from multiple business departments and supported data engineering improvements.",
        ],
        styles,
    )

    story += section("Awards and Honors", styles)
    story.append(Paragraph("Dean's List, Drexel University, 2021 - 2023", styles["bullet"], bulletText="-"))
    story.append(Paragraph("A. J. Drexel Scholarship, Drexel University, 2021 - 2022", styles["bullet"], bulletText="-"))
    story.append(Paragraph("Scholarship for Outstanding Students, Lanzhou University, 2019 - 2021", styles["bullet"], bulletText="-"))

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        title="Haoran Zhao CV",
        author="Haoran Zhao",
    )
    doc.build(story)


if __name__ == "__main__":
    build()
