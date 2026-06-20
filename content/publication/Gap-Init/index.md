---
title: "When Is Rank-1 Enough? Geometry-Guided Initialization for Parameter-Efficient Fine-Tuning"

# Authors
# If you created a profile for a user (e.g. the default `admin` user), write the username (folder name) here
# and it will be replaced with their full name and linked to their profile.
authors:
- admin
- Soyeon Caren Han
- Eduard Hovy

date: "2026-01-01T00:00:00Z"
doi: ""

# Schedule page publish date (NOT publication's date).
publishDate: ""

# Publication type.
# Legend: 0 = Uncategorized; 1 = Conference paper; 2 = Journal article;
# 3 = Preprint / Working Paper; 4 = Report; 5 = Book; 6 = Book section;
# 7 = Thesis; 8 = Patent
publication_types: ["1"]

# Publication name and optional abbreviated publication name.
publication: In *Forty-third International Conference on Machine Learning*
publication_short: In *ICML 2026*

abstract: Gap-Init is a geometry-aware initialization strategy that enables stable and effective rank-1 LoRA adaptation for multimodal large language models. By aligning the LoRA update direction with an estimated modality-gap vector, Gap-Init overcomes the orthogonality catastrophe that causes standard rank-1 training to collapse. In high-dimensional spaces, a randomly initialized rank-1 direction is almost surely orthogonal to the modality-gap axis, resulting in severe gradient suppression. Gap-Init identifies this geometry-salient direction from a small calibration set and uses it to initialize the LoRA update direction while preserving the pretrained model behavior.

# Summary. An optional shortened abstract.
summary: Gap-Init is a geometry-aware initialization strategy for stable and effective rank-1 LoRA adaptation in multimodal large language models. It aligns the LoRA update direction with an estimated modality-gap vector, avoiding the orthogonality catastrophe that causes standard rank-1 training to collapse.

tags:
  - Academic
  - PEFT
  - LoRA
  - Multimodal LLMs

# Display this page in the Featured widget?
featured: true

# Custom links (uncomment lines below)
# links:

url_pdf: 'https://openreview.net/pdf?id=Umu6IsAUbS'
url_code: 'https://github.com/HaoranZhao2000/Gap-Init'
url_dataset: ''
url_poster: ''
url_project: '/gap-init/'
url_slides: ''
url_source: ''
url_video: ''

# Featured image
# To use, add an image named `featured.jpg/png` to your page's folder.
image:
  caption: ''
  focal_point: ""
  preview_only: false

# Associated Projects (optional).
#   Associate this publication with one or more of your projects.
#   Simply enter your project's folder or file name without extension.
#   E.g. `internal-project` references `content/project/internal-project/index.md`.
#   Otherwise, set `projects: []`.
projects: []

# Slides (optional).
#   Associate this publication with Markdown slides.
#   E.g. `slides: "example"` references `content/slides/example/index.md`.
#   Otherwise, set `slides: ""`.
slides: ""
---

#
