---
title: AutoClaim AI
emoji: 🚗
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
app_file: gradio_app.py
python_version: "3.12"
pinned: false
license: agpl-3.0
short_description: Indicative car damage + INR repair estimate (demo)
---

# AutoClaim AI v2 (demo)

Upload 1 to 6 car photos. The app shows detected damage, the affected part, an indicative severity and an
indicative repair cost range in INR, with an editable estimate and a Word / PDF report.

**Indicative estimate only. Hidden damage is not assessed. This is not a claim decision.**

The backend checks a private AutoParts India catalogue. The estimate identifies the active price source. Photos are assessed automatically and view labels can be corrected during review.
