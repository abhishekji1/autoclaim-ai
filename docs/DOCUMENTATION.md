---
title: AutoClaim AI
version: 2.1.0
date: 2026-12-21
subtitle: Operator and deployment guide
---
# From vehicle photos to an estimate

The operator selects a make, model and year and adds one to six photos. OpenCV rejects unusable frames. Two YOLO segmentation models locate damage and vehicle parts. The application infers the view from visible parts, associates damage with a panel and suggests a repair operation. An operator checks the side and removes repeated findings before export.

## Pricing and publication

The backend checks for a private database revision on demand. It reads the manifest and SQLite file from the same revision, checks the digest, schema, row count, key coverage and numeric ranges and keeps the last good result in memory. After a cold start without access it uses the local CSV. The report prints the selected reference.

AutoParts India maintains supplier history and matching decisions separately. A manual publisher checks the V2 CSV and uploads only price data, a manifest and a dataset description. The Hub commit is conditional on the previously observed revision. New prices require no app deployment.

## Delivery

GitHub Actions runs lint, offline tests and real model checks before deploying main to the existing Space. The deployment includes the public fallback. A failed supplier update can be reviewed without changing the hosted database. Recover an earlier release by reverting the relevant commit and running the checks again.

# Operating limits checked on 21 December 2026

| Resource | Configuration | Evidence |
| --- | --- | --- |
| Public Gradio Space | cpu-basic | Hugging Face runtime |
| Photos | 1 to 6, 15 MB upload limit | gradio_app.py |
| Analysis requests | 20 per IP per hour by default | app/guard.py and gradio_app.py |
| Report requests | 60 per IP per hour by default | gradio_app.py |
| Uploaded rate sheet | 500 rows, 200 KB | app/pricing.py and gradio_app.py |
| Database checks | 15 minutes per process on demand | app/pricing.py |
| Initial price coverage | 329 private rows, 215 public fallback rows | Hub manifest and CSV |

## Boundaries

The limiter is process-local and resets on restart. The app schedules cleanup of original report files after 15 minutes. Gradio can remove cached copies sooner. Download both files promptly. Use test contact information on the public demo.

No paid job or daily supplier collection is configured. The app and deployment workflow do not contact retailers. The private database has no customer records or photos. Check account usage in the hosting dashboard before changing hardware.

# Create and check a report

1. Pick the make, model and year. Choose clear photos from different angles. The app infers the view.
2. Analyse the photos. Retake images that fail quality checks. Match the displayed numbers to the upload slots.
3. Review each part, side and repair action. Remove duplicate repairs when two photos show the same damage. Review items priced at zero. An optional session CSV can override a matching operation.
4. Enter the requested details, including name and mobile number. Download the Word and PDF files promptly. Confirm the customer, vehicle, claim, total, item breakdown, evidence, notes and sign-off sections.

## Reproducible example

Run python scripts/e2e_check.py with the URL of the running app. The two bundled CC0 fixtures are synthetic test inputs for one session and may show different vehicles. The test assigns a 2023 Hyundai Creta for pricing. Both images were accepted as front-right. The four initial findings totalled INR 15,384 to 68,226 with the launch database. Two bumper scratches require a human decision on overlap.

Changing the headlamp side to left succeeded. Word and PDF files downloaded. Missing mobile details and a make/model mismatch each produced an error. Results are indicative and do not establish fitment or claim eligibility.

# End-to-end measurements

| Environment | Complete client run | Result |
| --- | --- | --- |
| Local Windows | 9.36 seconds | Passed |
| Public CPU Space | 78.54 seconds | Passed |

Each elapsed time covers one successful client process on 21 December 2026, including connection, two uploads, analysis, editing, downloads and two negative requests. The public run used a 120-second client timeout after an earlier connection timed out. These observations include network and queue delays. They do not predict sustained throughput.

## Correctness

The local V2 and public checkout each passed 68 tests with model checks enabled. AutoParts India passed 25 tests. Both live and local estimates used the same private revision and returned four findings. Repeating publication of identical content created no additional revision.

## Limitations

Five anchor models supply segment ranges for missing prices. Of 329 launch rows, 55 cite sources and 274 are assumptions. Prices have not been validated against workshop invoices. View inference can fail for close-ups. Detection accuracy and price accuracy are distinct. No retraining was performed.

## Revision history

2.1.0 on 21 December 2026 introduced private price sync, protected fallback deployment and report fixes.
