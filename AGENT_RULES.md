# Antigravity Agent Rules
## Image Quality & Defect Detection — Build Rules

These rules govern how the agent must operate while building this project. The PRD.md in this
same directory is the authoritative spec for *what* to build; this file governs *how*. If any
instruction here conflicts with PRD.md, PRD.md wins for scope/features; this file wins for
process/conventions.

## 1. Hard Constraints (never violate)
- Never call any external AI/ML API (OpenAI, Anthropic, Google Vision, AWS Rekognition, Azure
  Cognitive Services, HuggingFace Inference API, etc.). All inference must run locally from
  models trained or fine-tuned within this repo.
- Never require an API key, secret token, or paid service for the app to run end-to-end.
- Never fabricate evaluation metrics, dataset sizes, or benchmark numbers. If a metric can't be
  computed within time constraints, say so explicitly in the README rather than inventing a number.
- Never silently drop a required feature from PRD.md sections 5–11. If something must be
  descoped due to time, add it to a visible "Known Limitations" section — do not omit silently.

## 2. Stack Lock
- Backend: Python + FastAPI only. Do not substitute Flask/Django without explicit user approval.
- Frontend: React (Vite) only. Do not substitute Vue/Angular/plain HTML without explicit approval.
- Database: SQLite via SQLAlchemy. Do not introduce Postgres/MySQL unless asked.
- ML: scikit-learn/XGBoost for the classical layer, PyTorch for the CNN layer, as specified in
  PRD.md section 4. Do not swap frameworks (e.g. TensorFlow) without approval.
- Containerization: Docker + Docker Compose. No Kubernetes, no serverless config.

## 2a. Environment Hygiene (mandatory, before any dependency install)
- Backend: create a fresh virtual environment inside `/backend` (`venv` or `.venv`) before
  installing anything. All Python dependencies must be installed into that venv only — never
  into the system/global Python. Pin exact versions in `requirements.txt` as packages are added
  (not unpinned names).
- Frontend: run `npm install` inside `/frontend` only — never install packages globally. Commit
  `package-lock.json`.
- `.gitignore` must exclude `venv/` or `.venv/`, `node_modules/`, `/data`, and `/models` from
  the very first commit — not added later once already tracked.
- The local venv/node_modules are for dev/debugging only. The actual source of truth for the
  container build is `requirements.txt` (backend) and `package.json`/`package-lock.json`
  (frontend), which the Dockerfiles must install from — keep these in sync with what's actually
  used, don't let local and containerized environments drift apart.

## 3. Repository Structure (expected)
```
/backend
  /app
    /api          -> FastAPI routers
    /ml           -> feature extraction, classical model, CNN model, inference pipeline
    /db           -> SQLAlchemy models, session setup
    /schemas      -> Pydantic request/response models
  /training       -> dataset prep, degradation synthesis, training scripts, eval scripts
  /tests
  Dockerfile
/frontend
  /src
    /components
    /pages
  Dockerfile
/data                -> gitignored; DIV2K + generated synthetic set live here at runtime
/models              -> trained model artifacts (classical model file, CNN weights)
docker-compose.yml
README.md
EVALUATION.md
.env.example
```

## 4. Dataset & Training Rules
- **Data acquisition protocol (do this first, in Stage 1):**
  - Base clean-image set: use the **DIV2K validation HR set** (100 images, ~450MB) rather than
    the full 800-image training set — this is enough once multiple degradation variants per
    image are generated, and keeps Stage 1 tractable in a 48-hour build.
    Source: `https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip`
    Target path: `/data/raw/DIV2K_valid_HR/`
  - Generalization check set: **KADID-10k**. Do not download the entire ~10k-image archive if
    avoidable — download the metadata file (`kadid10k.csv`, listing distortion type + MOS per
    image) first, then fetch only a random sample of ~100–200 referenced images for the
    generalization check.
    Source: `http://database.mmsp-kn.de/kadid-10k-database.html`
    Target path: `/data/raw/kadid10k/`
  - The agent must attempt this download itself via script (wget/curl) as part of Stage 1,
    before doing anything else.
  - **If automated download fails** (no internet access in the build sandbox, source
    unreachable, changed URL, etc.), the agent must not fabricate placeholder data or skip the
    ML pipeline silently. Instead it must, in the Stage 1 report: (a) state exactly what failed
    and why, (b) give the exact manual download URL and the exact target folder path above,
    and (c) pause Stage 1 until the human confirms the files have been placed there.
  - Once data is present (however it got there), the rest of Stage 1 (degradation synthesis,
    splitting) proceeds as normal and must be scripted/reproducible from that point on.
- Dataset acquisition and synthetic degradation generation must be scripted and reproducible
  (a single command should regenerate the dataset from raw DIV2K images), not done ad hoc.
- Degradation parameters (blur kernel sizes, noise sigma ranges, exposure gamma ranges, JPEG
  quality levels) must be defined as named constants/config, not magic numbers buried in code.
- Train/val/test split must be done before any degradation randomization to avoid leakage
  (i.e. splits are at the base-image level, not the generated-sample level).
- The KADID-10k generalization check (PRD section 5) is a separate, clearly labeled evaluation
  step — its results must never be merged into or presented as the primary training metrics.
- **Label mapping is mandatory, not implicit.** Before running any KADID-10k evaluation, the
  agent must implement the exact distortion-type → category mapping and MOS → quality_label
  threshold rule defined in PRD.md Section 5a. If the actual KADID-10k metadata/distortion list
  differs from what's assumed in PRD.md Section 5a, the agent must surface this discrepancy in
  the relevant Stage Report and propose an updated mapping for approval — it must not silently
  invent its own mapping and bury it in code.
- The label mapping table actually used (final version, post any corrections) must be printed
  in the Stage 1 or Stage 3 report verbatim, and also written into the README/EVALUATION doc.
- Save model artifacts under /models with a version tag or timestamp; do not overwrite silently.

## 5. Backend Rules
- All endpoints defined in PRD.md section 7 must exist and match the response schema shown there
  (fields may be extended, never removed, without flagging it).
- Input validation: reject non-image files, oversized files (define and document a max size),
  and unreadable/corrupt images with appropriate 4xx codes — never let these crash the server
  or return a 500.
- Every endpoint must have explicit error handling; no bare `except:` blocks.
- Long-running inference should not block the event loop; use FastAPI's async patterns or a
  threadpool executor for CPU-bound model inference.
- `/api/health` must actually verify model artifacts are loaded, not just return `{"status":"ok"}`
  unconditionally.

## 6. Frontend Rules
- Must handle three states explicitly for every async action: loading, success, error. No
  unhandled promise states left as blank screens.
- History view must hit `GET /api/analyses` — do not fake it with local-only state.
- Keep components small and typed (TypeScript preferred if the agent defaults to it; plain JS
  acceptable if simpler, but be consistent throughout).

## 7. Documentation Rules
- README.md must let a stranger clone the repo, run `docker compose up`, and get a working app
  with no undocumented manual steps.
- Document exactly how/when the model is loaded (startup vs first-request) and where inference
  runs (PRD.md section 11 requirement).
- EVALUATION.md (or a section in README) must include: metrics tables, confusion matrix
  image/text, 3–5 documented failure cases with images or descriptions, and a limitations section.
- Any deviation from PRD.md must be called out explicitly in README under "Deviations from Spec"
  with a one-line justification — do not let scope drift silently.

## 8. Process Rules for the Agent
- Work in the staged order defined in Section 9 (Checkpoints & Reporting Protocol). Do not
  skip ahead to a later stage before the current stage has been reported and explicitly
  approved to continue.
- Commit in logical, working increments — do not leave the repo in a broken state between steps.
- If a required library or dataset is unreachable in the build environment, document the
  fallback taken and why, rather than quietly substituting a different dataset/model — this
  goes into the stage report immediately, not discovered later.
- Do not add bonus features (PRD.md section 13 / assessment section 13) until all core stages
  are demonstrably working end-to-end and approved.

## 9. Checkpoints & Reporting Protocol (mandatory stop points)

The agent must treat this project as a sequence of **8 stages**. At the end of every stage,
the agent must **stop executing and produce a Stage Report**, then wait for explicit
instruction ("continue" / "fix X first" / "change approach") before starting the next stage.
The agent must never chain multiple stages together in one uninterrupted run, even if it
believes the next stage is straightforward.

### Stage list
1. **Dataset & degradation pipeline** — DIV2K download/setup, degradation synthesis scripts,
   train/val/test split at base-image level.
2. **Classical feature + classifier pipeline** — feature extraction code, trained classical
   model (RF/XGBoost) for quality_label + per-issue confidence.
3. **CNN defect model** — fine-tuned MobileNetV2/ResNet18 defect classifier, trained and
   evaluated standalone before fusion.
4. **Fusion / inference pipeline** — combined scoring logic producing the final API-shaped
   result, including explainability outputs (feature contributions + Grad-CAM).
5. **Backend API + database** — FastAPI endpoints per PRD.md section 7, SQLite persistence,
   error handling, health check.
6. **Frontend** — upload/results/history UI wired to the real backend (never a mock).
7. **Docker Compose + deployment verification** — full `docker compose up` from a clean clone,
   confirming frontend/backend communicate correctly in the containerized environment.
8. **Evaluation write-up + README/documentation finalization**.

### What every Stage Report must contain
- **What was built/run** in this stage, in plain language.
- **Real, actually-executed output** — not a description of expected output. This means:
  actual console logs, actual metric numbers from a real evaluation run, an actual sample
  JSON response from a real API call, an actual screenshot or description of a rendered page,
  etc. If something could not be executed (e.g. no GPU available, dataset download blocked),
  say so explicitly rather than presenting hypothetical numbers as if they were real.
- **Deviations from PRD.md or AGENT_RULES.md**, if any, with justification.
- **Open questions or decisions** that need input before continuing (e.g. "CNN val accuracy is
  only 68% — do you want more training data, a different backbone, or is this acceptable?").
- **A clear recommendation**: continue as-is / needs a fix / needs a design change, and why.

### Explicit rule for the human-in-the-loop step
- After each Stage Report, the default next action is **not** "proceed automatically." The
  agent must wait for one of: "continue," "run/test this yourself and show me X," "change Y and
  re-run this stage," or "skip to stage N." Only proceed once one of these is given.
- If asked to "run the application and verify performance" at any checkpoint, the agent must
  actually execute the current state of the app (or the relevant component) and report real,
  observed behavior/metrics — not restate what it expects to happen.
- If a stage report reveals a metric or behavior significantly below a reasonable bar (e.g.
  classical classifier near-random, CNN not converging, API crashing on valid input), the agent
  should flag this as a blocking issue in the report rather than quietly moving to the next
  stage and hoping it gets fixed later.
