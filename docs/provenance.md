# Provenance & Licensing Boundary (`cymbal-lab` Research Metadata vs. `cymbalium`)

This document records the provenance boundary between the research repository (`cymbal-lab`) and the standalone MIT-licensed Rust synthesizer repository (`cymbalium`).

## 1. Reference Recordings Analyzed in CY4 (Never Copied or Redistributed)

During CY4, 20 single-hit acoustic ride cymbal recordings were read directly from a local archive solely to measure objective acoustic properties (1/3-octave $T_{20}/T_{30}/T_{60}$ decay curves, 1/3-octave band energy ratios, spectral centroid, same-session Bell/Bow/Edge RMS ratios, and ESPRIT pole summaries):

| Source | URL / Author | Verified Source License | Redistribution Status |
| :--- | :--- | :--- | :--- |
| **DRSKit 2.0.1** (`DRSKit2_0_1.zip`) | `http://www.drumgizmo.org` — Lars Muldjord, Bent Bisballe Nyeng (DrumGizmo Team) & Jes Eiler (DRSDrums) | **CC BY-NC 3.0 Unported** (`README.TXT`) | **NOT included, NOT licensed for redistribution** |
| **AVL-BlackPearl-5-1.0** & **AVL-RedZep-5-1.0** | `https://www.bandshed.net/avldrumkits/` — Glen MacArthur (AVLinux / AVL Drumkits) | **GPL** (`drumkit.xml`) | **NOT included, NOT licensed for redistribution** |

**Zero** external audio files, waveforms, waveform fragments, or impulse responses are stored in `cymbal-lab` or `cymbalium`.

## 2. Explicit Separation Between `cymbal-lab` Analysis Metadata and `cymbalium` Calibration Coefficients

- **`cymbal-lab` research analysis metadata** ([outputs/metadata/cy4_reference_analysis.json](../outputs/metadata/cy4_reference_analysis.json), [docs/CY4-results.md](CY4-results.md)):
  - Contains research-stage per-recording acoustic analysis summaries (aggregate statistics, 1/3-octave tables, ESPRIT pole summaries, and source archive member identifiers; zero audio waveforms).
  - Maintained strictly inside `cymbal-lab` for research traceability and **never exported into `cymbalium`**.
- **`cymbalium` scalar calibration coefficients (`MIT_CALIBRATED_REVIEWED`)**:
  - Contains only ~13 scalar physical model parameters (5 damping-law scalars, 3 Fresnel mic geometry scalars, 5 wood-stick Hertz contact scalars + SAV relaxation factor) fed into our independent continuum Sanders–Koiter Shell FEM solver.
  - Reviewed and approved for MIT publication in `cymbalium` on 2026-12-26 (see `cymbalium/docs/licensing-and-provenance.md`), without granting any redistribution rights to the original reference recordings.
- **Policy for new external sources**: Any future inclusion of new external recordings or externally derived data of a different nature requires separate pre-publication review before pushing.
