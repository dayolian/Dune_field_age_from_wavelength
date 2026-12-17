# CLAUDE.md

Dune-field ages from dune wavelength. Read README.md for the pipeline. Private
working notes, status and history are in CLAUDE.local.md (not in git).

## Rules
- Discuss a plan with Kenzie before making batches of changes.
- Never rerun frozen stages (`run_dune_ages.py --list` marks them). In particular,
  never rerun the Earth Engine download or the wavelength picking:
  `final_wavelengths.csv` is hand-verified data.
- Tiles and ERA5 points match on exact lat/lon (the tile name carries it). Don't
  reintroduce positional or fuzzy joins. The physics spreadsheet is the one
  exception: it is matched by row order, verified row by row in
  `build_tile_inputs.py`.
- Method B only (cosine-projected intermittency and flux), the linear growth
  law, no hysteresis, no wind-direction groups, no agreement filter.
- **`tile_inputs.csv` is the master record** and the only input to `compute_ages.py`.
  The pipeline never rebuilds it, and nothing should loop back into it. Change
  it only deliberately, with Kenzie's OK. No side joins in the age code.
- Old scripts and data are in `_archive/` (local, ignored by git), plus the git
  tags `archive/dev-full-2026-12-17` and `archive/alana_scripts-2026-12-17`.
- Use `python3` (`python`/`pip` point to a different install; use `python3 -m pip`).
