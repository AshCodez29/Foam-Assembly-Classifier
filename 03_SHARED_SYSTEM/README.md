# Shared System

This folder provides the requested logical organization for the dashboard and shared workflow. Its relative links point to the existing application packages so the project remains runnable from the repository root without changing imports.

- `dashboard/` links to the root Streamlit entry point and current `pages`, `ui`, `quality`, `model`, and `inspection` packages.
- `inspection_workflow/inspection` links to the existing SQLite/data-access package.
- `data/` links to the existing root `data/` folder. Keeping that location preserves current inspection records and image references.
- `config/` contains environment-variable guidance; `integration/` is reserved for future device/PLC adapters; `logs/` is reserved for operational logs.

Physical cameras and mechanical sorting hardware are not integrated by these links.
