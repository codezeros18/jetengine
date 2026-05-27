"""
config.py — Load and expose project-wide configuration.

Future responsibilities:
  - Parse configs/paths.yaml into typed dataclass or namespace.
  - Expose dataset column names, sensor names, and hyper-parameter defaults.
  - Provide a single import point so every other module avoids hard-coded paths.
"""
