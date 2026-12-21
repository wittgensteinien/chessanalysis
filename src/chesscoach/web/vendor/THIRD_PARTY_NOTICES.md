# Third-party notices — vendored web assets

The local training web UI (`chesscoach serve`) vendors the following
open-source assets so that the page makes **no external requests at
runtime** (local-first / privacy). They are served by the local server
under `/vendor/`.

## cm-chessboard 8.15.8 — `cm-chessboard/`

- Code (`src/**/*.js`, `assets/chessboard.css`): **MIT License**,
  copyright Stefan Haack (https://shaack.com) — see
  `cm-chessboard/LICENSE`. Source: https://github.com/shaack/cm-chessboard
- Chess pieces sprite (`assets/pieces/standard.svg`): Wikimedia/Cburnett
  SVG pieces, **CC BY-SA 3.0**
  (https://creativecommons.org/licenses/by-sa/3.0/), via the
  cm-chessboard project. Attribution: "Chess pieces by Cburnett /
  Wikimedia Commons, CC BY-SA 3.0".
- The `staunty.svg` sprite set (CC BY-NC-SA 4.0, non-commercial) is
  deliberately **not** vendored.

No modifications were made to the vendored files.
