# Plan: SYNED json in wofryimpl and OASYS2-WOFRY

Branches `syned-ai` in syned, syned-gui-2, wofryimpl, OASYS2-SYNED, OASYS2-WOFRY (wofry itself: unchanged).
Ask before every commit/push. Final review: 2026-12-21.

## Status: done
- Tests: syned 262, wofryimpl 100, OASYS2-SYNED 69, OASYS2-WOFRY 38 -- all pass.

### 1. Tests (wofryimpl `test/`, pytest)
- `test/json_round_trip_test.py`: every class built with non-default values, saved, reloaded; reloaded
  elements propagate identically, every constructor argument comes back equal, reload gives wofryimpl classes.
- Also fixed: the 2 old Gaussian-Hermite tests (modes weighted by sqrt(eigenvalue) since wofry 2019).

### 2. Every wofryimpl class saves all its parameters
- Sources: WOLightSource (all arguments), CMD (decomposition inputs; modes recalculated), pySRU, h5 file.
- WOMirror1D, WOLens1D, WOLens: creation keywords. Thin objects, correctors, Laue crystal: all settings.
- WOBeamline: propagation settings of each element (a wofry beamline reloads and reruns).
- Fixed: mirror name dropped; WOBeamline() shared one dict between elements; Laue q in mm (now metres).
- Not saved: Laue materials_library (default library on reload).

### 3. Clean up
- examples/json_tools.py removed (examples use syned.util.json_tools); docs/json.rst.

### 3b. Compatibility syned <-> wofryimpl
- downgrade (syned.util.downgrade) and upgrade (wofryimpl.util.json_upgrade): Python functions and command line.
- Upgrade: Screen, Slit, BeamStopper, IdealLens (1D/2D), Mirror (1D: plane, sphere, ellipse, parabola),
  Laue crystal (1D); anything else becomes a WOScreen with the same name (reported).
- The example run_wofry_beamline_and_dump_files.py also writes beamline_syned.json.

### 4. OASYS: load and write json
- Loader shared by all add-ons in syned-gui-2 (`syned_gui.json_loading`: json_to_canvas + JsonLoadMenu);
  OASYS2-WOFRY does not depend on OASYS2-SYNED (checked with it hidden).
- Widgets: json_link_channel, accepts_syned(obj), json_ignored_keys, populate_propagation_from_syned().
- OASYS2-WOFRY: gui/syned_json.py; all optical element widgets, generic wavefront 1D/2D and CMD 1D sources.
- Menu Wofry: "Load WOFRY beamline from JSON file(s)/URL..."; plain syned files upgraded (1D/2D asked once).
- Widget "Wofry Beamline File Writer": writes the beamline up to it, as wofry or plain syned json.
- Real canvas checked in 1D and 2D: same intensity as wofryimpl directly.
- Widget fixes: element names (stop 1D, real lens 2D, thin object 2D, corrector 2D); corrector 1D
  attenuation; Laue 1D and toolbox 1D build their element without input wavefront.
- Test files: wofryimpl test/data (3 json + make_json_test_files.py).

## Release (versions to confirm)
- Order: syned 1.0.58 -> wofry 1.0.37 (syned>=1.0.58; wofryimpl gets syned through wofry)
  -> wofryimpl 1.0.43 (wofry>=1.0.37) -> syned-gui-2 1.0.6 -> OASYS2-SYNED 1.0.13 (syned-gui-2>=1.0.6)
  -> OASYS2-WOFRY 1.0.18 (syned-gui-2>=1.0.6, wofryimpl>=1.0.43).
- Also shadow4 (syned>=1.0.58) and OASYS2-SHADOW4 (shadow4, syned-gui-2>=1.0.6; now written >=1.0.5).
- Merge each syned-ai into master/main (pull requests) before publishing.

## Future (not done, by choice)
- Lens / CRL upgrade from plain syned (placeholder screen now).
- No widget mapping: Gaussian Schell model sources (file looks like a generic wavefront), pySRU and h5-file sources.
- Save the whole canvas as json from a menu (the writer widget covers a chain).
- (done) Same pattern for shadow4: see shadow4/plan-for-review.md (branches syned-ai of shadow4, OASYS2-SHADOW4).
- From the syned plan: several beamlines per json file; Syned menu before Shadow4 (PRIORITY).

## Decisions (2026-12-21)
- Upgrade of elements without wofry counterpart: WOScreen placeholder with the same name, reported.
- Upgrade defaults (grid, energy, 1D/2D): function arguments only for now (open to discussion).
- WOBeamline saves the propagation settings; downgrade drops them (reported).
- OASYS2-WOFRY must not depend on OASYS2-SYNED: shared code in syned-gui-2.
