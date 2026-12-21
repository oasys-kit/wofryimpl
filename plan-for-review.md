# Plan: SYNED json in wofryimpl and OASYS2-WOFRY

Branches: `syned-ai` in wofryimpl and OASYS2-WOFRY (wofry itself needs no change). Ask before every commit/push.

## 0. Status (checked 2026-12-21)
- All 23 wofryimpl classes reload as the right class with syned's new loader (CLASS_MODULE).
- Slit, ideal lens, toolbox: reloaded element propagates identically.
- Incomplete: WOLightSource (only `dimension` saved), WOPySRU/H5File sources (no name, electron beam, magnetic structure).
- Broken after reload: WOMirror1D, WOLens1D, WOLens (`keywords_at_creation` not saved; propagation crashes).
- Not saved: WOThinObject*/WOThinObjectCorrector* parameters, ~20 WOLaueCrystal1D settings, WOBeamline `propagation_info_list`.
- WOLightSourceCMD cannot be created without arguments, so it cannot be reloaded.

## 1. Tests (wofryimpl `test/`, pytest) -- DONE (not committed)
- `test/json_round_trip_test.py`: 13 passed, 13 xfailed (strict); each xfail checked to fail for the named bug.
- Parameter check: every constructor argument stored as `_<argument>` must come back equal after reload.
- One parametrized test: build each class with non-default values, save, reload, propagate a 1D/2D wavefront through both, compare intensities.
- Known failures marked xfail, as done for syned.

## 2. Fix what is saved (wofryimpl) -- DONE (not committed)
- All 13 xfails fixed and their marks removed; new checks for CMD inputs, pySRU settings, mirror name,
  Laue crystal rebuilt from syned Crystal keys. Full suite: 69 passed (json file: 29).
- Mostly support-text additions; dedicated from_json_dictionary() only for WOLightSourceCMD and WOLaueCrystal1D
  (they build internal calculators in the constructor).
- Also fixed: create_from_keywords dropped WOMirror1D's name; WOBeamline() shared one dict between elements;
  WOLaueCrystal1D._q was in mm (now metres; _q_mm internal); `dimension` attribute follows `_dimension`.
- Not saved: WOLaueCrystal1D materials_library (default library on reload); CMD modes (recalculated).
- Each class lists its own parameters in its support text (sources: name, electron beam, magnetic structure too).
- WOMirror1D, WOLens1D, WOLens: save the creation keywords; override `from_json_dictionary()` to rebuild via `create_from_keywords()`.
- WOLaueCrystal1D, thin objects, correctors: save all constructor settings.
- WOLightSourceCMD: constructor usable without arguments (or its own `from_json_dictionary()`).
- Remove the xfail marks as each fix lands.

## 3. Clean up (wofryimpl) -- DONE (not committed)
- examples/json_tools.py removed; both examples use syned.util.json_tools and run (identical image checked).
- docs/json.rst (linked from index and examples).
- Replace `examples/json_tools.py` by `syned.util.json_tools`; update the two examples that use it.
- Short README/docs note: wofry json files load with syned's loader once wofryimpl is imported.

## 3b. Compatibility syned <-> wofryimpl (downgrade / upgrade) -- DONE (not committed)
- syned: `syned/util/downgrade.py` (+ CLI, hook `to_syned_coordinates`), tests/test_downgrade.py (262 passed).
- wofryimpl: `wofryimpl/upgrade.py` (+ CLI), test/upgrade_downgrade_test.py (30); full suite 99 passed.
- WOMirror1D.create_from_keywords now sets the syned surface shape; WOMirror1D.to_syned_coordinates.
- ID21 beamline: upgrade + downgrade gives the original except the placeholders (DCM; mirrors in 2D).
- Lens / CRL upgrade not done (placeholder): to do if needed.
- Downgrade (wofryimpl -> syned), generic, in syned (`syned.util.json_tools`): for each object take the first
  syned class in its MRO (WOSlit1D -> Slit, WOLightSource -> LightSource) and keep only that class's keys.
- Classes with no syned base (WOToolbox1D, ThinObject) become a Screen with the same name; everything dropped is reported.
- Needs step 2 first: WO sources must save name, electron beam and magnetic structure to downgrade meaningfully.
- Upgrade (syned -> wofryimpl), in wofryimpl: a mapping syned class -> WO class, with a `dimension` (1 or 2) argument.
  - Slit, BeamStopper, Screen, IdealLens -> WO* or WO*1D directly; Lens -> WOLens/WOLens1D.
  - Mirror -> WOMirror1D (1D only) via `create_from_keywords` from the surface shape.
  - LightSource -> WOLightSource, wavefront grid/energy from arguments (not in the syned file).
  - No wofry counterpart (Grating, Bragg Crystal, Filter, 2D Mirror): WOScreen with the same name, reported.
- Both return (object, report); command-line usable: `python -m syned.util.downgrade in.json out.json`, same for upgrade.
- Tests: syned -> upgrade -> downgrade gives the original (supported classes); wofry -> downgrade loads with syned only.
- Same pattern later for shadow4 (S4* classes above syned).

## 4. OASYS2-WOFRY: load json into the canvas -- DONE
- OASYS2-SYNED loader, generic: widget attributes json_link_channel (link channel), accepts_syned(obj)
  (choose between widgets of the same class), json_ignored_keys; light source widgets found by light source
  class; WOBeamline propagation settings passed to populate_propagation_from_syned(). Syned menu reusable
  (discover_mappings(), convert() hooks).
- OASYS2-WOFRY: gui/syned_json.py (shared methods); all optical element widgets and the generic wavefront
  1D/2D and CMD 1D sources (Gaussian Schell model sources: not mapped, they produce a plain WOLightSource).
- Wofry menu: "Load WOFRY beamline from JSON file(s)/URL...", wofry widgets only; plain syned files upgraded
  (1D or 2D asked once).
- Widget fixes found on the way: stop 1D, real lens 2D, thin object 2D, corrector 2D element names;
  corrector 1D did not pass refraction index / attenuation; Laue 1D and toolbox 1D needed an input wavefront
  to build their element.
- Tests: OASYS2-WOFRY tests/ (fake canvas); real canvas checked in 1D (source, slit, mirror, CRL, toolbox,
  screen) and 2D (double slit, CRL): same intensity as wofryimpl directly.

## Decisions (2026-12-21)
- Upgrade of elements without wofry counterpart: WOScreen placeholder with the same name, reported.
- Upgrade defaults (grid, energy, 1D/2D): function arguments only for now (open to discussion).
- WOBeamline saves the propagation settings (propagator, per-element parameters such as magnification):
  a wofry beamline is fully loaded from json and reruns. Downgrade drops that part (reported).
