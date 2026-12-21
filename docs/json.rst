Saving and loading (json)
=========================

Every wofryimpl light source, optical element and beamline is a SYNED object: it is saved with
``to_json()`` and loaded with the SYNED loader, which recreates the wofryimpl classes.

.. code-block:: python

    from syned.util.json_tools import load_from_json_file

    beamline.to_json("beamline.json")                  # a WOBeamline, an element, a light source...
    beamline = load_from_json_file("beamline.json")    # same classes, same parameters

Format
------

The file is a SYNED json file (see the SYNED documentation, "json format"). Each object stores
``CLASS_NAME`` and ``CLASS_MODULE`` (e.g. ``WOSlit1D`` in
``wofryimpl.beamline.optical_elements.absorbers.slit``), so no ``extra_packages`` argument is needed:
the loader uses the module if it is already imported (import ``wofryimpl`` first) and never imports a
package because a file names it.

A wofryimpl object saves the keys of its SYNED class (e.g. ``name`` and ``boundary_shape`` for a slit,
``material`` and the Miller indices for a crystal), plus its own wofry parameters:

* light sources: name, electron beam and magnetic structure, and the wavefront settings
  (``WOLightSource``), the screen parameters (``WOPySRULightSource``), the file (``WOH5FileLightSource``)
  or the inputs of the coherent mode decomposition (``WOLightSourceCMD``; the modes are recalculated
  with ``calculate()``, not saved);
* mirrors and lenses (``WOMirror1D``, ``WOLens``, ``WOLens1D``): the keywords used by
  ``create_from_keywords()``;
* thin objects, correctors and the Laue crystal: all their constructor arguments
  (except the materials library of ``WOLaueCrystal1D``: the default library is used);
* ``WOBeamline``: the propagation settings of each element (``propagation_info_list``), so a loaded
  beamline can be propagated again.

A reloaded object propagates a wavefront exactly as the original (``test/json_round_trip_test.py``).

Examples
--------

``examples/run_wofry_beamline_and_dump_files.py`` propagates a 2D beamline and saves each element
and the full beamline in json files, also in plain syned (``beamline_syned.json``, with ``downgrade()``,
checking that ``upgrade()`` gives the wofry elements back); ``examples/run_wofry_beamline_from_files.py`` loads
``beamline.json`` and propagates it again, checking that the image is identical.

Converting from and to plain syned
----------------------------------

A plain syned file (e.g. written by OASYS2-SYNED or another syned-based program) is converted into
wofryimpl objects with ``wofryimpl.util.json_upgrade``; a wofryimpl file is converted into plain syned with
``syned.util.downgrade``:

.. code-block:: python

    from wofryimpl.util.json_upgrade import upgrade
    from syned.util.downgrade import downgrade

    wofry_beamline, report = upgrade(syned_beamline, dimension=1, light_source_parameters={"energy": 9000.0})
    syned_beamline, report = downgrade(wofry_beamline)

Command line::

    python -m wofryimpl.util.json_upgrade syned.json wofry.json --dimension 2
    python -m syned.util.downgrade wofry.json syned.json --import wofryimpl

Upgrade (``dimension`` 1 or 2): ``LightSource`` becomes ``WOLightSource`` (wavefront settings from
``light_source_parameters``); ``Screen``, ``Slit``, ``BeamStopper`` and ``IdealLens`` become the wofry
element of the same kind; in 1D, a ``Mirror`` (plane, sphere, ellipse or parabola) becomes ``WOMirror1D``
(which propagates p and q itself and is placed at p = q = 0, as in OASYS) and a Laue ``Crystal`` becomes
``WOLaueCrystal1D``. Anything else becomes a ``WOScreen`` / ``WOScreen1D`` with the same name. The
propagation settings are not in a syned file: set them afterwards in ``get_propagation_info_list()``.

Downgrade: wofry-only parameters are dropped (listed in the report); ``WOToolbox1D`` and the thin objects
become a ``Screen``. For the supported classes, upgrade followed by downgrade gives back the original syned
file (``test/upgrade_downgrade_test.py``).
