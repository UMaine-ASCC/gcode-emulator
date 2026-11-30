---
title: 'gcode-emulator: A modular Python framework for emulating advanced manufacturing processes from G-code'
tags:
  - Python
  - additive manufacturing
  - G-code
  - process simulation
  - digital manufacturing
authors:
  - name: Nick Garfield
    orcid: 0009-0007-0390-0716
    corresponding: true
    affiliation: 1
  - name: Britt Helten
    orcid: 0009-0004-6339-2213
    affiliation: 1
  - name: Ash Lane
    orcid: 0009-0009-8459-9017
    affiliation: 1
affiliations:
  - name: Advanced Structures and Composites Center, University of Maine, Orono, Maine, United States
    index: 1
date: 13 November 2026
bibliography: paper.bib
---

# Summary

`gcode-emulator` is an open-source Python library for parsing, emulating, and analyzing G-code-driven manufacturing processes. G-code instructions control desktop 3D printers, CNC mills, large-format additive manufacturing (LFAM) systems, and other platforms where a programmed toolpath governs an automated manufacturing process. Because syntax dialects, command vocabularies, tool hardware, and kinematic control strategies differ across these platforms, faithfully interpreting machine instructions requires modeling the machine itself. This is of particular research interest in additive manufacturing (AM), where the time-resolved sequence of executed instructions influences the manufactured geometry and its resulting material properties. `gcode-emulator` addresses this by providing a machine emulation framework that produces a structured, time-resolved record of positions, velocities, tool states, and material deposition or removal for any supported machine. Built-in machine models cover desktop printers, gantry and robot-arm LFAM systems, and a 5-axis CNC mill. Users can register a machine with its own parser, motion profile, and tools without publishing its specifications or control logic. 

Every machine, built-in or registered, exposes its results through the same output surface of `pandas` DataFrames, structured `Operation` objects, elapsed-time process series, and visualization formats such as VTK. In AM, a user can recover elapsed-time process data, idealized bead geometry, per-layer timing, and accumulated material mass from a G-code file and a target machine, as input to toolpath analysis, as-manufactured part analysis, process simulation, or surrogate modeling. The library also supports building toolpaths without a source file, in which `Command` objects (deposition moves, tool changes, modal settings) are composed programmatically and fed directly to the emulator, and any resulting command sequence can be exported to G-code. 

# Statement of Need

Cycle-time prediction, as-manufactured part analysis, process simulation, and surrogate modeling of additively manufactured parts all depend on the time-ordered sequence of machine motion and material deposition. G-code encodes the manufacturing process, but the machine controller's firmware determines how it is realized. Researchers routinely recover the manufacturing process sequence with one-off parsers tied to a single machine or a single analysis, a pattern visible across the AM simulation literature [@Vorisek2023; @Rivet2023; @Chen2024; @Gleadall2018; @Yang2025]. Industrial-scale machines (large-format polymer extruders, robotic Automated Fiber Placement (AFP) systems, multi-axis CNC mills) run proprietary controllers whose custom syntax and tool hardware published firmware specifications rarely cover, so each new machine requires a new implementation. The result is a fragmented landscape of unmaintained scripts and ad hoc data structures that makes it difficult to compare methods across machines or reuse analysis pipelines.

`gcode-emulator` is intended for researchers, analysts, and engineers who need machine-aware, time-resolved process data for simulation and analysis workflows. Process engineers can also use its predicted manufacturing times to inform process design and parameter selection. The library was developed at the University of Maine Advanced Structures and Composites Center to emulate the center's CNC milling, large-format AM, and AFP processes in a convergent manufacturing environment. One application at the center has been the generation of toolpath data for voxel-based finite element meshing [@Garfield2026].

# State of the Field

Several Python libraries provide G-code parsing (`pygcode` [@pygcode], `GcodeParser` [@GcodeParser]) or programmatic G-code generation (`mecode` [@mecode]). None of these, however, model machine state or kinematic behavior. More comprehensive tools such as `gsGCode` [@gsGCode] (C#) support read-modify-write workflows but are abandoned and similarly lack emulation. The most substantive published comparison is `pyGCodeDecode` [@Knirsch2024], a Python package for time-accurate G-code simulation in desktop material extrusion processes. `pyGCodeDecode` models firmware-specific cornering algorithms (Marlin classic jerk, Marlin junction deviation, Klipper) and constructs trapezoidal velocity profiles verified against physical hardware.

`gcode-emulator` began as a way to see the extrusion paths in the authors' own programs. Their laboratory runs NC machines with different motion architectures and tool hardware: an Ingersoll MasterPrint gantry with an RPM-controlled screw extruder, a Cincinnati BAAM gantry [@Duty2017] with a screw extruder and independent build table, a CEAD AM Flexbot robot arm with a volume-commanded melt pump, a Hendrick 5-axis mill with an RPM-controlled spindle, and filament-fed desktop printers. Programs for these machines range from Marlin-style G-code to controller-specific parameters, expressions, and M-codes, and no open-source tool handled that range. The authors therefore wrote a parser configured by declarative syntax definitions. Recovering the extrusion paths on each platform required tracking its tool and machine state, and the parser grew into a machine model. Kinematic control came later and extended that model, adding time-resolved motion to the same machine-agnostic outputs. A single analysis workflow therefore runs unchanged across machines, which is the library's primary value for research groups working across multiple platforms.

# Software Design

Because two machines may execute the same line of G-code differently, faithful interpretation requires modeling the full machine, and each modeled concern (syntax dialect, command vocabulary, extruder hardware, kinematic control strategy) must be independently configurable. `gcode-emulator` provides this through a set of composable abstractions, so supporting a new machine requires declaring only what differs rather than reimplementing the pipeline (\autoref{fig:er_diagram}).

![Entity-relationship diagram of the `gcode-emulator` object model. A `Machine` composes the other components, and additive and subtractive workflows extend `Operation` and `ProcessData` with process-specific fields.\label{fig:er_diagram}](figure_1.png){width=95%}

The parser is configured by a syntax definition, a declarative description of a G-code dialect. Each definition specifies, through regular expressions, how G-code words (e.g. X1), comments, parameters, and expressions are recognized. A preprocessing pass resolves parameters and expressions so that each line reaches the parser with literal values. The parser reads each line of a G-code file and generates a set of key-value pairs from the G-code words. These pairs are routed to handler functions that produce an abstracted machine instruction. Each function is responsible for one command category (movement, dwell, tool change, comments, etc.) and returns the appropriate `Command` subclass. A new machine instruction type is supported by adding an associated `Command` subclass and an additional handler function. The resulting `Command` objects form the machine-instruction representation that mediates between raw G-code text and the emulator.

A `Machine` composes a parser, a tool set, a motion profile, an exporter, and validated settings. It exposes the emulation loop that consumes a `Command` sequence and produces `ProcessData`. Each `ProcessData` is a per-command record of machine state such as elapsed time, position, tool direction, and feed rate. The commands and their resulting process data are aggregated into an `Operation`, a single manufacturing step such as an LFAM print or a milling job. Process types extend this core by subclassing. An `AdditiveOperation` and its `ProcessData` variant add deposition fields such as bead area and deposited volume. A `SubtractiveOperation` adds fields such as spindle speed and removed volume. In each case the emulation loop is unchanged.

Registering a machine can take only a few lines of code. A new machine subclasses the common `Machine` base and applies a registration decorator, after which its name resolves anywhere the library accepts a machine. The subclass supplies only what differs, such as a syntax-configured parser or a custom end-effector, and otherwise inherits the base emulation loop and state handling. The machine also stores its own constants: rapid traverse rates, acceleration limits, and cornering behavior are hardware properties that G-code rarely states, so a `MachineSettings` subclass declares these, along with extrusion parameters and any other hardware values, as validated fields. The values can be set in the class or read from a JSON file, a slicer export, or a G-code header. An entry-point group lets a machine ship as a separate package, so a laboratory can keep calibrated constants in its own private repository. Machine configurations and controller tuning are often trade secrets in industry, while the emulation framework itself remains open.

Two further abstractions capture how a machine physically realizes the instructed `Command` sequence. Tools model the end-effectors and range from cutting tools for subtractive processes to a hierarchy of deposition tools for additive processes. Each tool localizes its hardware state and process-parameter handling within a single class. Motion profiles model how the controller converts commanded moves into time-resolved trajectories. A two-pass velocity planner first applies junction-deviation corner limiting. It then runs forward and backward kinematic propagation to compute physically achievable entry and exit speeds for every segment, under path and per-axis velocity and acceleration limits. Constant-velocity, trapezoidal, and jerk-limited S-curve segment models are supported, and the planner sizes each speed change to the ramp of the selected model.

Exporters translate command sequences and their process data into the format that a downstream workflow requires. G-code and VTK exporters ship with the library, and a semantic diff reports how written G-code differs from its source, line by line. Because the common machine emulation loop produces the `Operation` structure, results are exposed through a machine-agnostic surface. A new output format is added by supplying a new exporter rather than by altering the emulation pipeline. Abaqus event series and part cost estimates are computed from this same surface.

# Research Impact Statement

`gcode-emulator` is a direct dependency of the framework described in [@Garfield2026], which discretizes deposited toolpath geometry from G-code and generates voxel meshes for finite element analysis. `gcode-emulator` serves as the ingestion layer for that pipeline, demonstrated on production G-code from a large-format Ingersoll MasterPrint for the hull of the 30-foot 3Dirigo X, outfitted by Tideman Marine and launched in 2026 [@CompositesWorld2026] (\autoref{fig:marine_vessel}).

![Large-format additive manufacturing (LFAM) of the 3Dirigo X hull on an Ingersoll MasterPrint. (a) Vessel during fabrication. (b) `gcode-emulator` emulation of the bead-area-controlled toolpath, generated from private production G-code and colored by deposited bead cross-sectional area.\label{fig:marine_vessel}](figure_2.svg){width=60%}

`gcode-emulator` is in active use at the University of Maine's Advanced Structures and Composites Center for toolpath analysis, process-data export to thermal and thermomechanical AM simulations, and process-model research. It has supported the digital analysis of full-scale additively manufactured vessels such as the 3Dirigo X [@CompositesWorld2026]. It is archived on Zenodo [@gcodeEmulatorSoftware].

# AI Usage Disclosure

During manuscript preparation and development of `gcode-emulator`, the authors used Claude (Haiku 4.5, 5.5; Sonnet 5, 5.5; Opus 5, 5.5; Fable 5; Anthropic) and Gemini (Google) for paper prose, documentation, unit tests, feature implementation, and bug fixes. All software architecture and core design decisions were made by the authors. The authors reviewed, edited, and validated all AI-assisted output and take full responsibility for the content of this paper and the correctness of the software.

# Acknowledgements

This work was supported by the U.S. Army Engineer Research and Development Center under Other Transaction Agreement W15QKN-17-9-5555, Sub-Agreement C5-23-1003. The authors thank the engineering and research staff of the Advanced Structures and Composites Center at the University of Maine for providing representative G-code across multiple machine platforms.

# References
 