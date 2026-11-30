# Screw Calibration

A pellet-fed screw extruder lays down a bead whose size follows from the screw speed, the feed speed, and the state of the melt. Before a build, operators commonly calibrate the extruder: they set the barrel temperatures, run the screw at a series of speeds, and measure the bead that each speed lays down at a fixed feed rate. The procedure differs from one machine to another and from one facility to another, and the measurements rarely leave the shop floor in a common form.

`ScrewCalibration` holds the minimum result of such a calibration that the emulator needs to model it: the screw speed that the controller sets for a designed volumetric flow. It does not prescribe how the calibration is performed.

## The calibration model

A calibration is a polynomial `RPM = P(q)`. The designed flow `q` is the bead cross-sectional area multiplied by the feed speed, in length units cubed per second, and `P(q)` is the screw speed in revolutions per minute.

`ScrewCalibration` holds three fields:

| Field | Meaning |
|---|---|
| `coefficients` | The coefficients of `P`, highest power first. A polynomial of any degree is accepted. |
| `material` | The material the calibration was run with. Informational. |
| `source` | Where the coefficients came from, such as the date, the barrel temperatures, and the procedure. Informational. |

The coefficient order matches `numpy.polyfit` and `numpy.polyval`, so the output of a least-squares fit can be passed in directly. The polynomial is evaluated as given and is not bounded, so a flow below the calibrated range can produce a speed at or below zero. The emulator treats such a speed as unknown and logs one warning per run.

## Fitting coefficients from bead trials

A calibration run produces, for each screw speed, a measured bead width at a known layer height and feed rate. `Bead` converts each width and height into a cross-sectional area, and the area multiplied by the feed speed gives the designed flow. A polynomial fit of speed against flow then supplies the coefficients.

```python
import numpy as np
from gcode_emulator.emulate.additive_part import Bead
from gcode_emulator.emulate.extruders import ScrewCalibration

feed = 1200.0                                  # units/min, held for every trial
layer_height = 4.0                             # units
rpm = np.array([10.0, 20.0, 30.0, 40.0])       # screw speeds the operator set
width = np.array([9.0, 14.5, 19.0, 23.0])      # bead widths measured at each

area = np.array([Bead(width=w, height=layer_height).area for w in width])
flow = area * feed / 60.0                      # units³/s

calibration = ScrewCalibration(
    coefficients=tuple(np.polyfit(flow, rpm, deg=2)),
    material="example pellet",
    source="bead trials at a fixed barrel temperature",
)
```

The degree of the fit is a modeling choice. A quadratic suits a handful of trials, and a higher degree can fit the noise in the measurements.

## Supplying a calibration

The `screw_calibration` setting accepts a `ScrewCalibration` or the dict that `ScrewCalibration.to_dict()` returns, so a calibration can live in a settings file beside the other machine settings.

```json
{
  "machine": "juggerbot",
  "screw_calibration": {
    "coefficients": [0.0001, 0.05, 2.0],
    "material": "example pellet",
    "source": "example calibration run"
  }
}
```

The Juggerbot, the Cincinnati BAAM, and the CEAD AM Flexbot accept the setting. Each machine uses it according to what its G-code states:

| Machine | The G-code states | The calibration supplies |
|---|---|---|
| Juggerbot, bead area mode | the bead area | the screw speed, and the conversion `rpm_override` requires |
| CEAD AM Flexbot | the volume deposited | the screw speed |
| Cincinnati BAAM | the screw speed | nothing, because the speed is already stated |

The Ingersoll MasterPrint relates screw speed to mass throughput through its own calibration curves and does not accept the setting. The values in a calibration describe one machine, one material, and one set of process conditions, so they belong in a local settings file rather than in the library.

## Screw speed in process data

`AdditiveProcessData` carries `screw_rpm` and `commanded_bead_area` on every additive operation. A machine whose G-code states the screw speed records that speed on every command. A machine whose G-code states a flow records the calibrated speed on each depositing move. `screw_rpm` is `None` where neither source gives a speed, and the columnar `operation.arrays` holds it as `NaN`. `commanded_bead_area` holds the area that the G-code requested on a machine that commands bead area, while `bead_area` holds the area deposited.

## Limits of the model

A calibration holds for the material and the barrel temperatures it was measured at. Temperature is not an input to `P`, so a calibration taken at one temperature can misrepresent a build run at another. The `source` field records those conditions without enforcing them.

The emulator evaluates `P` at the commanded feed rate. A controller that recomputes the screw speed while the gantry slows through a corner would set a different speed there, and whether a given controller does so has not been established.
