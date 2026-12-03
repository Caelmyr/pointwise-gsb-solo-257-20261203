# SpinRaster

SpinRaster is an offline workbench for quantitative magnetic-resonance measurements on inert phantoms. It preserves complex Cartesian receiver grids, independent original masks, measured echo and row clocks, physical array geometry and separately recorded phase, motion and survey witnesses. It can reconstruct a physical image and check when the reconstructed result has enough evidence for a measurement.

## Start

Run `./start.sh` and open [SpinRaster](http://127.0.0.1:20660/). The service is bound to loopback. The named volume `spinraster-260-data` holds exact source bytes, numerical result receipts and saved findings across container replacement. Use `./start.sh stop` to stop. To run a separate instance, set `SPINRASTER_HOST_PORT` and `SPINRASTER_VOLUME`.

The pinned Python 3.11 base image and matching Linux wheels allow `docker build --network none -t spinraster:260 .` after placing wheels in `.wheelhouse`. Start that image using `docker compose up --no-build -d --wait`. The separate wheel bundle works with CPython 3.11 on Linux x86-64. All data and numerical work stay on the local machine.

## Operate the workbench

Open a teaching phantom in **Observations**, choose a primary original and operation, and press **Run measurement**. Set the echo and coil for original views. The per-layer picker provides the displayed result, original or derived support, numeric arrays, an annotated image and CSV. A click reads the selected result cell; for an original k-space layer, the **Original cutout** link retains that actual observation around the clicked site. **Full JSON report** includes the actual used parameters, independent witnesses and qualification details.

| Core operation | Teaching entry and observable result |
| --- | --- |
| Original complex readouts | Open **Resolution phantom · 180 Hz/pixel**. Read its original I/Q, echo timing and measured Fourier address. |
| Physical encoding coverage | Open **Four-coil phantom · every second phase row**. Thirty-two complete acquired lines alternate with unsupported rows. |
| Independent coil noise calibration | On the same four-coil primary, measure the covariance on separate original quiet receiver samples. |
| Cartesian image and sampling response | On the resolution phantom, inspect image magnitude, selected coil phase and the sampling impulse separately. |
| Recover regularly undersampled coil data | On the four-coil phantom, compare local measured conditioning, physical unfolding and retained native complex replay residual. |
| Correct alternating readout ghost | Open **Alternating readouts · drifting row phase**. View the independently calibrated phase correction, held navigator residual and corrected image. |
| Correct signed encoding distortion | Open **Distortion phantom · positive phase encode**. View surveyed marker residual, supported inverse sampling and local folds. |
| Complex multi-echo material separation | Open **Two sealed reservoirs · five complex echoes**. Use physical settings `{"fit_echoes":[0,1,2,3]}` to retain the final actual echo for an independent check. |
| Map actual signed phantom motion | Open the 0.12 m/s motion cartridge. Setting `{"maximum_possible_speed_m_s":0.4}` retains all credible velocity branches inside the declared physical range. |
| Compare an independent phantom visit | Open both resolution phantom wide-band acquisitions individually. Choose the independently sampled wide-band return in **Independent original**. |

Additional operations verify actual alternative phase-encoding directions, examine independent calibration transfer, recover an asymmetric partial Fourier acquisition, quantify field offsets and common physical frequencies, qualify ghost, contrast, uniformity and edge-spread measurements, and assess independently acquired motion and material changes. The maximum resource budgets are computed from actual arrays. Use a smaller operation window or parameter domain where an operation reports that its numerical budget is reached.

Use **Save finding** to bind exact source identities, settings and numerical layers. **Saved findings** reopens that same result. **Reproduce** recomputes from stored originals. Evidence ZIPs retain exact source archives, arrays, masks, axes and report. **Restore evidence ZIP** verifies all file digests and recomputes the finding before adding it to the local library.

## Native input

Import `spinraster-cartesian/1` ZIP with `acquisition.json` and each declared little-endian C-order NPY under `original/`. For exact examples, download any original from the workbench. A native package is up to 30 MiB compressed and 72 MiB unpacked. At most 16 echoes, 12 coils, 256 × 256 positions and six million complex receiver values can be declared in a single capture.

- Always include complex `receive` and Boolean `receive_support` in echo × receiver × phase row × read sample order; `shot_seconds` in echo × phase row order; and `echo_seconds` in echo order. Supported rows keep distinct actual trigger times. Storage row order and trigger chronology need not agree.
- Each optional numeric acquisition brings its own support. `noise` and `noise_support` are receiver × chronological sample. `coil_reference` and `coil_reference_support` are a separate measured complex Fourier grid and mask per receiver. Alternating readouts include measured `navigator` (navigator row × two read directions × read sample), its mask, strictly increasing `navigator_rows` and the signed `readout_direction` per row.
- `field_echo`, `field_echo_support` and `field_echo_seconds` describe two independently calibrated complex spatial reference images, each with a measured echo delay. `survey` rows are apparent row, column, true x and y in mm and tolerance in mm. `motion_witness` rows are row, column, observed signed m/s, its independent elapsed second and one-sigma error. `material_witness` rows are row, column, observed second fraction, independently recorded apparent rate in s⁻¹ and fraction tolerance.
- The manifest names the phantom, acquisition role, actual receiver labels, FOV and origin in mm, bandwidth in Hz per pixel, encoding orientation, and any recorded velocity/resonance reference. The source code and ZIP examples define exact fields. This workbench uses its own portable Cartesian subset. [ISMRMRD reference model](https://ismrmrd.github.io/mrd/reference/model.html)

## Numerical scope

Fourier reconstruction follows the declared Cartesian grid. Zero filling is temporary arithmetic and original missing values remain visible in source coverage. Parallel recovery is conditional on same-array complex sensitivities and independently observed receiver covariance. Spatial B0 correction requires a qualified calibration branch and a local usable forward derivative. Multi-echo estimates use the declared two-resonance teaching model. Balanced and encoded phases remain periodic: if the physical range admits more than one wrap, ordinary phase is visible and absolute motion stays unresolved. The built-in readings are labelled procedural inert phantom acquisitions. The workbench covers offline instrument-phantom records. [NIST system phantom study](https://www.nist.gov/publications/standard-system-phantom-magnetic-resonance-imaging)
